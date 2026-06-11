"""Stage 2 — Candidate Understanding.

Turns a raw candidate record into a flat numeric feature dict covering skill
intelligence (with corroboration against career text), career intelligence
(trajectory, tenure patterns, product-vs-services), behavioral intelligence
(the 23 redrob_signals) and forensic consistency (honeypot detection lives in
honeypot.py but its score is carried here).

Design note: every feature is computed from the candidate record alone, so the
same code path serves the 100K precompute and the sandbox fallback on small
unseen samples.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from .config import DEFAULT_REFERENCE_DATE, JobProfile
from .honeypot import honeypot_score
from .textbanks import EVIDENCE_BANKS, MGMT_TITLE, seniority_level

# Feature vector layout (order matters — artifacts store plain float32 matrices).
FEATURE_NAMES: list[str] = [
    # evidence (career-text mined)
    "ev_retrieval_ranking", "ev_vector_infra", "ev_embeddings_ml", "ev_llm_work",
    "ev_eval_rigor", "ev_nlp_ir", "ev_production", "ev_leadership", "ev_cv_speech",
    "ev_research_only", "ev_scrappy_product",
    # skill intelligence
    "skill_core_corroborated", "skill_core_claimed", "skill_adjacent_corroborated",
    "skill_stuffer_index", "skill_assessment_mean",
    # career intelligence
    "yoe", "n_jobs", "avg_tenure_months", "product_months_ratio",
    "consulting_only", "current_is_consulting", "title_relevance", "seniority_current",
    "seniority_slope", "mgmt_drift", "ml_months_pre_llm", "career_text_len",
    # education
    "edu_tier_best",
    # behavioral
    "days_inactive", "response_rate", "open_to_work", "interview_completion",
    "offer_acceptance", "notice_days", "salary_mid_lpa", "willing_relocate",
    "work_mode_onsite_ok", "profile_completeness", "github_activity",
    "saved_by_recruiters", "verified_count", "applications_30d",
    # location
    "loc_primary", "loc_acceptable", "loc_india",
    # forensics
    "honeypot",
]

_PROFICIENCY_W = {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.85, "expert": 1.0}


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def career_text(cand: dict[str, Any]) -> str:
    """Lowercased evidence document: headline + summary + job descriptions."""
    p = cand.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    for job in cand.get("career_history", []):
        parts.append(f"{job.get('title', '')} at {job.get('company', '')}. {job.get('description', '')}")
    return "\n".join(parts).lower()


def evidence_document(cand: dict[str, Any]) -> str:
    """The text that gets embedded (original casing, titled sections)."""
    p = cand.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    for job in cand.get("career_history", []):
        parts.append(f"{job.get('title', '')} at {job.get('company', '')} ({job.get('industry', '')}): "
                     f"{job.get('description', '')}")
    return "\n".join(x for x in parts if x)


def _skill_corroboration(cand: dict, text: str, job: JobProfile) -> dict[str, float]:
    """Anti-keyword-stuffing core: a claimed skill earns weight only in
    proportion to independent corroboration (career-text mention, a Redrob
    assessment score, endorsement/duration consistency)."""
    assessments = {k.lower(): v for k, v in
                   cand.get("redrob_signals", {}).get("skill_assessment_scores", {}).items()}
    core = set(job.core_skills)
    adjacent = set(job.adjacent_skills)

    core_corr = 0.0
    core_claimed = 0
    adj_corr = 0.0
    uncorroborated = 0
    assess_scores: list[float] = []

    for s in cand.get("skills", []):
        name = s.get("name", "").lower()
        is_core = name in core or any(name in c or c in name for c in core if len(name) > 2)
        is_adj = not is_core and name in adjacent
        if not (is_core or is_adj):
            continue
        prof_w = _PROFICIENCY_W.get(s.get("proficiency", "beginner"), 0.25)

        corroboration = 0.0
        if name and name in text:
            corroboration += 0.6
        a = assessments.get(name)
        if a is not None:
            assess_scores.append(a)
            corroboration += 0.4 * (a / 100.0)
        # endorsement/duration consistency: many endorsements with near-zero
        # usage time is a stuffing smell, not a corroboration.
        dur = s.get("duration_months", 0) or 0
        if dur >= 24 and s.get("endorsements", 0) >= 5:
            corroboration += 0.2
        corroboration = min(corroboration, 1.0)

        if is_core:
            core_claimed += 1
            core_corr += prof_w * corroboration
            if corroboration < 0.15:
                uncorroborated += 1
        else:
            adj_corr += prof_w * corroboration

    stuffer = uncorroborated / core_claimed if core_claimed else 0.0
    return {
        "skill_core_corroborated": core_corr,
        "skill_core_claimed": float(core_claimed),
        "skill_adjacent_corroborated": adj_corr,
        "skill_stuffer_index": stuffer,
        "skill_assessment_mean": (sum(assess_scores) / len(assess_scores)) if assess_scores else 0.0,
    }


def _career_features(cand: dict, text: str, job: JobProfile) -> dict[str, float]:
    p = cand.get("profile", {})
    history = cand.get("career_history", [])
    consulting = set(job.negative["consulting_only"]["companies"])

    total_m = sum(j.get("duration_months", 0) for j in history) or 1
    product_m = 0
    consulting_jobs = 0
    for j in history:
        comp = (j.get("company", "") or "").lower()
        ind = (j.get("industry", "") or "").lower()
        is_consult = any(c in comp for c in consulting) or ind in ("it services", "consulting")
        if is_consult:
            consulting_jobs += 1
        else:
            product_m += j.get("duration_months", 0)

    n_jobs = len(history)
    avg_tenure = total_m / n_jobs if n_jobs else 0.0

    # Seniority slope: did titles progress over the (chronologically reversed) history?
    levels = [seniority_level(j.get("title", "")) for j in reversed(history)]
    slope = (levels[-1] - levels[0]) / max(len(levels) - 1, 1) if len(levels) >= 2 else 0.0

    cur_title = (p.get("current_title") or "").lower()
    mgmt = 1.0 if MGMT_TITLE.search(cur_title) else 0.0

    # Pre-LLM-era ML exposure: months in jobs with ML evidence that started before 2023.
    ml_pre = 0
    for j in history:
        sd = _parse_date(j.get("start_date"))
        desc = (j.get("description", "") or "").lower()
        if sd and sd.year < 2023 and EVIDENCE_BANKS["embeddings_ml"].search(desc):
            ml_pre += j.get("duration_months", 0)

    # Title relevance: 2 = core AI/ML title, 1 = adjacent engineering, 0 = unrelated.
    # The JD is explicit that an unrelated title with perfect keywords is not a fit.
    titles = job.titles
    if any(t in cur_title for t in titles["core"]):
        title_rel = 2.0
    elif any(t in cur_title for t in titles["adjacent"]):
        title_rel = 1.0
    elif any(t in cur_title for t in titles["unrelated"]):
        title_rel = 0.0
    else:
        title_rel = 1.0  # unknown titles judged on evidence, not assumed bad

    cur_comp = (p.get("current_company") or "").lower()
    return {
        "yoe": float(p.get("years_of_experience", 0.0)),
        "n_jobs": float(n_jobs),
        "avg_tenure_months": avg_tenure,
        "product_months_ratio": product_m / total_m,
        "consulting_only": 1.0 if (n_jobs > 0 and consulting_jobs == n_jobs) else 0.0,
        "current_is_consulting": 1.0 if any(c in cur_comp for c in consulting) else 0.0,
        "title_relevance": title_rel,
        "seniority_current": float(seniority_level(cur_title)),
        "seniority_slope": slope,
        "mgmt_drift": mgmt,
        "ml_months_pre_llm": float(ml_pre),
        "career_text_len": float(len(text)),
    }


def _behavioral_features(cand: dict, ref_date: date) -> dict[str, float]:
    rs = cand.get("redrob_signals", {})
    la = _parse_date(rs.get("last_active_date"))
    days_inactive = (ref_date - la).days if la else 365.0
    sal = rs.get("expected_salary_range_inr_lpa", {}) or {}
    sal_mid = ((sal.get("min", 0) or 0) + (sal.get("max", 0) or 0)) / 2.0
    mode = rs.get("preferred_work_mode", "flexible")
    verified = sum(bool(rs.get(k)) for k in ("verified_email", "verified_phone", "linkedin_connected"))
    return {
        "days_inactive": float(max(days_inactive, 0)),
        "response_rate": float(rs.get("recruiter_response_rate", 0.0)),
        "open_to_work": 1.0 if rs.get("open_to_work_flag") else 0.0,
        "interview_completion": float(rs.get("interview_completion_rate", 0.0)),
        "offer_acceptance": float(rs.get("offer_acceptance_rate", -1.0)),
        "notice_days": float(rs.get("notice_period_days", 90)),
        "salary_mid_lpa": sal_mid,
        "willing_relocate": 1.0 if rs.get("willing_to_relocate") else 0.0,
        "work_mode_onsite_ok": 1.0 if mode in ("onsite", "hybrid", "flexible") else 0.0,
        "profile_completeness": float(rs.get("profile_completeness_score", 0.0)),
        "github_activity": float(rs.get("github_activity_score", -1.0)),
        "saved_by_recruiters": float(rs.get("saved_by_recruiters_30d", 0)),
        "verified_count": float(verified),
        "applications_30d": float(rs.get("applications_submitted_30d", 0)),
    }


def _location_features(cand: dict, job: JobProfile) -> dict[str, float]:
    p = cand.get("profile", {})
    loc = (p.get("location") or "").lower()
    country = (p.get("country") or "").lower()
    locs = job.locations
    primary = any(city in loc for city in locs["primary"])
    acceptable = primary or any(city in loc for city in locs["acceptable"])
    return {
        "loc_primary": 1.0 if primary else 0.0,
        "loc_acceptable": 1.0 if acceptable else 0.0,
        "loc_india": 1.0 if country == "india" else 0.0,
    }


def extract_features(cand: dict[str, Any], job: JobProfile,
                     ref_date: date = DEFAULT_REFERENCE_DATE) -> dict[str, float]:
    """Full Stage-2 feature dict for one candidate (keys = FEATURE_NAMES)."""
    text = career_text(cand)
    feats: dict[str, float] = {}
    edu = cand.get("education", []) or []

    for bank_name, pattern in EVIDENCE_BANKS.items():
        feats[f"ev_{bank_name}"] = float(len(pattern.findall(text)))

    feats.update(_skill_corroboration(cand, text, job))
    feats.update(_career_features(cand, text, job))
    tier_map = {"tier_1": 4.0, "tier_2": 3.0, "tier_3": 2.0, "tier_4": 1.0, "unknown": 1.5}
    feats["edu_tier_best"] = max((tier_map.get(e.get("tier", "unknown"), 1.5) for e in edu), default=0.0)
    feats.update(_behavioral_features(cand, ref_date))
    feats.update(_location_features(cand, job))
    feats["honeypot"] = honeypot_score(cand)

    return {name: feats[name] for name in FEATURE_NAMES}
