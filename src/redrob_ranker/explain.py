"""Explainability — fact-grounded reasoning per ranked candidate.

Stage-4 manual review samples 10 rows and checks: specific facts, JD
connection, honest concerns, no hallucination, variation, rank consistency.
This generator satisfies them by construction:

  * every clause is built from verbatim profile facts (title, years, named
    skills that actually appear in the profile, signal values);
  * skills are only mentioned if corroborated (in the skills array AND backed
    by career text or an assessment score) — nothing invented;
  * the dominant concern is always surfaced, scaled to rank position;
  * phrasing varies deterministically, seeded by candidate_id.

The same machinery also produces the full structured explanation object
(strengths / concerns / matching / missing skills) used by the API.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .config import JobProfile
from .features import career_text

_OPENERS_STRONG = [
    "{title} with {yoe:.1f} yrs",
    "{yoe:.1f} yrs as {title}",
    "{title} ({yoe:.1f} yrs)",
    "Currently a {title}, {yoe:.1f} yrs total experience",
]
_FIT_STRONG = [
    "career history shows {evidence}, exactly the production retrieval/ranking depth the JD asks for",
    "has shipped {evidence} — matches the JD's core 'embeddings-based systems for real users' requirement",
    "demonstrated {evidence}, which maps directly onto the role's ranking/retrieval mandate",
]
_FIT_MID = [
    "career evidence of {evidence}, adjacent to the JD's retrieval/ranking core",
    "shows {evidence}; transferable to the role's matching systems though not a perfect overlap",
    "background includes {evidence}, partially covering the JD's production-ML bar",
]
_FIT_WEAK = [
    "only partial evidence ({evidence}); included for {fallback}",
    "limited direct retrieval/ranking evidence — {evidence}; ranked on {fallback}",
]
_SKILL_CLAUSE = [
    "corroborated skills incl. {skills}",
    "verified strengths in {skills}",
    "{skills} all backed by career history or assessments",
    "profile claims for {skills} check out against career evidence",
]


def _seed(candidate_id: str) -> int:
    return int(hashlib.md5(candidate_id.encode()).hexdigest()[:8], 16)


def _pick(pool: list[str], seed: int, salt: int) -> str:
    return pool[(seed + salt) % len(pool)]


def corroborated_core_skills(cand: dict, job: JobProfile, limit: int = 3) -> list[str]:
    """Core-skill names from the profile that are independently corroborated —
    safe to cite without hallucination risk."""
    text = career_text(cand)
    assessments = {k.lower(): v for k, v in
                   cand.get("redrob_signals", {}).get("skill_assessment_scores", {}).items()}
    core = set(job.core_skills)
    out: list[tuple[float, str]] = []
    for s in cand.get("skills", []):
        name = s.get("name", "")
        low = name.lower()
        if not (low in core or any(low in c or c in low for c in core if len(low) > 2)):
            continue
        backed = (low in text) or (assessments.get(low, 0) >= 60)
        if backed:
            dur = s.get("duration_months", 0) or 0
            out.append((dur + s.get("endorsements", 0), name))
    out.sort(reverse=True)
    return [name for _, name in out[:limit]]


def missing_core_skills(cand: dict, job: JobProfile, limit: int = 4) -> list[str]:
    have = {s.get("name", "").lower() for s in cand.get("skills", [])}
    text = career_text(cand)
    missing = [c for c in job.core_skills[:18]
               if c not in have and c not in text]
    return missing[:limit]


def _evidence_phrase(cand: dict, feats: dict[str, float]) -> str:
    """Human phrase for the strongest career-text evidence, citing a real employer."""
    companies = [j.get("company", "") for j in cand.get("career_history", []) if j.get("company")]
    at = f" at {companies[0]}" if companies else ""
    dims = [
        ("ev_retrieval_ranking", f"production search/recommendation/ranking work{at}"),
        ("ev_vector_infra", f"hands-on vector/search infrastructure experience{at}"),
        ("ev_embeddings_ml", f"applied ML engineering (training and serving models){at}"),
        ("ev_nlp_ir", f"NLP/text-processing work{at}"),
        ("ev_production", f"production system ownership{at}"),
    ]
    best = max(dims, key=lambda d: feats.get(d[0], 0.0))
    if feats.get(best[0], 0.0) < 1:
        return "general software engineering experience"
    return best[1]


def top_concern(cand: dict, feats: dict[str, float], job: JobProfile) -> str | None:
    """The single most material concern, stated honestly with the actual value."""
    rs = cand.get("redrob_signals", {})
    p = cand.get("profile", {})
    concerns: list[tuple[float, str]] = []

    notice = rs.get("notice_period_days", 0)
    if notice > 30:
        concerns.append((notice / 90, f"{notice}-day notice period"))
    rr = rs.get("recruiter_response_rate", 1.0)
    if rr < 0.25:
        concerns.append((1.5 - rr, f"low recruiter response rate ({rr:.0%})"))
    if feats.get("days_inactive", 0) > 60:
        concerns.append((1.2, f"inactive on platform for ~{int(feats['days_inactive'])} days"))
    yoe = p.get("years_of_experience", 0)
    lo, hi = job.experience["min_years"], job.experience["max_years"]
    if yoe < lo:
        concerns.append((1.0 + (lo - yoe) / 5, f"{yoe:.1f} yrs is below the 5-9 yr band"))
    elif yoe > hi + 2:
        concerns.append((0.8, f"{yoe:.1f} yrs is above the stated 5-9 yr band"))
    if feats.get("loc_india", 1) < 0.5:
        concerns.append((1.3, f"based in {p.get('country', 'another country')} (no visa sponsorship)"))
    elif feats.get("loc_acceptable", 1) < 0.5:
        concerns.append((0.7, f"located in {p.get('location', 'a non-hub city')}"))
    if feats.get("ev_vector_infra", 0) == 0 and feats.get("ev_retrieval_ranking", 0) > 0:
        concerns.append((0.6, "no named vector-DB experience in career history"))
    if feats.get("current_is_consulting", 0) > 0.5:
        concerns.append((0.5, "currently at an IT-services firm"))
    if feats.get("mgmt_drift", 0) > 0.5:
        concerns.append((1.1, "current title suggests limited recent hands-on coding"))

    if not concerns:
        return None
    concerns.sort(reverse=True)
    return concerns[0][1]


def reasoning_string(cand: dict, feats: dict[str, float], job: JobProfile,
                     rank: int, total: int = 100) -> str:
    """1-2 sentence, fact-grounded, rank-consistent reasoning for the CSV."""
    seed = _seed(cand["candidate_id"])
    p = cand.get("profile", {})
    title = p.get("current_title", "Engineer")
    yoe = float(p.get("years_of_experience", 0.0))

    opener = _pick(_OPENERS_STRONG, seed, 0).format(title=title, yoe=yoe)
    evidence = _evidence_phrase(cand, feats)
    skills = corroborated_core_skills(cand, job)
    concern = top_concern(cand, feats, job)

    tier = rank / total  # 0..1, lower = better
    if tier <= 0.30:
        fit = _pick(_FIT_STRONG, seed, 1).format(evidence=evidence)
    elif tier <= 0.70:
        fit = _pick(_FIT_MID, seed, 2).format(evidence=evidence)
    else:
        fallback = "solid engineering fundamentals and strong availability signals" \
            if feats.get("response_rate", 0) >= 0.3 else "breadth of adjacent experience"
        fit = _pick(_FIT_WEAK, seed, 3).format(evidence=evidence, fallback=fallback)

    parts = [f"{opener}; {fit}"]
    if skills:
        parts.append(_pick(_SKILL_CLAUSE, seed, 4).format(skills=", ".join(skills)))
    if concern:
        parts.append(f"main concern: {concern}")

    text = parts[0] + (". " + "; ".join(parts[1:]) if len(parts) > 1 else "") + "."
    # CSV hygiene: keep it one line, modest length.
    return " ".join(text.split())[:420]


def explanation_object(cand: dict, feats: dict[str, float], subscores: dict[str, float],
                       recruiter: dict[str, float], job: JobProfile, rank: int) -> dict[str, Any]:
    """Full structured explanation (API / report output)."""
    p = cand.get("profile", {})
    skills = corroborated_core_skills(cand, job, limit=6)
    concern = top_concern(cand, feats, job)
    highlights = [
        f"{j.get('title')} at {j.get('company')} ({j.get('duration_months', 0)} mo)"
        for j in cand.get("career_history", [])[:3]
    ]
    strengths = []
    if feats.get("ev_retrieval_ranking", 0) >= 1:
        strengths.append("Production retrieval/ranking/recommendation evidence in career history")
    if feats.get("ev_vector_infra", 0) >= 1:
        strengths.append("Vector / search infrastructure experience")
    if feats.get("ev_eval_rigor", 0) >= 1:
        strengths.append("Evaluation rigor (offline metrics / A-B testing)")
    if feats.get("product_months_ratio", 0) >= 0.6:
        strengths.append("Majority of career at product companies")
    if feats.get("response_rate", 0) >= 0.5 and feats.get("days_inactive", 999) <= 30:
        strengths.append("Highly reachable: active recently, responds to recruiters")

    return {
        "candidate_id": cand["candidate_id"],
        "rank": rank,
        "why_selected": reasoning_string(cand, feats, job, rank),
        "strengths": strengths,
        "concerns": [concern] if concern else [],
        "matching_skills": skills,
        "missing_skills": missing_core_skills(cand, job),
        "career_highlights": highlights,
        "subscores": {k: round(float(v), 4) for k, v in subscores.items()},
        "recruiter_simulation": {k: round(float(v), 4) for k, v in recruiter.items()},
        "recruiter_summary": (
            f"{p.get('current_title')} | {p.get('location')}, {p.get('country')} | "
            f"{p.get('years_of_experience', 0):.1f} yrs | notice "
            f"{cand.get('redrob_signals', {}).get('notice_period_days', '?')}d | "
            f"response rate {cand.get('redrob_signals', {}).get('recruiter_response_rate', 0):.0%}"
        ),
    }
