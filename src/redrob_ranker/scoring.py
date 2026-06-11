"""Stages 5 + 7 — Evidence-weighted reranking and final fusion.

All functions are vectorized over the candidate pool: inputs are a feature
matrix F (N x len(FEATURE_NAMES)), an aspect-similarity matrix S
(N x n_aspects, cosine similarities against the job's aspect queries) and a
normalized BM25 vector. Output is the seven subscores from the challenge
brief, the negative-requirement multipliers, and the fused final score.

This module is the offline LLM judge *distilled* into deterministic features:
the rubric was iterated against LLM-judged dev samples offline, then frozen,
because the ranking step must run with no network and no GPU in <= 5 minutes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import HONEYPOT_THRESHOLD, JobProfile
from .features import FEATURE_NAMES

_IX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Order of aspect groups in the similarity matrix (fixed by precompute).
ASPECT_ORDER = [
    "retrieval_ranking_production", "vector_infra", "llm_engineering",
    "evaluation_rigor", "nlp_ir_depth", "leadership_mentoring",
]


def col(F: np.ndarray, name: str) -> np.ndarray:
    return F[:, _IX[name]]


def _sat(x: np.ndarray, k: float) -> np.ndarray:
    """Saturating evidence transform: 0 hits -> 0, k hits -> 0.5, asymptote 1."""
    return x / (x + k)


def normalize_aspect_sims(S: np.ndarray) -> np.ndarray:
    """Map raw bge cosines to [0, 1]. Pool quantiles when the pool is large
    enough to estimate them; a fixed affine map otherwise (sandbox samples)."""
    if S.shape[0] >= 1000:
        lo = np.quantile(S, 0.05, axis=0, keepdims=True)
        hi = np.quantile(S, 0.98, axis=0, keepdims=True)
        hi = np.maximum(hi, lo + 1e-6)
    else:
        lo, hi = 0.50, 0.80  # typical bge-small cosine range for this corpus
    return np.clip((S - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class ScoreBreakdown:
    technical_fit: np.ndarray
    experience_fit: np.ndarray
    skill_similarity: np.ndarray
    career_trajectory: np.ndarray
    leadership: np.ndarray
    behavioral: np.ndarray
    recruiter_confidence: np.ndarray
    multiplier: np.ndarray
    honeypot_excluded: np.ndarray
    final: np.ndarray

    def subscores(self) -> dict[str, np.ndarray]:
        return {
            "technical_fit": self.technical_fit,
            "experience_fit": self.experience_fit,
            "skill_similarity": self.skill_similarity,
            "career_trajectory": self.career_trajectory,
            "leadership": self.leadership,
            "behavioral": self.behavioral,
            "recruiter_confidence": self.recruiter_confidence,
        }


def _technical_fit(F: np.ndarray, Sn: np.ndarray, bm25: np.ndarray) -> np.ndarray:
    a = {name: Sn[:, i] for i, name in enumerate(ASPECT_ORDER)}
    semantic = (0.35 * a["retrieval_ranking_production"] + 0.20 * a["vector_infra"]
                + 0.15 * a["nlp_ir_depth"] + 0.15 * a["evaluation_rigor"]
                + 0.15 * a["llm_engineering"])
    evidence = (0.40 * _sat(col(F, "ev_retrieval_ranking"), 3)
                + 0.20 * _sat(col(F, "ev_vector_infra"), 2)
                + 0.20 * _sat(col(F, "ev_embeddings_ml"), 4)
                + 0.10 * _sat(col(F, "ev_eval_rigor"), 2)
                + 0.10 * _sat(col(F, "ev_nlp_ir"), 3))
    return np.clip(0.45 * semantic + 0.45 * evidence + 0.10 * bm25, 0, 1)


def _experience_fit(F: np.ndarray, job: JobProfile) -> np.ndarray:
    yoe = col(F, "yoe")
    exp = job.experience
    lo, hi = exp["min_years"], exp["max_years"]
    # Soft trapezoid: full credit inside the band, sloping shoulders outside
    # (the JD says the band is "a range, not a requirement").
    band = np.where(
        (yoe >= lo) & (yoe <= hi), 1.0,
        np.where(yoe < lo, np.clip(1.0 - (lo - yoe) * 0.25, 0.1, 1.0),
                 np.clip(1.0 - (yoe - hi) * 0.10, 0.3, 1.0)),
    )
    production = _sat(col(F, "ev_production"), 4)
    product_ratio = col(F, "product_months_ratio")
    pre_llm = _sat(col(F, "ml_months_pre_llm"), 24)
    return np.clip(0.35 * band + 0.30 * production + 0.20 * product_ratio + 0.15 * pre_llm, 0, 1)


def _skill_similarity(F: np.ndarray) -> np.ndarray:
    core = _sat(col(F, "skill_core_corroborated"), 3)
    adj = _sat(col(F, "skill_adjacent_corroborated"), 2)
    assess = col(F, "skill_assessment_mean") / 100.0
    return np.clip(0.65 * core + 0.15 * adj + 0.20 * assess, 0, 1)


def _career_trajectory(F: np.ndarray) -> np.ndarray:
    tenure = np.clip((col(F, "avg_tenure_months") - 12) / 24.0, 0, 1)  # 36mo avg -> 1.0
    slope = np.clip(col(F, "seniority_slope") * 0.8 + 0.4, 0, 1)       # growth rewarded
    product = col(F, "product_months_ratio")
    scrappy = _sat(col(F, "ev_scrappy_product"), 2)
    seniority = np.clip(1.0 - np.abs(col(F, "seniority_current") - 3.0) * 0.25, 0.25, 1.0)
    return np.clip(0.30 * tenure + 0.20 * slope + 0.20 * product
                   + 0.15 * scrappy + 0.15 * seniority, 0, 1)


def _leadership(F: np.ndarray, Sn: np.ndarray) -> np.ndarray:
    mentoring_sim = Sn[:, ASPECT_ORDER.index("leadership_mentoring")]
    evidence = _sat(col(F, "ev_leadership"), 2)
    senior_enough = (col(F, "seniority_current") >= 3).astype(np.float32)
    # The JD wants mentors who still code: pure management drift earns nothing here.
    hands_on = 1.0 - 0.5 * col(F, "mgmt_drift")
    return np.clip((0.50 * evidence + 0.30 * mentoring_sim + 0.20 * senior_enough) * hands_on, 0, 1)


def _behavioral(F: np.ndarray, job: JobProfile) -> np.ndarray:
    pol = job.behavioral
    full, zero = pol["max_inactive_days_full_credit"], pol["inactive_days_zero_credit"]
    recency = np.clip(1.0 - (col(F, "days_inactive") - full) / (zero - full), 0, 1)
    response = np.sqrt(np.clip(col(F, "response_rate"), 0, 1))  # diminishing returns
    notice = np.clip(
        1.0 - (col(F, "notice_days") - pol["notice_period_full_credit_days"])
        / (pol["notice_period_zero_credit_days"] - pol["notice_period_full_credit_days"]),
        0, 1)
    interview = col(F, "interview_completion")
    open_tw = col(F, "open_to_work")
    completeness = col(F, "profile_completeness") / 100.0
    return np.clip(0.30 * recency + 0.25 * response + 0.15 * notice
                   + 0.15 * interview + 0.10 * open_tw + 0.05 * completeness
                   + pol["open_to_work_bonus"] * open_tw, 0, 1)


def negative_multipliers(F: np.ndarray, job: JobProfile) -> np.ndarray:
    """The JD's 'what we explicitly do NOT want' section as multiplicative
    penalties. Config values are penalty fractions: multiplier = 1 - penalty."""
    neg = job.negative
    N = F.shape[0]
    mult = np.ones(N, dtype=np.float64)

    # Consulting-only careers (current consulting job with product history is fine).
    consulting_only = col(F, "consulting_only") > 0.5
    mult *= np.where(consulting_only, 1.0 - neg["consulting_only"]["penalty_if_only"], 1.0)

    # Pure research without production deployment — hard JD disqualifier.
    research_only = (col(F, "ev_research_only") >= 1) & (col(F, "ev_production") < 1)
    mult *= np.where(research_only, 1.0 - neg["research_only"]["penalty"], 1.0)

    # Title-chasers: short average tenure across several hops with title escalation.
    tc = neg["title_chaser"]
    chaser = ((col(F, "avg_tenure_months") <= tc["max_avg_tenure_months"])
              & (col(F, "n_jobs") >= tc["min_jobs"])
              & (col(F, "seniority_slope") > 0.4))
    mult *= np.where(chaser, 1.0 - tc["penalty"], 1.0)

    # CV/speech/robotics specialists without NLP/IR exposure.
    cv_only = ((col(F, "ev_cv_speech") >= 3)
               & ((col(F, "ev_nlp_ir") + col(F, "ev_retrieval_ranking")) < 2))
    mult *= np.where(cv_only, 1.0 - neg["cv_speech_only"]["penalty"], 1.0)

    # LLM-wrapper-only newbies: LLM buzz, no pre-LLM ML, no retrieval depth.
    lc = neg["langchain_newbie"]
    newbie = ((col(F, "ev_llm_work") >= 2)
              & (col(F, "ml_months_pre_llm") < lc["min_pre_llm_ml_months"])
              & ((col(F, "ev_retrieval_ranking") + col(F, "ev_nlp_ir")) < 2))
    mult *= np.where(newbie, 1.0 - lc["penalty"], 1.0)

    # Management drift: current title says they no longer write code.
    mult *= np.where(col(F, "mgmt_drift") > 0.5,
                     1.0 - neg["no_recent_hands_on"]["penalty"], 1.0)

    # Unrelated current title (the JD's explicit keyword-stuffer trap).
    title_rel = col(F, "title_relevance")
    mult *= np.where(title_rel < 0.5, 0.25, 1.0)

    # Keyword stuffing: claimed core skills with no corroborating evidence.
    mult *= 1.0 - 0.5 * np.clip(col(F, "skill_stuffer_index"), 0, 1)

    return mult


def score_pool(F: np.ndarray, S_raw: np.ndarray, bm25_norm: np.ndarray,
               job: JobProfile, recruiter_confidence: np.ndarray) -> ScoreBreakdown:
    """Fuse everything into the final score (Stage 7)."""
    Sn = normalize_aspect_sims(S_raw.astype(np.float32))

    technical = _technical_fit(F, Sn, bm25_norm)
    experience = _experience_fit(F, job)
    skills = _skill_similarity(F)
    trajectory = _career_trajectory(F)
    leadership = _leadership(F, Sn)
    behavioral = _behavioral(F, job)

    w = job.weights
    base = (w["technical_fit"] * technical
            + w["experience_fit"] * experience
            + w["skill_similarity"] * skills
            + w["career_trajectory"] * trajectory
            + w["leadership"] * leadership
            + w["behavioral"] * behavioral
            + w["recruiter_confidence"] * recruiter_confidence)

    mult = negative_multipliers(F, job)
    excluded = col(F, "honeypot") >= HONEYPOT_THRESHOLD
    final = np.where(excluded, -1.0, base * mult)

    return ScoreBreakdown(
        technical_fit=technical, experience_fit=experience, skill_similarity=skills,
        career_trajectory=trajectory, leadership=leadership, behavioral=behavioral,
        recruiter_confidence=recruiter_confidence, multiplier=mult,
        honeypot_excluded=excluded, final=final,
    )
