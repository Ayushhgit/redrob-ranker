"""Stage 6 — Recruiter Simulation Agent.

Simulates how an elite recruiter triages a profile, as four explicit
questions. Each is a deterministic rubric over the Stage-2 features (the
runtime budget forbids an LLM here; the rubric encodes the same judgment).

  1. Would I interview them?        -> fit signal (evidence over keywords)
  2. Would they succeed in the role?-> production depth at product companies
  3. Would they stay 3+ years?      -> tenure pattern, offer history
  4. Can I actually reach them?     -> activity, responsiveness, notice, location

Recruiter Confidence = weighted blend, with reachability as a partial gate:
a perfect-on-paper candidate who never responds is, for hiring purposes,
not actually available (the JD says to down-weight exactly this).
"""

from __future__ import annotations

import numpy as np

from .config import JobProfile
from .features import FEATURE_NAMES

_IX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _c(F: np.ndarray, name: str) -> np.ndarray:
    return F[:, _IX[name]]


def _sat(x: np.ndarray, k: float) -> np.ndarray:
    return x / (x + k)


def location_score(F: np.ndarray, job: JobProfile) -> np.ndarray:
    """Pune/Noida > other tier-1 India > rest of India > abroad (no visa
    sponsorship, so abroad is a long shot unless they relocate)."""
    primary = _c(F, "loc_primary") > 0.5
    acceptable = _c(F, "loc_acceptable") > 0.5
    india = _c(F, "loc_india") > 0.5
    relocate = _c(F, "willing_relocate") > 0.5

    score = np.full(F.shape[0], 0.15)                # abroad, won't relocate
    score = np.where(india, 0.45, score)             # India, non-hub
    score = np.where(india & relocate, 0.70, score)
    score = np.where(acceptable, 0.85, score)        # tier-1 hub
    score = np.where(primary, 1.00, score)           # Pune / Noida
    score = np.where(~india & relocate, 0.30, score) # abroad but mobile
    score = np.where(primary, 1.00, score)           # primary wins over all
    return score.astype(np.float32)


def recruiter_confidence(F: np.ndarray, technical: np.ndarray,
                         experience: np.ndarray, job: JobProfile) -> np.ndarray:
    # 1. Would interview: does the evidence (not the keyword list) clear the bar?
    would_interview = 0.6 * technical + 0.4 * experience

    # 2. Would succeed: shipped-to-production depth, product-company time,
    #    and the scrappy 0-to-1 mode this founding role demands.
    would_succeed = (0.40 * _sat(_c(F, "ev_production"), 4)
                     + 0.30 * _c(F, "product_months_ratio")
                     + 0.15 * _sat(_c(F, "ev_scrappy_product"), 2)
                     + 0.15 * _sat(_c(F, "ev_eval_rigor"), 2))

    # 3. Would stay: average tenure vs the 3-year ask, plus offer history.
    tenure_score = np.clip((_c(F, "avg_tenure_months") - 12) / 24.0, 0, 1)
    offer_acc = _c(F, "offer_acceptance")
    offer_score = np.where(offer_acc >= 0, offer_acc, 0.5)  # no history = neutral
    would_stay = 0.7 * tenure_score + 0.3 * offer_score

    # 4. Reachable: recently active, responds, sane notice period, location.
    recency = np.clip(1.0 - _c(F, "days_inactive") / 180.0, 0, 1)
    response = np.clip(_c(F, "response_rate"), 0, 1)
    notice = np.clip(1.0 - (_c(F, "notice_days") - 30) / 60.0, 0, 1)
    reachable = (0.30 * recency + 0.30 * response + 0.15 * notice
                 + 0.25 * location_score(F, job))

    blend = (0.35 * would_interview + 0.25 * would_succeed
             + 0.15 * would_stay + 0.25 * reachable)
    # Reachability gates the blend: an unreachable star is still a weak lead.
    gate = 0.4 + 0.6 * np.clip(reachable, 0, 1)
    return np.clip(blend * gate / (0.4 + 0.6), 0, 1).astype(np.float32)


def recruiter_breakdown(F: np.ndarray, technical: np.ndarray,
                        experience: np.ndarray, job: JobProfile) -> dict[str, np.ndarray]:
    """Per-question subscores, used by explainability and the API."""
    would_interview = 0.6 * technical + 0.4 * experience
    would_succeed = (0.40 * _sat(_c(F, "ev_production"), 4)
                     + 0.30 * _c(F, "product_months_ratio")
                     + 0.15 * _sat(_c(F, "ev_scrappy_product"), 2)
                     + 0.15 * _sat(_c(F, "ev_eval_rigor"), 2))
    tenure_score = np.clip((_c(F, "avg_tenure_months") - 12) / 24.0, 0, 1)
    offer_acc = _c(F, "offer_acceptance")
    would_stay = 0.7 * tenure_score + 0.3 * np.where(offer_acc >= 0, offer_acc, 0.5)
    recency = np.clip(1.0 - _c(F, "days_inactive") / 180.0, 0, 1)
    reachable = (0.30 * recency + 0.30 * np.clip(_c(F, "response_rate"), 0, 1)
                 + 0.15 * np.clip(1.0 - (_c(F, "notice_days") - 30) / 60.0, 0, 1)
                 + 0.25 * location_score(F, job))
    return {
        "would_interview": would_interview,
        "would_succeed": would_succeed,
        "would_stay": would_stay,
        "reachable": reachable,
    }
