"""Stage 4 — Hybrid retrieval.

Four channels, fused with Reciprocal Rank Fusion (RRF):
  1. dense semantic   — best aspect-query cosine per candidate
  2. lexical          — BM25 over the JD's anchors
  3. verified skills  — corroborated core-skill overlap (graph channel)
  4. trajectory       — coarse fit on experience band + product ratio + tenure

RRF is rank-based, so the channels need no score calibration against each
other. The union shortlist then receives full Stage-5/6/7 scoring; everything
outside the shortlist cannot reach the top 100 by construction.
"""

from __future__ import annotations

import numpy as np

from .config import JobProfile, SHORTLIST_SIZE
from .features import FEATURE_NAMES

_IX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _rrf(ranks: np.ndarray, k: int = 60) -> np.ndarray:
    return 1.0 / (k + ranks)


def _rank_of(scores: np.ndarray) -> np.ndarray:
    """rank 0 = best."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores))
    return ranks


def channel_scores(F: np.ndarray, S_raw: np.ndarray, bm25_norm: np.ndarray,
                   job: JobProfile) -> dict[str, np.ndarray]:
    semantic = S_raw.max(axis=1)
    skills = F[:, _IX["skill_core_corroborated"]]

    yoe = F[:, _IX["yoe"]]
    lo, hi = job.experience["min_years"], job.experience["max_years"]
    band = np.where((yoe >= lo) & (yoe <= hi), 1.0,
                    1.0 - np.minimum(np.abs(yoe - np.clip(yoe, lo, hi)) * 0.15, 0.9))
    tenure = np.clip((F[:, _IX["avg_tenure_months"]] - 12) / 24.0, 0, 1)
    trajectory = 0.4 * band + 0.3 * F[:, _IX["product_months_ratio"]] + 0.3 * tenure

    return {
        "semantic": semantic.astype(np.float32),
        "bm25": bm25_norm.astype(np.float32),
        "skills": skills.astype(np.float32),
        "trajectory": trajectory.astype(np.float32),
    }


def hybrid_shortlist(F: np.ndarray, S_raw: np.ndarray, bm25_norm: np.ndarray,
                     job: JobProfile, size: int = SHORTLIST_SIZE,
                     channel_weights: dict[str, float] | None = None) -> np.ndarray:
    """Indices of the fused-shortlist candidates (RRF over the four channels)."""
    channels = channel_scores(F, S_raw, bm25_norm, job)
    weights = channel_weights or {"semantic": 1.0, "bm25": 0.8, "skills": 1.0, "trajectory": 0.6}

    fused = np.zeros(F.shape[0], dtype=np.float64)
    for name, scores in channels.items():
        w = weights.get(name, 0.0)
        if w > 0:
            fused += w * _rrf(_rank_of(scores))

    size = min(size, F.shape[0])
    return np.argsort(-fused, kind="stable")[:size]
