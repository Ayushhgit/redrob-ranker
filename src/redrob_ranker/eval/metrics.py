"""Ranking metrics: NDCG@K, MAP, MRR, P@K, R@K, rank correlation.

Conventions match the challenge's scoring (Section 4): relevance is a graded
tier (0..4), "relevant" for P@K / MAP / MRR means tier >= 3, and the final
composite is 0.50*NDCG@10 + 0.30*NDCG@50 + 0.15*MAP + 0.05*P@10.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

RELEVANT_TIER = 3


def _gains(ranking: Sequence[str], truth: Mapping[str, float]) -> list[float]:
    return [float(truth.get(cid, 0.0)) for cid in ranking]


def ndcg_at_k(ranking: Sequence[str], truth: Mapping[str, float], k: int) -> float:
    gains = _gains(ranking[:k], truth)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(truth.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(ranking: Sequence[str], truth: Mapping[str, float], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for cid in ranking[:k] if truth.get(cid, 0) >= RELEVANT_TIER)
    return hits / k


def recall_at_k(ranking: Sequence[str], truth: Mapping[str, float], k: int) -> float:
    total = sum(1 for v in truth.values() if v >= RELEVANT_TIER)
    if total == 0:
        return 0.0
    hits = sum(1 for cid in ranking[:k] if truth.get(cid, 0) >= RELEVANT_TIER)
    return hits / total


def average_precision(ranking: Sequence[str], truth: Mapping[str, float]) -> float:
    hits = 0
    score = 0.0
    for i, cid in enumerate(ranking, start=1):
        if truth.get(cid, 0) >= RELEVANT_TIER:
            hits += 1
            score += hits / i
    total = sum(1 for v in truth.values() if v >= RELEVANT_TIER)
    return score / min(total, len(ranking)) if total else 0.0


def mrr(ranking: Sequence[str], truth: Mapping[str, float]) -> float:
    for i, cid in enumerate(ranking, start=1):
        if truth.get(cid, 0) >= RELEVANT_TIER:
            return 1.0 / i
    return 0.0


def spearman(ranks_a: Sequence[float], ranks_b: Sequence[float]) -> float:
    n = len(ranks_a)
    if n < 2:
        return 0.0
    ma, mb = sum(ranks_a) / n, sum(ranks_b) / n
    cov = sum((a - ma) * (b - mb) for a, b in zip(ranks_a, ranks_b))
    va = math.sqrt(sum((a - ma) ** 2 for a in ranks_a))
    vb = math.sqrt(sum((b - mb) ** 2 for b in ranks_b))
    return cov / (va * vb) if va and vb else 0.0


def composite(ranking: Sequence[str], truth: Mapping[str, float]) -> dict[str, float]:
    """The challenge's official composite plus supporting metrics."""
    m = {
        "ndcg@10": ndcg_at_k(ranking, truth, 10),
        "ndcg@50": ndcg_at_k(ranking, truth, 50),
        "map": average_precision(ranking, truth),
        "p@5": precision_at_k(ranking, truth, 5),
        "p@10": precision_at_k(ranking, truth, 10),
        "r@50": recall_at_k(ranking, truth, 50),
        "r@100": recall_at_k(ranking, truth, 100),
        "mrr": mrr(ranking, truth),
    }
    m["composite"] = (0.50 * m["ndcg@10"] + 0.30 * m["ndcg@50"]
                      + 0.15 * m["map"] + 0.05 * m["p@10"])
    return m
