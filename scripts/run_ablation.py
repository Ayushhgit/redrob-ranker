#!/usr/bin/env python3
"""Ablation study: contribution of each component to ranking quality.

For each variant, re-runs the ranking over the full pool (artifacts required)
and reports the official composite against pseudo-ground-truth tiers, plus
honeypot leakage and top-100 overlap with the full system.

    python scripts/run_ablation.py --candidates ./candidates.jsonl [--out docs/ablation.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from redrob_ranker import artifacts as art
from redrob_ranker.bm25 import AnchorBM25
from redrob_ranker.config import ARTIFACT_DIR, JobProfile, SHORTLIST_SIZE
from redrob_ranker.eval import metrics
from redrob_ranker.eval.pseudo_labels import build as build_labels
from redrob_ranker.honeypot import honeypot_score
from redrob_ranker.pipeline import RankingPipeline, iter_candidates
from redrob_ranker.recruiter import recruiter_confidence
from redrob_ranker.retrieval import hybrid_shortlist
from redrob_ranker.scoring import negative_multipliers, score_pool

CHANNEL_VARIANTS = {
    "full system": None,
    "- semantic channel": {"semantic": 0.0, "bm25": 0.8, "skills": 1.0, "trajectory": 0.6},
    "- bm25 channel": {"semantic": 1.0, "bm25": 0.0, "skills": 1.0, "trajectory": 0.6},
    "- skill-graph channel": {"semantic": 1.0, "bm25": 0.8, "skills": 0.0, "trajectory": 0.6},
    "- trajectory channel": {"semantic": 1.0, "bm25": 0.8, "skills": 1.0, "trajectory": 0.0},
}


def rank_with_scoring_toggle(bundle, job, *, no_recruiter=False, no_penalties=False,
                             no_honeypot=False, top_k=100) -> list[str]:
    """Variants that change scoring (not retrieval)."""
    ids = np.asarray(bundle.ids)
    F = np.asarray(bundle.features, dtype=np.float32)
    S = np.asarray(bundle.aspect_sims, dtype=np.float32)
    bm25 = AnchorBM25.normalize(np.asarray(bundle.bm25))

    shortlist = hybrid_shortlist(F, S, bm25, job, size=min(SHORTLIST_SIZE, len(ids)))
    Fs, Ss, bs = F[shortlist], S[shortlist], bm25[shortlist]

    neutral = np.zeros(len(shortlist), dtype=np.float32)
    pre = score_pool(Fs, Ss, bs, job, neutral)
    rconf = (neutral if no_recruiter
             else recruiter_confidence(Fs, pre.technical_fit, pre.experience_fit, job))
    bd = score_pool(Fs, Ss, bs, job, rconf)

    final = bd.final.copy()
    if no_penalties:
        # rebuild without the negative-requirement multipliers
        w = job.weights
        base = sum(w[k] * v for k, v in bd.subscores().items())
        final = np.where(bd.honeypot_excluded, -1.0, base)
    if no_honeypot:
        mult = negative_multipliers(Fs, job)
        w = job.weights
        base = sum(w[k] * v for k, v in bd.subscores().items())
        final = base * mult  # honeypots allowed back in

    order = np.lexsort((ids[shortlist], -final))
    return [str(ids[shortlist[i]]) for i in order[:top_k]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    job = JobProfile.load()
    print("Building pseudo-ground-truth tiers (one streaming pass) ...")
    truth = build_labels(args.candidates, job)
    print("Collecting honeypot ids ...")
    honeypots = {rec["candidate_id"] for _, rec in iter_candidates(args.candidates)
                 if honeypot_score(rec) >= 1.0}
    print(f"  {len(honeypots)} honeypot-flagged candidates in pool")

    rows = []
    full_top100: list[str] = []

    for name, weights in CHANNEL_VARIANTS.items():
        pipe = RankingPipeline(job=job, artifact_dir=args.artifacts)
        res = pipe.run(args.candidates, ablation_channel_weights=weights)
        ranking = [r.candidate_id for r in res.ranked]
        if name == "full system":
            full_top100 = ranking
        rows.append((name, ranking))

    bundle = art.load(args.artifacts)
    rows.append(("- recruiter agent",
                 rank_with_scoring_toggle(bundle, job, no_recruiter=True)))
    rows.append(("- negative-requirement penalties",
                 rank_with_scoring_toggle(bundle, job, no_penalties=True)))
    rows.append(("- honeypot exclusion",
                 rank_with_scoring_toggle(bundle, job, no_honeypot=True)))

    lines = ["| Variant | Composite | NDCG@10 | NDCG@50 | MAP | P@10 | Honeypots in top100 | Overlap w/ full |",
             "|---|---|---|---|---|---|---|---|"]
    for name, ranking in rows:
        m = metrics.composite(ranking, truth)
        leak = sum(1 for cid in ranking if cid in honeypots)
        overlap = len(set(ranking) & set(full_top100))
        lines.append(f"| {name} | {m['composite']:.4f} | {m['ndcg@10']:.4f} | "
                     f"{m['ndcg@50']:.4f} | {m['map']:.4f} | {m['p@10']:.2f} | "
                     f"{leak} | {overlap}/100 |")

    report = "\n".join(lines)
    print("\n" + report)
    if args.out:
        args.out.write_text("# Ablation Study\n\nMetrics vs pseudo-ground-truth "
                            "(see eval/pseudo_labels.py for the labeling rubric).\n\n"
                            + report + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
