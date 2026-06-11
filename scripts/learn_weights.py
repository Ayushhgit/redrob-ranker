#!/usr/bin/env python3
"""Learn fusion weights automatically when relevance labels exist.

Coordinate-ascent over the 7-weight simplex, maximizing the official
composite. Works with real labels (JSON {candidate_id: tier}) or the local
pseudo-ground-truth when none are provided.

    python scripts/learn_weights.py --candidates ./candidates.jsonl
        [--labels labels.json] [--write-config]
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
from redrob_ranker.config import ARTIFACT_DIR, JOB_PROFILE_PATH, JobProfile, SHORTLIST_SIZE
from redrob_ranker.eval import metrics
from redrob_ranker.recruiter import recruiter_confidence
from redrob_ranker.retrieval import hybrid_shortlist
from redrob_ranker.scoring import negative_multipliers, score_pool

WEIGHT_KEYS = ["technical_fit", "experience_fit", "skill_similarity", "career_trajectory",
               "leadership", "behavioral", "recruiter_confidence"]


def evaluate(weights: dict[str, float], subs, mult, excluded, ids_short, truth) -> float:
    base = sum(weights[k] * subs[k] for k in WEIGHT_KEYS)
    final = np.where(excluded, -1.0, base * mult)
    order = np.lexsort((ids_short, -final))
    ranking = [str(ids_short[i]) for i in order[:100]]
    return metrics.composite(ranking, truth)["composite"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--labels", type=Path, default=None,
                    help="JSON {candidate_id: tier}; defaults to pseudo labels")
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--write-config", action="store_true",
                    help="persist learned weights into config/job_profile.json")
    args = ap.parse_args()

    job = JobProfile.load()
    if args.labels:
        truth = {k: float(v) for k, v in json.loads(args.labels.read_text()).items()}
    else:
        from redrob_ranker.eval.pseudo_labels import build
        print("No labels supplied — using pseudo-ground-truth.")
        truth = build(args.candidates, job)

    bundle = art.load(args.artifacts)
    ids = np.asarray(bundle.ids)
    F = np.asarray(bundle.features, dtype=np.float32)
    S = np.asarray(bundle.aspect_sims, dtype=np.float32)
    bm25 = AnchorBM25.normalize(np.asarray(bundle.bm25))

    shortlist = hybrid_shortlist(F, S, bm25, job, size=min(SHORTLIST_SIZE, len(ids)))
    Fs, Ss, bs = F[shortlist], S[shortlist], bm25[shortlist]
    ids_short = ids[shortlist]

    neutral = np.zeros(len(shortlist), dtype=np.float32)
    pre = score_pool(Fs, Ss, bs, job, neutral)
    rconf = recruiter_confidence(Fs, pre.technical_fit, pre.experience_fit, job)
    bd = score_pool(Fs, Ss, bs, job, rconf)
    subs = bd.subscores()
    mult = negative_multipliers(Fs, job)

    weights = dict(job.weights)
    best = evaluate(weights, subs, mult, bd.honeypot_excluded, ids_short, truth)
    print(f"start composite: {best:.4f}  weights: {weights}")

    rng = np.random.default_rng(42)
    for it in range(args.iterations):
        improved = False
        for key in WEIGHT_KEYS:
            for delta in (0.05, -0.05, 0.10, -0.10):
                trial = dict(weights)
                trial[key] = max(0.0, trial[key] + delta)
                total = sum(trial.values())
                trial = {k: v / total for k, v in trial.items()}
                score = evaluate(trial, subs, mult, bd.honeypot_excluded, ids_short, truth)
                if score > best + 1e-5:
                    best, weights, improved = score, trial, True
        print(f"iter {it + 1}: composite {best:.4f}")
        if not improved:
            break
        rng.shuffle(WEIGHT_KEYS)

    print(f"\nlearned weights: {json.dumps(weights, indent=2)}")
    if args.write_config:
        cfg = json.loads(JOB_PROFILE_PATH.read_text(encoding="utf-8"))
        cfg["weights"] = {k: round(v, 4) for k, v in weights.items()}
        JOB_PROFILE_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"written to {JOB_PROFILE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
