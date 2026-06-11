#!/usr/bin/env python3
"""Phase B — the constrained ranking step (<= 5 min, CPU only, no network).

Produces the top-100 submission CSV from the candidates file:

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

If precomputed artifacts match the candidates file (built by precompute.py),
the run takes seconds: scoring is pure NumPy over memory-mapped arrays and
only the 100 winning records are re-read from disk. Otherwise it falls back
to live feature extraction + on-CPU encoding — intended for small sandbox
samples, not the full pool.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker.config import ARTIFACT_DIR, TOP_K
from redrob_ranker.pipeline import RankingPipeline, write_submission_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True, type=Path,
                    help="candidates.jsonl (or .jsonl.gz for the live path)")
    ap.add_argument("--out", required=True, type=Path, help="output submission CSV")
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    args = ap.parse_args()

    pipeline = RankingPipeline(artifact_dir=args.artifacts)
    result = pipeline.run(args.candidates, top_k=args.top_k)
    write_submission_csv(result, args.out)

    print(f"path           : {result.path_used}")
    print(f"pool           : {result.pool_size} candidates")
    print(f"shortlist      : {result.shortlist_size}")
    print(f"honeypots excl.: {result.honeypots_excluded} (in shortlist)")
    print(f"elapsed        : {result.elapsed_seconds:.1f}s  (budget: 300s)")
    print(f"wrote          : {args.out} ({len(result.ranked)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
