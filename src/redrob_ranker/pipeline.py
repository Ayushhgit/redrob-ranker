"""End-to-end ranking pipeline (Stage 4 -> 7) used by rank.py and the API.

Two execution paths, same scoring code:

  * FAST (full pool): precomputed artifacts are memory-mapped; the candidates
    file is only touched to fetch the top-100 records via byte offsets.
    Runs in seconds — far inside the 5-minute Stage-3 budget.
  * LIVE (fallback / sandbox): no artifacts (or a different candidates file).
    Features, BM25 and embeddings are computed on the fly. Intended for small
    samples (<= a few thousand candidates); the encoder runs on CPU from the
    local HF cache, no network needed.
"""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import artifacts as art
from .bm25 import AnchorBM25
from .config import (ARTIFACT_DIR, DEFAULT_REFERENCE_DATE, JobProfile,
                     SHORTLIST_SIZE, TOP_K)
from .explain import explanation_object, reasoning_string
from .features import FEATURE_NAMES, evidence_document, extract_features
from .recruiter import recruiter_breakdown, recruiter_confidence
from .retrieval import hybrid_shortlist
from .scoring import score_pool


def iter_candidates(path: Path) -> Iterator[tuple[int, dict]]:
    """Yield (byte_offset, record). Offsets are only meaningful for plain
    (non-gzipped) files; the live path keeps records in memory and never
    seeks, so .jsonl.gz is accepted there too."""
    opener = gzip.open if str(path).endswith(".gz") else open
    offset = 0
    with opener(path, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8").strip()
            if line:
                yield offset, json.loads(line)
            offset += len(raw)


def read_records_at(path: Path, offsets: list[int]) -> list[dict]:
    out = []
    with open(path, "rb") as f:
        for off in offsets:
            f.seek(off)
            out.append(json.loads(f.readline().decode("utf-8")))
    return out


@dataclass
class RankedCandidate:
    candidate_id: str
    rank: int
    score: float
    reasoning: str
    explanation: dict[str, Any] = field(default_factory=dict)


@dataclass
class RankingResult:
    ranked: list[RankedCandidate]
    pool_size: int
    shortlist_size: int
    honeypots_excluded: int
    elapsed_seconds: float
    path_used: str


class RankingPipeline:
    def __init__(self, job: JobProfile | None = None,
                 artifact_dir: Path = ARTIFACT_DIR,
                 channel_weights: dict[str, float] | None = None):
        self.job = job or JobProfile.load()
        self.artifact_dir = Path(artifact_dir)
        self.channel_weights = channel_weights

    # ---------------------------------------------------------------- FAST
    def _load_fast(self, candidates_path: Path):
        bundle = art.load(self.artifact_dir)
        ids = np.asarray(bundle.ids)
        F = np.asarray(bundle.features, dtype=np.float32)
        S = np.asarray(bundle.aspect_sims, dtype=np.float32)
        bm25 = AnchorBM25.normalize(np.asarray(bundle.bm25))
        offsets = np.asarray(bundle.offsets)
        return ids, F, S, bm25, offsets

    # ---------------------------------------------------------------- LIVE
    def _compute_live(self, candidates_path: Path):
        records: list[dict] = []
        offsets: list[int] = []
        for off, rec in iter_candidates(candidates_path):
            offsets.append(off)
            records.append(rec)

        ref = self._reference_date(records)
        F = np.array(
            [list(extract_features(r, self.job, ref).values()) for r in records],
            dtype=np.float32,
        )
        ids = np.array([r["candidate_id"] for r in records])

        from .features import career_text
        docs_lower = [career_text(r) for r in records]
        bm25_raw = AnchorBM25(self.job.lexical_anchors).score(docs_lower)
        bm25 = AnchorBM25.normalize(bm25_raw)

        S = self._encode_live(records)
        self._live_records = records
        return ids, F, S, bm25, np.array(offsets, dtype=np.int64)

    def _encode_live(self, records: list[dict]) -> np.ndarray:
        from .embeddings import (aspect_similarities, encode_aspect_queries,
                                 encode_documents)
        docs = [evidence_document(r) for r in records]
        doc_emb = encode_documents(docs)
        q_emb, spans = encode_aspect_queries(self.job)
        return aspect_similarities(doc_emb, q_emb, spans)

    @staticmethod
    def _reference_date(records: list[dict]) -> date:
        latest = DEFAULT_REFERENCE_DATE
        for r in records[:5000]:
            la = r.get("redrob_signals", {}).get("last_active_date")
            if la:
                try:
                    d = date.fromisoformat(la[:10])
                    latest = max(latest, d)
                except ValueError:
                    pass
        return latest

    # ---------------------------------------------------------------- RUN
    def run(self, candidates_path: Path, top_k: int = TOP_K,
            with_explanations: bool = False,
            ablation_channel_weights: dict[str, float] | None = None) -> RankingResult:
        t0 = time.perf_counter()
        candidates_path = Path(candidates_path)
        self._live_records = None

        use_fast = art.available(self.artifact_dir) and art.matches(self.artifact_dir, candidates_path)
        if use_fast:
            ids, F, S, bm25, offsets = self._load_fast(candidates_path)
            path_used = "fast(artifacts)"
        else:
            ids, F, S, bm25, offsets = self._compute_live(candidates_path)
            path_used = "live(fallback)"

        # Stage 4 — hybrid retrieval shortlist (RRF over 4 channels).
        weights = ablation_channel_weights or self.channel_weights
        shortlist = hybrid_shortlist(F, S, bm25, self.job,
                                     size=min(SHORTLIST_SIZE, len(ids)),
                                     channel_weights=weights)

        Fs, Ss, bs = F[shortlist], S[shortlist], bm25[shortlist]

        # Stage 5+6+7 — full scoring on the shortlist.
        # recruiter confidence needs technical/experience; score_pool computes both,
        # so do a light two-pass: subscores first with neutral recruiter, then final.
        neutral = np.zeros(len(shortlist), dtype=np.float32)
        pre = score_pool(Fs, Ss, bs, self.job, neutral)
        rconf = recruiter_confidence(Fs, pre.technical_fit, pre.experience_fit, self.job)
        breakdown = score_pool(Fs, Ss, bs, self.job, rconf)

        order = np.lexsort((ids[shortlist], -breakdown.final))
        top = order[:top_k]
        top_global = shortlist[top]

        # Fetch the actual records for the winners (facts for reasoning).
        if self._live_records is not None:
            records = [self._live_records[i] for i in top_global]
        else:
            records = read_records_at(candidates_path, [int(offsets[i]) for i in top_global])

        ranked: list[RankedCandidate] = []
        rb = recruiter_breakdown(Fs, pre.technical_fit, pre.experience_fit, self.job)
        for pos, (sl_idx, g_idx) in enumerate(zip(top, top_global), start=1):
            rec = records[pos - 1]
            feats = dict(zip(FEATURE_NAMES, F[g_idx].tolist()))
            reasoning = reasoning_string(rec, feats, self.job, pos, total=top_k)
            entry = RankedCandidate(
                candidate_id=str(ids[g_idx]),
                rank=pos,
                score=round(float(breakdown.final[sl_idx]), 6),
                reasoning=reasoning,
            )
            if with_explanations:
                subs = {k: v[sl_idx] for k, v in breakdown.subscores().items()}
                rsub = {k: v[sl_idx] for k, v in rb.items()}
                entry.explanation = explanation_object(rec, feats, subs, rsub, self.job, pos)
            ranked.append(entry)

        # Spec: score non-increasing by rank; equal scores tie-broken by id asc.
        # lexsort above guarantees both, but enforce monotonicity defensively
        # against float rounding in the CSV.
        for i in range(1, len(ranked)):
            if ranked[i].score > ranked[i - 1].score:
                ranked[i].score = ranked[i - 1].score

        return RankingResult(
            ranked=ranked,
            pool_size=int(len(ids)),
            shortlist_size=int(len(shortlist)),
            honeypots_excluded=int(breakdown.honeypot_excluded.sum()),
            elapsed_seconds=time.perf_counter() - t0,
            path_used=path_used,
        )


def write_submission_csv(result: RankingResult, out_path: Path) -> None:
    import csv
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rc in result.ranked:
            writer.writerow([rc.candidate_id, rc.rank, f"{rc.score:.6f}", rc.reasoning])
