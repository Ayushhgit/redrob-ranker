#!/usr/bin/env python3
"""Phase A — offline precompute (unconstrained: may exceed 5 minutes).

Streams the 100K candidate pool once and produces the artifacts the
constrained ranking step memory-maps:

  artifacts/
    candidate_ids.npy      (N,)   candidate IDs
    features.f32.npy       (N,F)  Stage-2 feature matrix
    aspect_sims.f16.npy    (N,A)  max-cosine vs each JD aspect-query group
    bm25.f32.npy           (N,)   BM25 score vs the JD lexical anchors
    offsets.i64.npy        (N,)   byte offset of each record in the JSONL
    doc_embeddings.f16.npy (N,d)  full document embeddings (--save-embeddings)
    meta.json              provenance: model, source size, reference date

Usage:
    python precompute.py --candidates ./candidates.jsonl [--artifacts ./artifacts]
                         [--save-embeddings] [--download-model]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker import artifacts as art
from redrob_ranker.bm25 import AnchorBM25
from redrob_ranker.config import (ARTIFACT_DIR, DEFAULT_REFERENCE_DATE,
                                  EMBED_MODEL_NAME, JobProfile)
from redrob_ranker.features import FEATURE_NAMES, career_text, evidence_document, extract_features
from redrob_ranker.pipeline import iter_candidates

# Two chunks per candidate: the profile (headline+summary) and the recent
# career story. Aspect similarity max-pools over both, so plain-language
# evidence buried in career descriptions isn't lost to the encoder's
# 512-token truncation of one long document.
def candidate_chunks(rec: dict) -> tuple[str, str]:
    p = rec.get("profile", {})
    profile_chunk = f"{p.get('headline', '')}\n{p.get('summary', '')}"
    jobs = rec.get("career_history", [])[:4]
    career_chunk = "\n".join(
        f"{j.get('title', '')} at {j.get('company', '')} ({j.get('industry', '')}): {j.get('description', '')}"
        for j in jobs
    ) or profile_chunk
    return profile_chunk, career_chunk


def encode_checkpointed(texts: list[str], name: str, ckpt_dir: Path,
                        batch_size: int, slice_size: int = 10000) -> "np.ndarray":
    """Encode in slices with on-disk checkpoints, so an interrupted multi-hour
    run resumes instead of restarting (laptop sleep, OOM kill, etc.)."""
    from redrob_ranker.embeddings import encode_documents
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(texts), slice_size):
        part_path = ckpt_dir / f"{name}_{i:07d}.npy"
        if part_path.exists():
            parts.append(np.load(part_path))
            continue
        t = time.perf_counter()
        emb = encode_documents(texts[i:i + slice_size], batch_size=batch_size)
        np.save(part_path, emb)
        parts.append(emb)
        done = min(i + slice_size, len(texts))
        print(f"  {name}: {done}/{len(texts)} encoded "
              f"({time.perf_counter() - t:.0f}s for this slice)", flush=True)
    return np.vstack(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--save-embeddings", action="store_true",
                    help="also persist full document embeddings (for ChromaDB / API)")
    ap.add_argument("--download-model", action="store_true",
                    help="only fetch the encoder into the local HF cache, then exit")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    if args.download_model:
        from redrob_ranker.embeddings import get_model
        get_model()
        print(f"Model {EMBED_MODEL_NAME} cached locally.")
        return 0

    job = JobProfile.load()
    t0 = time.perf_counter()
    ckpt_dir = args.artifacts / "_checkpoints"
    pass1_path = ckpt_dir / "pass1.npz"
    chunks_path = ckpt_dir / "chunks.json.gz"

    if pass1_path.exists() and chunks_path.exists():
        import gzip
        print("Resuming from pass-1 checkpoint ...")
        z = np.load(pass1_path, allow_pickle=False)
        ids_arr, offsets_arr, F, bm25 = z["ids"], z["offsets"], z["F"], z["bm25"]
        ref = date.fromisoformat(str(z["ref"]))
        with gzip.open(chunks_path, "rt", encoding="utf-8") as f:
            chunk_data = json.load(f)
        profile_chunks, career_chunks = chunk_data["profile"], chunk_data["career"]
        n = len(profile_chunks)
        ids, offsets = ids_arr, offsets_arr
        return _encode_and_save(args, job, t0, ckpt_dir, ids, offsets, F, bm25,
                                ref, profile_chunks, career_chunks)

    print("Pass 1/2: streaming candidates, extracting Stage-2 features ...")
    ids: list[str] = []
    offsets: list[int] = []
    feats: list[list[float]] = []
    docs_lower: list[str] = []
    profile_chunks: list[str] = []
    career_chunks: list[str] = []
    ref = DEFAULT_REFERENCE_DATE

    # First a cheap scan for the reference date (recency features depend on it).
    latest = DEFAULT_REFERENCE_DATE
    for i, (_, rec) in enumerate(iter_candidates(args.candidates)):
        la = rec.get("redrob_signals", {}).get("last_active_date")
        if la:
            try:
                latest = max(latest, date.fromisoformat(la[:10]))
            except ValueError:
                pass
        if i >= 20000:
            break
    ref = latest
    print(f"  reference date: {ref.isoformat()}")

    for off, rec in iter_candidates(args.candidates):
        ids.append(rec["candidate_id"])
        offsets.append(off)
        f = extract_features(rec, job, ref)
        feats.append(list(f.values()))
        docs_lower.append(career_text(rec))
        pc, cc = candidate_chunks(rec)
        profile_chunks.append(pc)
        career_chunks.append(cc)
        if len(ids) % 10000 == 0:
            print(f"  {len(ids)} candidates ... ({time.perf_counter() - t0:.0f}s)")

    n = len(ids)
    F = np.array(feats, dtype=np.float32)
    print(f"  {n} candidates, {F.shape[1]} features ({time.perf_counter() - t0:.0f}s)")

    print("Computing BM25 over JD lexical anchors ...")
    bm25 = AnchorBM25(job.lexical_anchors).score(docs_lower)
    del docs_lower

    # Checkpoint pass-1 results so an interrupted encode resumes without
    # re-parsing 487 MB of JSON.
    import gzip
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pass1_path, ids=np.array(ids), offsets=np.array(offsets, dtype=np.int64),
                        F=F, bm25=bm25, ref=np.str_(ref.isoformat()))
    with gzip.open(chunks_path, "wt", encoding="utf-8") as f:
        json.dump({"profile": profile_chunks, "career": career_chunks}, f)
    print("  pass-1 checkpoint written.")

    return _encode_and_save(args, job, t0, ckpt_dir, np.array(ids),
                            np.array(offsets, dtype=np.int64), F, bm25, ref,
                            profile_chunks, career_chunks)


def _encode_and_save(args, job, t0, ckpt_dir, ids, offsets, F, bm25, ref,
                     profile_chunks, career_chunks) -> int:
    n = len(profile_chunks)
    print(f"Pass 2/2: encoding {n} candidates x2 chunks with {EMBED_MODEL_NAME} (CPU) ...",
          flush=True)
    from redrob_ranker.embeddings import aspect_similarities, encode_aspect_queries
    q_emb, spans = encode_aspect_queries(job)
    emb_profile = encode_checkpointed(profile_chunks, "profile", ckpt_dir, args.batch_size)
    emb_career = encode_checkpointed(career_chunks, "career", ckpt_dir, args.batch_size)

    sims = np.maximum(
        aspect_similarities(emb_profile, q_emb, spans),
        aspect_similarities(emb_career, q_emb, spans),
    )

    meta = {
        "version": 1,
        "model": EMBED_MODEL_NAME,
        "n_candidates": n,
        "feature_names": FEATURE_NAMES,
        "source_size_bytes": args.candidates.stat().st_size,
        "source_name": args.candidates.name,
        "reference_date": ref.isoformat(),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    embeddings = None
    if args.save_embeddings:
        # mean of the two chunk embeddings, re-normalized — good single-vector
        # representation for the ChromaDB-backed API.
        m = (emb_profile + emb_career) / 2.0
        embeddings = m / np.linalg.norm(m, axis=1, keepdims=True)

    art.save(args.artifacts, ids=np.asarray(ids), features=F, aspect_sims=sims,
             bm25=bm25, offsets=np.asarray(offsets, dtype=np.int64), meta=meta,
             embeddings=embeddings)
    print(f"Artifacts written to {args.artifacts} in {time.perf_counter() - t0:.0f}s total.")
    print("Checkpoints can be deleted now: ", ckpt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
