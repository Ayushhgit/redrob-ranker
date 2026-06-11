"""Artifact store for the precompute -> rank handoff.

Precompute (unconstrained) writes plain NumPy arrays + a small meta.json.
The ranking step memory-maps them and never re-parses the 487 MB JSONL except
for the top-100 records, which it reads via stored byte offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

META = "meta.json"
FILES = {
    "ids": "candidate_ids.npy",          # (N,) <U12
    "features": "features.f32.npy",      # (N, n_features) float32
    "aspect_sims": "aspect_sims.f16.npy",# (N, n_aspects) float16
    "bm25": "bm25.f32.npy",              # (N,) float32
    "offsets": "offsets.i64.npy",        # (N,) byte offset of each JSONL line
}
EMBEDDINGS = "doc_embeddings.f16.npy"    # optional, for ChromaDB / API


@dataclass
class ArtifactBundle:
    ids: np.ndarray
    features: np.ndarray
    aspect_sims: np.ndarray
    bm25: np.ndarray
    offsets: np.ndarray
    meta: dict

    @property
    def reference_date(self) -> date:
        return date.fromisoformat(self.meta["reference_date"])


def save(out_dir: Path, *, ids, features, aspect_sims, bm25, offsets, meta: dict,
         embeddings=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / FILES["ids"], ids)
    np.save(out_dir / FILES["features"], features.astype(np.float32))
    np.save(out_dir / FILES["aspect_sims"], aspect_sims.astype(np.float16))
    np.save(out_dir / FILES["bm25"], bm25.astype(np.float32))
    np.save(out_dir / FILES["offsets"], offsets.astype(np.int64))
    if embeddings is not None:
        np.save(out_dir / EMBEDDINGS, embeddings.astype(np.float16))
    with open(out_dir / META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def available(art_dir: Path) -> bool:
    return all((art_dir / name).exists() for name in FILES.values()) \
        and (art_dir / META).exists()


def matches(art_dir: Path, candidates_path: Path) -> bool:
    """Cheap integrity check: artifacts were built from this exact file."""
    try:
        with open(art_dir / META, encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("source_size_bytes") == candidates_path.stat().st_size
    except (OSError, json.JSONDecodeError):
        return False


def load(art_dir: Path) -> ArtifactBundle:
    with open(art_dir / META, encoding="utf-8") as f:
        meta = json.load(f)
    return ArtifactBundle(
        ids=np.load(art_dir / FILES["ids"], mmap_mode="r"),
        features=np.load(art_dir / FILES["features"], mmap_mode="r"),
        aspect_sims=np.load(art_dir / FILES["aspect_sims"], mmap_mode="r"),
        bm25=np.load(art_dir / FILES["bm25"], mmap_mode="r"),
        offsets=np.load(art_dir / FILES["offsets"], mmap_mode="r"),
        meta=meta,
    )
