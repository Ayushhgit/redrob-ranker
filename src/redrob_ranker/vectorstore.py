"""ChromaDB integration — production-style vector store for the API service.

The constrained ranking step uses raw NumPy (faster, smaller, zero deps at
runtime); the API uses ChromaDB for ad-hoc semantic candidate search and for
serving as the system's durable index in a deployment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ARTIFACT_DIR

COLLECTION = "redrob_candidates"


def build_collection(artifact_dir: Path = ARTIFACT_DIR,
                     persist_dir: Path | None = None):
    """Load precomputed document embeddings into a persistent Chroma collection."""
    import chromadb

    from . import artifacts as art

    emb_path = artifact_dir / art.EMBEDDINGS
    if not emb_path.exists():
        raise FileNotFoundError(
            f"{emb_path} missing — run precompute.py with --save-embeddings")

    bundle = art.load(artifact_dir)
    embeddings = np.load(emb_path).astype(np.float32)
    ids = [str(x) for x in np.asarray(bundle.ids)]

    client = chromadb.PersistentClient(path=str(persist_dir or artifact_dir / "chroma"))
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    batch = 4096
    for i in range(0, len(ids), batch):
        col.upsert(ids=ids[i:i + batch], embeddings=embeddings[i:i + batch].tolist())
    return col


def get_collection(artifact_dir: Path = ARTIFACT_DIR):
    import chromadb
    client = chromadb.PersistentClient(path=str(artifact_dir / "chroma"))
    return client.get_collection(COLLECTION)


def semantic_search(query: str, top_k: int = 20, artifact_dir: Path = ARTIFACT_DIR):
    """Free-text candidate search over the indexed pool."""
    from .config import QUERY_PREFIX
    from .embeddings import get_model

    col = get_collection(artifact_dir)
    q = get_model().encode([QUERY_PREFIX + query], normalize_embeddings=True)
    res = col.query(query_embeddings=q.tolist(), n_results=top_k)
    return [
        {"candidate_id": cid, "similarity": 1.0 - dist}
        for cid, dist in zip(res["ids"][0], res["distances"][0])
    ]
