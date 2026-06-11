"""Stage 3 — Embedding Engine.

Encodes one *evidence document* per candidate (headline + summary + career
descriptions) with a sentence-transformer, and the job's aspect queries on the
other side. Aspect similarity = max cosine over the queries in each aspect
group, giving a (N x n_aspects) matrix consumed by scoring.

Heavy encoding happens at precompute time. At rank time the model is only
needed for the sandbox fallback path (encoding <= a few hundred unseen
candidates on CPU, seconds of work). The model must already be present in the
local HF cache — `precompute.py --download-model` fetches it; the ranking
step itself never touches the network.
"""

from __future__ import annotations

import numpy as np

from .config import EMBED_MODEL_NAME, QUERY_PREFIX, JobProfile
from .scoring import ASPECT_ORDER

_model = None


def get_model():
    """Lazy singleton — torch import is slow and only needed when encoding."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    return _model


def encode_documents(texts: list[str], batch_size: int = 128,
                     show_progress: bool = False) -> np.ndarray:
    emb = get_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=show_progress, convert_to_numpy=True,
    )
    return emb.astype(np.float32)


def encode_aspect_queries(job: JobProfile) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Encode every aspect query (with the bge query instruction prefix).

    Returns (Q x dim) embeddings plus [start, end) spans per aspect group,
    in ASPECT_ORDER."""
    queries: list[str] = []
    spans: list[tuple[int, int]] = []
    for aspect in ASPECT_ORDER:
        group = job.aspect_queries[aspect]
        spans.append((len(queries), len(queries) + len(group)))
        queries.extend(QUERY_PREFIX + q for q in group)
    emb = get_model().encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32), spans


def aspect_similarities(doc_emb: np.ndarray, query_emb: np.ndarray,
                        spans: list[tuple[int, int]]) -> np.ndarray:
    """(N x n_aspects) max-cosine of each document against each aspect group."""
    sims = doc_emb @ query_emb.T  # embeddings are L2-normalized
    out = np.empty((doc_emb.shape[0], len(spans)), dtype=np.float32)
    for i, (a, b) in enumerate(spans):
        out[:, i] = sims[:, a:b].max(axis=1)
    return out
