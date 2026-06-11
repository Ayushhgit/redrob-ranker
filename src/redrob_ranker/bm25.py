"""Lexical channel — BM25 over candidate evidence text.

The query is fixed (the JD's lexical anchors), so for the full pool the
per-candidate score is precomputed once and shipped as an artifact. The same
class also runs live for sandbox samples — small corpora fit easily in the
runtime budget.

Anchors can be multi-word phrases ("semantic search", "learning-to-rank"), so
scoring counts phrase occurrences in the raw text rather than tokenizing the
query, then applies the standard BM25 tf saturation and length normalization.
"""

from __future__ import annotations

import math
import re

import numpy as np

_WORD = re.compile(r"[a-z0-9+#./-]+")


class AnchorBM25:
    def __init__(self, anchors: list[str], k1: float = 1.4, b: float = 0.75):
        self.anchors = [a.lower() for a in anchors]
        self.k1 = k1
        self.b = b
        self._patterns = [re.compile(re.escape(a)) for a in self.anchors]

    def score(self, texts: list[str]) -> np.ndarray:
        n = len(texts)
        doc_len = np.array([len(_WORD.findall(t)) for t in texts], dtype=np.float32)
        avgdl = float(doc_len.mean()) if n else 1.0

        # term frequencies per anchor per doc
        tf = np.zeros((n, len(self.anchors)), dtype=np.float32)
        for j, pat in enumerate(self._patterns):
            for i, t in enumerate(texts):
                tf[i, j] = len(pat.findall(t))

        df = (tf > 0).sum(axis=0).astype(np.float32)
        idf = np.array([math.log(1 + (n - d + 0.5) / (d + 0.5)) for d in df], dtype=np.float32)

        norm = self.k1 * (1 - self.b + self.b * doc_len[:, None] / max(avgdl, 1.0))
        scores = (idf[None, :] * tf * (self.k1 + 1) / (tf + norm)).sum(axis=1)
        return scores.astype(np.float32)

    @staticmethod
    def normalize(scores: np.ndarray) -> np.ndarray:
        hi = np.quantile(scores, 0.99) if scores.size >= 100 else (scores.max() or 1.0)
        return np.clip(scores / max(float(hi), 1e-6), 0, 1).astype(np.float32)
