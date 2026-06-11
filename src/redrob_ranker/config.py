"""Central configuration: paths, model names, runtime constants."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
ARTIFACT_DIR = Path(os.environ.get("REDROB_ARTIFACTS", REPO_ROOT / "artifacts"))

JOB_PROFILE_PATH = CONFIG_DIR / "job_profile.json"

# Embedding model: small, CPU-fast, strong retrieval quality (MTEB).
EMBED_MODEL_NAME = os.environ.get("REDROB_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
# bge models expect a query instruction prefix for asymmetric retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Fallback reference date if artifacts don't carry one (dataset is synthetic,
# activity dates cluster in 2026).
DEFAULT_REFERENCE_DATE = date(2026, 6, 1)

# Honeypot exclusion threshold (sum of weighted consistency violations).
HONEYPOT_THRESHOLD = 1.0

# Shortlist size taken from the cheap retrieval channels into full scoring.
SHORTLIST_SIZE = 1500

TOP_K = 100


@dataclass
class JobProfile:
    """Typed wrapper around config/job_profile.json (the Stage-1 requirement graph)."""

    raw: dict = field(repr=False)

    @classmethod
    def load(cls, path: Path = JOB_PROFILE_PATH) -> "JobProfile":
        with open(path, encoding="utf-8") as f:
            return cls(raw=json.load(f))

    @property
    def aspect_queries(self) -> dict[str, list[str]]:
        return self.raw["aspect_queries"]

    @property
    def lexical_anchors(self) -> list[str]:
        return self.raw["lexical_anchors"]

    @property
    def core_skills(self) -> list[str]:
        return self.raw["core_skills"]

    @property
    def adjacent_skills(self) -> list[str]:
        return self.raw["adjacent_skills"]

    @property
    def negative(self) -> dict:
        return self.raw["negative_requirements"]

    @property
    def titles(self) -> dict:
        return self.raw["title_relevance"]

    @property
    def behavioral(self) -> dict:
        return self.raw["behavioral_policy"]

    @property
    def weights(self) -> dict[str, float]:
        return self.raw["weights"]

    @property
    def locations(self) -> dict:
        return self.raw["locations"]

    @property
    def experience(self) -> dict:
        return self.raw["experience"]
