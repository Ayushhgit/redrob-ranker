"""FastAPI service — the production face of the ranking system.

Endpoints:
  GET  /health                       liveness + artifact status
  POST /rank                         rank an uploaded JSONL of candidates (sandbox path)
  GET  /rank/top?k=100               top-K over the precomputed full pool
  GET  /candidates/{id}/explanation  full structured explanation for one candidate
  GET  /search?q=...                 free-text semantic search (ChromaDB)
  POST /judge                        optional LLM judge (demo; needs ANTHROPIC_API_KEY)

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException, Query, UploadFile
from pydantic import BaseModel

from redrob_ranker import artifacts as art
from redrob_ranker.config import ARTIFACT_DIR, JobProfile, TOP_K
from redrob_ranker.pipeline import RankingPipeline

app = FastAPI(
    title="Redrob Candidate Ranking API",
    description="Hybrid retrieval + evidence-weighted reranking + recruiter simulation",
    version="1.0.0",
)

_job = JobProfile.load()
_default_candidates = os.environ.get("REDROB_CANDIDATES")  # path to full pool, optional


class RankRow(BaseModel):
    candidate_id: str
    rank: int
    score: float
    reasoning: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "artifacts_ready": art.available(ARTIFACT_DIR),
        "full_pool_configured": bool(_default_candidates),
    }


@app.post("/rank", response_model=list[RankRow])
async def rank_upload(file: UploadFile, top_k: int = Query(default=TOP_K, le=100)):
    """Rank an uploaded candidates JSONL (<= a few thousand rows; live path)."""
    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        result = RankingPipeline(job=_job).run(tmp_path, top_k=top_k)
    finally:
        tmp_path.unlink(missing_ok=True)
    return [RankRow(candidate_id=r.candidate_id, rank=r.rank,
                    score=r.score, reasoning=r.reasoning) for r in result.ranked]


@app.get("/rank/top")
def rank_full_pool(k: int = Query(default=TOP_K, le=100), explain: bool = False):
    """Top-K over the precomputed full pool (requires artifacts + REDROB_CANDIDATES)."""
    if not _default_candidates:
        raise HTTPException(503, "REDROB_CANDIDATES env var not set on the server")
    result = RankingPipeline(job=_job).run(Path(_default_candidates), top_k=k,
                                           with_explanations=explain)
    if explain:
        return [r.explanation for r in result.ranked]
    return [{"candidate_id": r.candidate_id, "rank": r.rank,
             "score": r.score, "reasoning": r.reasoning} for r in result.ranked]


@app.get("/candidates/{candidate_id}/explanation")
def candidate_explanation(candidate_id: str):
    if not _default_candidates:
        raise HTTPException(503, "REDROB_CANDIDATES env var not set on the server")
    result = RankingPipeline(job=_job).run(Path(_default_candidates), top_k=TOP_K,
                                           with_explanations=True)
    for r in result.ranked:
        if r.candidate_id == candidate_id:
            return r.explanation
    raise HTTPException(404, f"{candidate_id} not in the current top-{TOP_K}")


@app.get("/search")
def search(q: str, k: int = Query(default=20, le=100)):
    """Free-text semantic search over the indexed pool (ChromaDB)."""
    from redrob_ranker.vectorstore import semantic_search
    try:
        return semantic_search(q, top_k=k)
    except Exception as e:  # collection not built yet
        raise HTTPException(503, f"vector index unavailable: {e}") from e


@app.post("/judge")
def judge(candidate: dict):
    """Optional LLM judge (demo mode; not used in the competition ranking path)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "ANTHROPIC_API_KEY not configured")
    from redrob_ranker.llm_judge import judge_candidate
    jd_path = Path(__file__).resolve().parents[1] / "docs" / "job_description.md"
    jd = jd_path.read_text(encoding="utf-8") if jd_path.exists() else json.dumps(_job.raw)
    return judge_candidate(candidate, jd)
