"""Pseudo-ground-truth for local validation (no labels are released).

Builds graded relevance tiers (0-4) from a *deliberately different* signal
combination than the ranker uses — a holistic recruiter checklist evaluated
directly on raw records — so local metrics are a sanity check rather than the
ranker grading its own homework. The two systems share primitive extractors
(career text, honeypot forensics) but none of the fused scoring.

Tier rubric (mirrors the JD's own language):
  4  core AI/retrieval title + production retrieval evidence + reachable, in band
  3  strong evidence of production ML/retrieval work, minor gaps
  2  adjacent: solid engineer with partial ML/retrieval signals
  1  weak: generic engineer, no ML evidence
  0  unrelated title, keyword stuffer, or honeypot
"""

from __future__ import annotations

from pathlib import Path

from ..config import HONEYPOT_THRESHOLD, JobProfile
from ..features import career_text
from ..honeypot import honeypot_score
from ..textbanks import EVIDENCE_BANKS


def tier_for(cand: dict, job: JobProfile) -> int:
    if honeypot_score(cand) >= HONEYPOT_THRESHOLD:
        return 0

    p = cand.get("profile", {})
    title = (p.get("current_title") or "").lower()
    titles = job.titles
    title_core = any(t in title for t in titles["core"])
    title_unrelated = any(t in title for t in titles["unrelated"])

    text = career_text(cand)
    retrieval = len(EVIDENCE_BANKS["retrieval_ranking"].findall(text))
    ml = len(EVIDENCE_BANKS["embeddings_ml"].findall(text))
    production = len(EVIDENCE_BANKS["production"].findall(text))

    if title_unrelated:
        return 0  # the JD: "no matter how perfect their skill list looks"

    yoe = float(p.get("years_of_experience", 0))
    in_band = 4.0 <= yoe <= 11.0
    rs = cand.get("redrob_signals", {})
    reachable = (rs.get("recruiter_response_rate", 0) >= 0.2
                 and (p.get("country") or "").lower() == "india")

    strong_evidence = retrieval >= 2 and production >= 2
    some_evidence = (retrieval >= 1 and production >= 1) or (ml >= 3 and production >= 2)

    if title_core and strong_evidence and in_band and reachable:
        return 4
    if strong_evidence or (title_core and some_evidence and in_band):
        return 3
    if some_evidence or (title_core and ml >= 1):
        return 2
    if ml >= 1 or retrieval >= 1:
        return 1
    return 0


def build(candidates_path: Path, job: JobProfile | None = None) -> dict[str, int]:
    from ..pipeline import iter_candidates
    job = job or JobProfile.load()
    return {rec["candidate_id"]: tier_for(rec, job)
            for _, rec in iter_candidates(candidates_path)}
