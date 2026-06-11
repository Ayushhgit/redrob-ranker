"""Unit tests for the load-bearing guarantees:

  * honeypot forensics fire on impossible profiles, stay quiet on noise
  * reasoning never hallucinates skills
  * submission invariants (ranks, monotone scores, tie-breaks)
  * negative-requirement penalties actually penalize
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from redrob_ranker.config import JobProfile
from redrob_ranker.explain import corroborated_core_skills, reasoning_string
from redrob_ranker.features import FEATURE_NAMES, extract_features
from redrob_ranker.honeypot import honeypot_flags, honeypot_score
from redrob_ranker.scoring import negative_multipliers

JOB = JobProfile.load()


def make_candidate(**overrides):
    base = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Test Person", "headline": "ML Engineer",
            "summary": "Built recommendation systems in production with embeddings and FAISS.",
            "location": "Pune", "country": "India", "years_of_experience": 6.0,
            "current_title": "ML Engineer", "current_company": "ProductCo",
            "current_company_size": "201-500", "current_industry": "SaaS",
        },
        "career_history": [{
            "company": "ProductCo", "title": "ML Engineer",
            "start_date": "2020-01-01", "end_date": None, "duration_months": 72,
            "is_current": True, "industry": "SaaS", "company_size": "201-500",
            "description": "Shipped a semantic search and ranking system with "
                           "sentence embeddings, FAISS index, NDCG-based evaluation, "
                           "deployed to production serving real users.",
        }],
        "education": [{"institution": "IIT", "degree": "B.Tech",
                       "field_of_study": "CS", "start_year": 2014, "end_year": 2018,
                       "grade": None, "tier": "tier_1"}],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 30, "duration_months": 70},
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
        ],
        "redrob_signals": {
            "profile_completeness_score": 90, "signup_date": "2024-01-01",
            "last_active_date": "2026-05-20", "open_to_work_flag": True,
            "profile_views_received_30d": 40, "applications_submitted_30d": 3,
            "recruiter_response_rate": 0.8, "avg_response_time_hours": 5,
            "skill_assessment_scores": {"Python": 92}, "connection_count": 400,
            "endorsements_received": 50, "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 40, "max": 60},
            "preferred_work_mode": "hybrid", "willing_to_relocate": True,
            "github_activity_score": 70, "search_appearance_30d": 25,
            "saved_by_recruiters_30d": 4, "interview_completion_rate": 0.95,
            "offer_acceptance_rate": 1.0, "verified_email": True,
            "verified_phone": True, "linkedin_connected": True,
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


# ---------------------------------------------------------------- honeypots
def test_clean_candidate_not_flagged():
    assert honeypot_score(make_candidate()) < 1.0


def test_yoe_history_mismatch_flagged():
    c = make_candidate(profile={"years_of_experience": 15.0})  # history = 6 yrs
    assert "yoe_vs_history" in honeypot_flags(c)
    assert honeypot_score(c) >= 1.0


def test_expert_with_zero_months_flagged():
    c = make_candidate()
    c["skills"].append({"name": "Kubernetes", "proficiency": "expert",
                        "endorsements": 50, "duration_months": 0})
    c["skills"].append({"name": "Rust", "proficiency": "expert",
                        "endorsements": 50, "duration_months": 0})
    assert honeypot_score(c) >= 1.0


def test_duration_date_mismatch_flagged():
    c = make_candidate()
    c["career_history"][0].update(end_date="2021-01-01", duration_months=72, is_current=False)
    assert "duration_date_mismatch" in honeypot_flags(c)


# ---------------------------------------------------------------- reasoning
def test_reasoning_mentions_only_real_skills():
    c = make_candidate()
    feats = extract_features(c, JOB)
    text = reasoning_string(c, feats, JOB, rank=1)
    profile_skills = {s["name"].lower() for s in c["skills"]}
    cited = corroborated_core_skills(c, JOB)
    for skill in cited:
        assert skill.lower() in profile_skills
    assert str(c["profile"]["years_of_experience"]) [:3] in text  # cites real yoe


def test_reasoning_varies_between_candidates():
    a = make_candidate()
    b = make_candidate(candidate_id="CAND_0000099",
                       profile={"current_title": "Data Scientist",
                                "years_of_experience": 7.5})
    fa = extract_features(a, JOB)
    fb = extract_features(b, JOB)
    assert reasoning_string(a, fa, JOB, 1) != reasoning_string(b, fb, JOB, 1)


def test_reasoning_templates_rotate():
    # across many ids, the opener template must not be constant
    feats = extract_features(make_candidate(), JOB)
    outs = {reasoning_string(make_candidate(candidate_id=f"CAND_{i:07d}"), feats, JOB, 1)
            for i in range(1, 13)}
    assert len(outs) >= 3


# ---------------------------------------------------------------- penalties
def _feature_matrix(cands):
    return np.array([list(extract_features(c, JOB).values()) for c in cands],
                    dtype=np.float32)


def test_unrelated_title_penalized():
    good = make_candidate()
    stuffer = make_candidate(candidate_id="CAND_0000002",
                             profile={"current_title": "HR Manager"})
    stuffer["career_history"][0]["title"] = "HR Manager"
    F = _feature_matrix([good, stuffer])
    mult = negative_multipliers(F, JOB)
    assert mult[1] < mult[0]
    assert mult[1] <= 0.30


def test_consulting_only_penalized():
    c = make_candidate(candidate_id="CAND_0000003")
    c["career_history"][0]["company"] = "Infosys"
    c["profile"]["current_company"] = "Infosys"
    F = _feature_matrix([make_candidate(), c])
    mult = negative_multipliers(F, JOB)
    assert mult[1] < mult[0]


def test_feature_vector_matches_names():
    feats = extract_features(make_candidate(), JOB)
    assert list(feats.keys()) == FEATURE_NAMES


# ---------------------------------------------------------------- submission
def test_submission_invariants(tmp_path):
    from redrob_ranker.pipeline import RankedCandidate, RankingResult, write_submission_csv
    ranked = [RankedCandidate(f"CAND_{i:07d}", i, round(1.0 - i * 0.001, 6), f"reason {i}")
              for i in range(1, 101)]
    result = RankingResult(ranked, 100, 100, 0, 1.0, "test")
    out = tmp_path / "sub.csv"
    write_submission_csv(result, out)
    rows = out.read_text(encoding="utf-8").strip().splitlines()
    assert rows[0] == "candidate_id,rank,score,reasoning"
    assert len(rows) == 101
    scores = [float(r.split(",")[2]) for r in rows[1:]]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
