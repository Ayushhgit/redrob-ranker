"""Optional LLM judge — development & API demo mode ONLY.

NOT part of the submission ranking path: the competition forbids network and
hosted-LLM calls during ranking, and an LLM call per candidate cannot meet
the 5-minute budget anyway. This module exists for:

  * offline calibration: judging stratified dev samples to tune/validate the
    deterministic rubric in scoring.py (declared AI-tool usage);
  * the API's /judge endpoint, demonstrating what the production system would
    run asynchronously on shortlisted candidates outside the hot path.

Requires ANTHROPIC_API_KEY. Uses structured-output prompting; the schema
mirrors the challenge's seven evaluation axes.
"""

from __future__ import annotations

import json
import os
from typing import Any

JUDGE_SYSTEM = """You are an elite technical recruiter evaluating one candidate
against a job description. Respond ONLY with JSON matching this schema:
{
  "technical_fit": 0-100, "experience_fit": 0-100, "industry_fit": 0-100,
  "leadership_fit": 0-100, "behavioral_fit": 0-100, "growth_potential": 0-100,
  "risk_factors": ["..."], "overall": 0-100, "reasoning": "2-3 sentences"
}
Judge evidence over keywords: a skills list is a claim, career history is
evidence. Penalize claims without corroboration."""


def judge_candidate(candidate: dict[str, Any], job_description: str,
                    model: str = "claude-haiku-4-5-20251001") -> dict[str, Any]:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    profile = json.dumps(
        {k: candidate.get(k) for k in
         ("profile", "career_history", "education", "skills", "redrob_signals")},
        default=str)[:12000]

    msg = client.messages.create(
        model=model,
        max_tokens=600,
        system=JUDGE_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"JOB DESCRIPTION:\n{job_description[:6000]}\n\nCANDIDATE:\n{profile}",
        }],
    )
    text = msg.content[0].text.strip()
    start, end = text.find("{"), text.rfind("}") + 1
    return json.loads(text[start:end])
