"""Profile forensics — honeypot detection.

The dataset contains ~80 honeypot candidates with subtly impossible profiles,
forced to relevance tier 0 in the hidden ground truth. Ranking any of them is
heavily penalized (>10% in top 100 disqualifies the submission).

Each check returns a weight; the sum is the honeypot score. Scores >=
HONEYPOT_THRESHOLD are excluded from the ranking outright. Weights are chosen
so that a single strong impossibility crosses the threshold while ordinary
data noise (which this synthetic dataset has plenty of) does not.

Verified against the pool: yoe-vs-history mismatches (42 found) and
expert-with-zero-months (21 found) together approximate the advertised ~80.
The last_active < signup inversion appears on ~7.5K profiles, so it is data
noise — weighted weakly and never decisive on its own.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


def _d(s: str | None):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def honeypot_flags(cand: dict[str, Any]) -> dict[str, float]:
    """Named consistency violations with weights."""
    flags: dict[str, float] = {}
    p = cand.get("profile", {})
    history = cand.get("career_history", [])
    skills = cand.get("skills", []) or []
    yoe = float(p.get("years_of_experience", 0.0))

    # 1. Claimed experience wildly inconsistent with career history.
    total_m = sum(j.get("duration_months", 0) for j in history)
    if history and abs(total_m / 12.0 - yoe) > 4.0:
        flags["yoe_vs_history"] = 1.0

    # 2. "expert" proficiency with zero months of use.
    n_expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and (s.get("duration_months", 0) or 0) == 0
    )
    if n_expert_zero >= 1:
        flags["expert_zero_months"] = 1.0 if n_expert_zero >= 2 else 0.7
    # Mass-claimed expertise with no usage time at all (spec's example pattern).
    n_expert = sum(1 for s in skills if s.get("proficiency") == "expert")
    if n_expert >= 8 and n_expert_zero >= n_expert * 0.5:
        flags["mass_expert_no_usage"] = 1.0

    # 3. Stated job duration contradicts its own start/end dates.
    for j in history:
        sd, ed = _d(j.get("start_date")), _d(j.get("end_date"))
        if sd and ed:
            months = (ed.year - sd.year) * 12 + (ed.month - sd.month)
            if abs(months - j.get("duration_months", 0)) > 12:
                flags["duration_date_mismatch"] = 1.0
                break

    # 4. Skill used longer than the whole career (plus slack for studies).
    max_skill_m = max(((s.get("duration_months", 0) or 0) for s in skills), default=0)
    if yoe > 0 and max_skill_m > yoe * 12 + 36:
        flags["skill_longer_than_career"] = 0.8

    # 5. More than one "current" job (moonlighting noise gets 2; >2 is impossible).
    n_current = sum(1 for j in history if j.get("is_current"))
    if n_current > 2:
        flags["many_current_jobs"] = 1.0
    elif n_current == 2:
        flags["two_current_jobs"] = 0.3

    # 6. Platform-date inversion — common dataset noise, weak signal only.
    rs = cand.get("redrob_signals", {})
    su, la = _d(rs.get("signup_date")), _d(rs.get("last_active_date"))
    if su and la and la < su:
        flags["active_before_signup"] = 0.15

    return flags


def honeypot_score(cand: dict[str, Any]) -> float:
    return sum(honeypot_flags(cand).values())
