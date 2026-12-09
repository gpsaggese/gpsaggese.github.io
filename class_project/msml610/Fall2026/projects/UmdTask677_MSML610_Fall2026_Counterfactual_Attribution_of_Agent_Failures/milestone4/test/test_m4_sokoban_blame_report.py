"""
Stage 3.3's report: the frozen per-decision analysis on made-up records (no
live data, no network).
"""

import importlib.util
import pathlib
import sys
from typing import Any, Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)


def _report() -> Any:
    path = ROOT / "scripts" / "report_m4_sokoban_blame.py"
    spec = importlib.util.spec_from_file_location("blame_report", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REPORT = _report()
KEEP, REDECIDE = REPORT.KEEP, REPORT.REDECIDE


def _jobs(decisions: List[Dict], per_arm: int = 10) -> List[Dict]:
    """Manifest jobs for the given decisions, replicate by replicate."""
    out = []
    for rep in range(per_arm):
        for d in decisions:
            for arm in (KEEP, REDECIDE):
                out.append(
                    {
                        "job_id": f"{d['id']}:{arm}:rep{rep:02d}",
                        "decision_id": d["id"],
                        "arm": arm,
                        "replicate": rep,
                        "labels": {
                            "decision": int(d["id"].split(":d")[1]),
                            "at_pivot": d["pivot"],
                            "pivot_command": 2,
                        },
                    }
                )
    return out


def _rows(jobs: List[Dict], wins: Dict, errors=(), truncated=()) -> List[Dict]:
    """
    One row per job: the first `wins[(decision, arm)]` replicates win.
    """
    out = []
    for j in jobs:
        completed = j["job_id"] not in errors
        ending = "truncated" if j["job_id"] in truncated else "solved"
        won = (
            completed
            and ending == "solved"
            and j["replicate"] < wins.get((j["decision_id"], j["arm"]), 0)
        )
        if completed and not won and ending == "solved":
            ending = "move budget used up"
        out.append(
            {
                "job_id": j["job_id"],
                "decision_id": j["decision_id"],
                "arm": j["arm"],
                "replicate": j["replicate"],
                "status": "completed" if completed else "error",
                "completed": completed,
                "won": won,
                "ending": ending,
                "calls": 5,
                "cost_usd": 0.01,
                "truncated_replies": int(ending == "truncated"),
            }
        )
    return out


DECISIONS = [
    {"id": "g1:d01", "pivot": False},
    {"id": "g1:d02", "pivot": True},
    {"id": "g2:d01", "pivot": False},
]


def test_gain_and_floor() -> None:
    jobs = _jobs(DECISIONS)
    wins = {
        ("g1:d01", KEEP): 2,
        ("g1:d01", REDECIDE): 9,
        ("g1:d02", REDECIDE): 10,
    }
    out = REPORT.analyze(jobs, _rows(jobs, wins))
    by = {r["decision_id"]: r for r in out["decisions"]}
    assert by["g1:d01"]["G"] == pytest.approx(0.7)
    assert by["g1:d02"]["G"] == pytest.approx(1.0)
    # Both arms at 0 wins: uninformative, Fisher p 1, never resolved.
    assert by["g2:d01"]["uninformative"] and by["g2:d01"]["fisher_p"] == 1.0
    assert not by["g2:d01"]["resolved"]
    assert out["informative"] == 2
    # Holm over 3 decisions: the smallest p is multiplied by 3 (both are
    # rounded to 6 decimals in the report).
    assert by["g1:d02"]["holm_p"] == pytest.approx(
        min(1.0, 3 * by["g1:d02"]["fisher_p"]), abs=3e-6
    )
    assert out["resolved"] == ["g1:d01", "g1:d02"]
    assert out["keep_wins_at_pivot"] == []


def test_balanced_count_drops_the_highest_replicates() -> None:
    jobs = _jobs(DECISIONS)
    # Keep rep00 errored; re-decide wins only at replicate 9.
    rows = _rows(jobs, {}, errors={"g1:d01:keep_original_reply:rep00"})
    for r in rows:
        if r["job_id"] == "g1:d01:redecide_reply:rep09":
            r["won"], r["ending"] = True, "solved"
    out = REPORT.analyze(jobs, rows)
    d = out["decisions"][0]
    assert d["completed"] == {KEEP: 9, REDECIDE: 10}
    assert d["balanced_n"] == 9 and d["keep_n"] == 9 and d["redecide_n"] == 9
    # Re-decide's replicate 9 is dropped, so its win is not counted.
    assert d["redecide_wins"] == 0 and d["uninformative"]
    assert out["balanced_below_plan"] == ["g1:d01"]
    # The check with every completed continuation keeps it.
    every = out["check_every_completed"]["decisions"][0]
    assert every["redecide_wins"] == 1 and every["redecide_n"] == 10


def test_truncated_ending_is_not_won_and_listed() -> None:
    jobs = _jobs(DECISIONS)
    trunc = {"g2:d01:redecide_reply:rep00"}
    out = REPORT.analyze(
        jobs, _rows(jobs, {("g2:d01", REDECIDE): 5}, truncated=trunc)
    )
    d = {r["decision_id"]: r for r in out["decisions"]}["g2:d01"]
    assert d["redecide_wins"] == 4
    assert d["truncated_endings"][REDECIDE] == sorted(trunc)


def test_keep_win_at_pivot_is_flagged() -> None:
    jobs = _jobs(DECISIONS)
    out = REPORT.analyze(jobs, _rows(jobs, {("g1:d02", KEEP): 1}))
    assert out["keep_wins_at_pivot"] == ["g1:d02"]


def test_secondary_per_arm_and_game() -> None:
    jobs = _jobs(DECISIONS)
    rows = _rows(jobs, {("g1:d01", REDECIDE): 3})
    out = REPORT.analyze(jobs, rows)
    sec = REPORT.secondary(rows, out["decisions"])
    assert sec["per_arm"][REDECIDE]["wins"] == 3
    assert sec["per_arm"][KEEP]["continuations"] == 30
    assert [d["decision"] for d in sec["per_game"]["g1"]] == [1, 2]


def test_pooled_pivots_is_exploratory_and_pools_balanced_counts() -> None:
    decisions = DECISIONS + [{"id": "g2:d02", "pivot": True}]
    jobs = _jobs(decisions)
    wins = {("g1:d02", REDECIDE): 4, ("g2:d02", REDECIDE): 1}
    # One keep error on a pivot drops that pivot to 9 per arm.
    rows = _rows(jobs, wins, errors={"g2:d02:keep_original_reply:rep03"})
    out = REPORT.analyze(jobs, rows)
    pool = REPORT.pooled_pivots(out["decisions"])
    assert pool["pivots"] == ["g1:d02", "g2:d02"]
    assert (pool["keep_wins"], pool["keep_n"]) == (0, 19)
    assert (pool["redecide_wins"], pool["redecide_n"]) == (5, 19)
    assert pool["difference"] == pytest.approx(5 / 19, abs=1e-4)
    low, high = REPORT._AB.newcombe(5, 19, 0, 19)
    assert pool["newcombe_95"] == [round(low, 4), round(high, 4)]
    assert "not pre-specified" in pool["label"]
    # Descriptive only: no p-value is offered.
    assert not any("p" == k or k.endswith("_p") for k in pool)
