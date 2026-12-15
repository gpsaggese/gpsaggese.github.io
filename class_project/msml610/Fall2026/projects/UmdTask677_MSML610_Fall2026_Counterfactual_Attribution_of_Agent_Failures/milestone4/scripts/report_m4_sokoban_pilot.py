#!/usr/bin/env python3
"""
Report the stage 3.1 Sokoban pilot from its live records.

Every game's ending is classified (solved, dead square, move budget used up,
step limit, truncated, or other), and truncated replies are counted per game.
A truncated reply hit the output-token limit with no command: a harness limit,
not an agent decision. The frozen slack rule is applied only to games with no
truncated reply; if too few such games remain, the pilot is inconclusive and
no slack is chosen.

Reads  : `experiments/<stage>/`: the manifest, `results_live.json`,
         the ledger (read-only) and the store's tapes (read-only); the M1 chess
         tapes (read-only) for the chess comparison
Writes : `report.json` and `REPORT.md` in the stage folder; `REPORT.md` ends
         with the hand-written `fix_proposal.md`, if present

Usage:
> .venv/bin/python scripts/report_m4_sokoban_pilot.py
> .venv/bin/python scripts/report_m4_sokoban_pilot.py --stage m4_sokoban_pilot_v2

For a stage with a cap on steps per command, the move-cap and slack estimates
are replaced by the measured decisions (calls, refused over-long commands,
winnable decisions of failed games).

No model calls, no network.
"""

import argparse
import gzip
import json
import logging
import math
import pathlib
import sqlite3
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import m3_runtime.policies as m3poli  # noqa: E402
import sokoban_lite.blame_selection as sokbls  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_pilot_v1"
TITLES = {
    "m4_sokoban_pilot_v1": "# M4 Stage 3.1: Sokoban Pilot",
    "m4_sokoban_pilot_v2": "# M4 Stage 3.1b: Second Sokoban Pilot",
    "m4_sokoban_runs_v1": "# M4 Stage 3.2: Sokoban Natural Runs",
}
PILOT2 = "m4_sokoban_pilot_v2"
# Board output of a `play move` refused by the cap (`sokoban_lite.capped`).
REFUSED = "steps per command;"
BLOCKED = "is blocked by a wall"
NANO = m3poli.NANO
# Finish reasons that mean the output-token limit was reached.
LIMIT_REASONS = ("length", "max_tokens")
ENDINGS = (
    "solved",
    "dead square",
    "move budget used up",
    "step limit",
    "truncated",
    "format errors",
    "other",
)
# M3 chess runs at effort high (from their REPORT.md files).
M3_HIGH = [
    ("M3 effort screen (high)", 32_000, 24, 729),
    ("M3 effort confirmation (high)", 64_000, 19, 2194),
]
# Least games per slack for the frozen rule (as frozen).
MIN_GAMES = 6
# Caps on steps per `play move` to estimate (None: no cap, as in the pilot).
CAPS = (None, 10, 5, 3, 1)
# Slacks to estimate failure rates at, from the pilot's solved games.
SLACK_GRID = (0, 1, 2, 3, 4, 5, 6, 8, 10)
# Haiku 5.5 prices, nano-dollars per token (registry `H5`, below 100k input).
OUT_NANO, WRITE_NANO, READ_NANO = 500, 125, 10


# #############################################################################
# Statistics
# #############################################################################


def wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """
    Return the Wilson 95% interval for k successes out of n.

    :param k: successes
    :param n: trials
    :return: (low, high); (0, 1) if n is 0
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _dist(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "max": None, "total": 0}
    out = {
        "n": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
        "total": round(sum(values), 4),
    }
    return out


def slack_rule(
    per_slack: Dict[int, Dict], approver_decides: bool = False
) -> Dict[str, Any]:
    """
    Apply the frozen slack rule to the clean games.

    :param per_slack: slack -> {"games", "failed"} over clean games
    :param approver_decides: if no slack is in the band, the approver sets the
        slack (second pilot) instead of a further pilot (first pilot)
    :return: chosen slack (None if inconclusive) and the reason
    """
    short = [s for s, v in per_slack.items() if v["games"] < MIN_GAMES]
    eligible = []
    for slack, v in sorted(per_slack.items()):
        if v["games"] < MIN_GAMES:
            continue
        rate = v["failed"] / v["games"]
        if 1 / 3 <= rate <= 2 / 3:
            eligible.append((abs(rate - 0.5), -slack, slack))
    if short:
        out = {
            "chosen_slack": None,
            "conclusive": False,
            "reason": f"inconclusive: slack {short} has fewer than "
            f"{MIN_GAMES} games without a truncated reply; no slack is chosen",
        }
    elif eligible:
        out = {
            "chosen_slack": sorted(eligible)[0][2],
            "conclusive": True,
            "reason": "failure rate in [1/3, 2/3] among games without a "
            "truncated reply",
        }
    else:
        out = {
            "chosen_slack": None,
            "conclusive": True,
            "reason": "no slack has a failure rate in [1/3, 2/3] among games "
            "without a truncated reply: as frozen, "
            + (
                "the approver sets stage 3.2's slack from the per-slack "
                "rates, without a third pilot"
                if approver_decides
                else "a second small pilot under a new manifest"
            ),
        }
    if approver_decides:
        # The second pilot's frozen rule: give each slack's side of the band.
        out["sides"] = {
            slack: (
                f"fewer than {MIN_GAMES} clean games"
                if v["games"] < MIN_GAMES
                else "below the band (too easy)"
                if v["failed"] / v["games"] < 1 / 3
                else "above the band (too hard)"
                if v["failed"] / v["games"] > 2 / 3
                else "in the band"
            )
            for slack, v in sorted(per_slack.items())
        }
    return out


# #############################################################################
# Records
# #############################################################################


def _ledger(path: pathlib.Path) -> List[Dict]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = [
            {
                "job_id": r[0],
                "status": r[1],
                "liability": r[2],
                "usage": json.loads(r[3]) if r[3] else None,
            }
            for r in db.execute(
                "select job_id, status, liability, usage_json from requests"
                " order by created"
            )
        ]
    finally:
        db.close()
    return rows


def _tape_calls(store: pathlib.Path, branch_id: Optional[str]) -> List[Dict]:
    """Each model call: finish reason, whether it had a command, seconds."""
    if not branch_id:
        return []
    path = store / "tapes" / f"{branch_id}.jsonl"
    if not path.exists():
        return []
    calls = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["kind"] != "model_call":
            continue
        r = e["response"]
        at_limit = r.get("finish_reason") in LIMIT_REASONS
        no_command = bool(r.get("format_error"))
        calls.append(
            {
                "at_limit": at_limit,
                "truncated": at_limit and no_command,
                "format_error": no_command,
                "seconds": e["meta"].get("seconds"),
            }
        )
    return calls


def _tape_commands(store: pathlib.Path, branch_id: Optional[str]) -> Dict:
    """Count refused (over the cap), blocked and `play show` commands."""
    out = {"refused": 0, "blocked": 0, "show": 0}
    path = store / "tapes" / f"{branch_id}.jsonl"
    if not branch_id or not path.exists():
        return out
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["kind"] != "command":
            continue
        text = (e.get("response") or {}).get("output", "")
        command = (e.get("request") or {}).get("command", "").strip()
        out["refused"] += REFUSED in text
        out["blocked"] += BLOCKED in text
        out["show"] += command == "play show"
    return out


def capped_decisions(games: List[Dict], chess: Dict) -> Dict:
    """
    Measure the decisions of a stage with a cap on steps per command.

    :param games: per-game rows of the report
    :param chess: `chess_decisions()`
    :return: calls, refusals and winnable decisions, with chess for reference
    """
    failed = [g for g in games if g["status"] == "completed" and not g["solved"]]
    out = {
        "calls_per_solved_game": _dist(
            [g["model_calls"] for g in games if g["solved"]]
        ),
        "calls_per_failed_game": _dist([g["model_calls"] for g in failed]),
        "refused_commands": sum(g["refused_commands"] for g in games),
        "games_with_refusals": sum(g["refused_commands"] > 0 for g in games),
        "show_commands": sum(g["show_commands"] for g in games),
        # Move commands up to and including the pivot: taken while winnable.
        "winnable_decisions_per_failed_game": [
            min(g["pivot_command"], g["commands"])
            if g["pivot_command"]
            else g["commands"]
            for g in failed
        ],
        "chess_m2_winnable_decisions_per_failed_run": chess[
            "m2_winnable_decisions_per_failed_run"
        ],
    }
    return out


def classify(result: Dict, calls: List[Dict]) -> str:
    """
    Classify how a game ended.

    :param result: the job's record
    :param calls: its model calls from `_tape_calls()`
    :return: one of `ENDINGS`
    """
    out = result.get("outcome") or {}
    if result["status"] != "completed":
        ending = "other"
    elif out.get("won"):
        ending = "solved"
    elif out.get("end") == "box_on_dead_square":
        ending = "dead square"
    elif out.get("end") == "out_of_moves":
        ending = "move budget used up"
    elif out.get("exit_status") == "LimitsExceeded":
        ending = "step limit"
    elif out.get("exit_status") == "RepeatedFormatError":
        # The run of format errors that ended the game.
        last = calls[-3:]
        ending = (
            "truncated" if any(c["truncated"] for c in last) else "format errors"
        )
    else:
        ending = "other"
    return ending


def m1_chess_replies() -> Dict[str, Any]:
    """
    Count the M1 chess replies (Haiku 5.5, default effort) at their limit.

    :return: replies, at the limit, output-token percentiles, max_tokens
    """
    tapes = m4offl.M1_STORE / "tapes"
    outs, at_limit, max_tokens = [], 0, set()
    for path in sorted(tapes.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if (
                e["kind"] != "model_call"
                or e["response"].get("source") != "model"
            ):
                continue
            max_tokens.add(e["request"]["sampling"]["max_tokens"])
            at_limit += e["response"].get("finish_reason") in LIMIT_REASONS
            usage = e["response"].get("usage") or {}
            if usage.get("completion_tokens") is not None:
                outs.append(usage["completion_tokens"])
    outs.sort()
    out = {
        "replies": len(outs),
        "at_limit": at_limit,
        "max_tokens": sorted(max_tokens),
        "median": outs[len(outs) // 2],
        "p99": outs[int(len(outs) * 0.99)],
    }
    return out


def chess_decisions() -> Dict[str, Any]:
    """
    Count model calls per M1 chess game and decisions per M2 failed run.

    :return: calls per M1 game (from the store) and M2 decisions per run
    """
    db = sqlite3.connect(
        f"file:{m4offl.M1_STORE / 'manifest.sqlite'}?mode=ro&immutable=1",
        uri=True,
    )
    try:
        roots = [
            r[0]
            for r in db.execute(
                "select branch_id from branches where parent_snapshot_id is null"
            )
        ]
    finally:
        db.close()
    calls = []
    for branch_id in roots:
        tape = m4offl.M1_STORE / "tapes" / f"{branch_id}.jsonl"
        calls.append(
            sum(
                json.loads(line)["kind"] == "model_call"
                for line in tape.read_text().splitlines()
            )
        )
    m2 = json.loads((m4offl.M2_DIRECT / "experiment_manifest.json").read_text())
    per_run: Dict[str, List[bool]] = {}
    for d in sorted(m2["decisions"], key=lambda d: int(d["step"])):
        per_run.setdefault(d["branch_id"], []).append(
            d["oracle_before_win"] == "True"
        )
    out = {
        "m1_calls_per_game": _dist(calls),
        "m2_decisions_per_failed_run": [len(v) for v in per_run.values()],
        "m2_winnable_decisions_per_failed_run": [
            sum(v) for v in per_run.values()
        ],
    }
    return out


def move_cap_estimate(games: List[Dict], usage: Dict[str, List[Dict]]) -> Dict:
    """
    Estimate decisions and cost per game under a cap on steps per command.

    Assumes the agent plays the same moves, split into commands of at most
    `cap` steps; non-move calls (format errors, `play show`) stay. Each added
    call costs the median output of the pilot's later, untruncated replies,
    plus cached input: the previous prompt read from cache and the median
    growth written to it.

    :param games: per-game rows of the report
    :param usage: job id -> its ledger usage rows, in order
    :return: assumptions and, per cap, decisions and cost per game
    """
    later, growth = [], []
    for rows in usage.values():
        for prev, cur in zip(rows, rows[1:]):
            growth.append(cur["prompt_tokens"] - prev["prompt_tokens"])
        later += [u["completion_tokens"] for u in rows[1:]]
    later_median = statistics.median([t for t in later if t < max(later)] or [0])
    step = statistics.median(growth) if growth else 0
    used = [g for g in games if g["command_lengths"]]
    per_cap = {}
    for cap in CAPS:
        calls, costs, failed_calls, winnable = [], [], [], []
        for g in used:
            rows = usage.get(g["job_id"], [])
            other = g["model_calls"] - len(g["command_lengths"])
            moves = sum(
                math.ceil(n / cap) if cap else 1 for n in g["command_lengths"]
            )
            n_calls = other + moves
            added = max(0, n_calls - g["model_calls"])
            prompt = rows[-1]["prompt_tokens"] if rows else 0
            extra = sum(
                later_median * OUT_NANO
                + step * WRITE_NANO
                + (prompt + step * (i - 1)) * READ_NANO
                for i in range(1, added + 1)
            )
            calls.append(n_calls)
            costs.append((g["cost_usd"] * NANO + extra) / NANO)
            if not g["solved"]:
                failed_calls.append(n_calls)
                # Move commands up to and including the pivot (the command
                # after which the referee's solver finds no win in the moves
                # left), split by the cap: the decisions taken while winnable.
                upto = g["command_lengths"][: g["pivot_command"] or 0]
                winnable.append(
                    sum(math.ceil(n / cap) if cap else 1 for n in upto)
                )
        per_cap["none" if cap is None else str(cap)] = {
            "calls_per_game": _dist(calls),
            "calls_per_failed_game": _dist(failed_calls),
            "winnable_decisions_per_failed_game": winnable,
            "cost_per_game_usd": _dist(costs),
        }
    out = {
        "games": len(used),
        "excluded": [g["job_id"] for g in games if not g["command_lengths"]],
        "later_reply_median_tokens": later_median,
        "prompt_growth_per_call_tokens": step,
        "assumption": "same moves, split into commands of at most the cap; "
        "the agent may plan differently when it cannot send a whole solution",
        "per_cap": per_cap,
    }
    return out


def slack_estimate(games: List[Dict]) -> Dict:
    """
    Estimate the failure rate at smaller slacks from the pilot's clean games.

    A game fails at slack s if it was not solved, or it was solved with more
    than optimal + s moves. Valid only up to the game's own slack, and only if
    the agent plays the same moves with a smaller budget.

    :param games: per-game rows of the report
    :return: excess moves of solved games and estimated failures per slack
    """
    clean = [g for g in games if g["clean"]]
    excess = sorted(g["moves_used"] - g["optimal"] for g in clean if g["solved"])
    per_slack = {}
    for s in SLACK_GRID:
        pool = [g for g in clean if g["slack"] >= s]
        failed = sum(
            (not g["solved"]) or (g["moves_used"] - g["optimal"] > s)
            for g in pool
        )
        per_slack[str(s)] = {
            "games": len(pool),
            "failed": failed,
            "failure_rate": round(failed / len(pool), 3) if pool else None,
        }
    out = {
        "excess_moves_of_solved_clean_games": excess,
        "per_slack": per_slack,
        "assumption": "the agent plays the same moves with a smaller budget",
    }
    return out


def build_report(stage_dir: pathlib.Path) -> Dict[str, Any]:
    """
    Build the pilot report from the stage's records.

    :param stage_dir: stage folder
    :return: report
    """
    manifest = json.loads((stage_dir / "experiment_manifest.json").read_text())
    # Large stages ship their results gzipped, so read either form.
    _rp = stage_dir / "results_live.json"
    _gz = _rp.with_name(_rp.name + ".gz")
    results = json.loads(
        _rp.read_text() if _rp.exists() else gzip.open(_gz, "rt").read()
    )
    ledger = _ledger(stage_dir / "ledger.sqlite")
    order = [j["job_id"] for j in manifest["jobs"]]
    jobs = {j["job_id"]: j for j in manifest["jobs"]}
    policy = m3poli.policy_for(manifest["policy"]["key"])
    capped = manifest["design"].get("max_steps_per_command")
    games = []
    for r in sorted(results, key=lambda r: order.index(r["job_id"])):
        labels = jobs[r["job_id"]]["labels"]
        rows = [x for x in ledger if x["job_id"] == r["job_id"]]
        usage = [x["usage"] for x in rows if x["usage"]]
        calls = _tape_calls(stage_dir / "store", r.get("branch_id"))
        out = r.get("outcome") or {}
        truncated = sum(c["truncated"] for c in calls)
        counts = (
            _tape_commands(stage_dir / "store", r.get("branch_id"))
            if capped
            else {}
        )
        games.append(
            {
                "job_id": r["job_id"],
                "level_id": labels["level_id"],
                "slack": labels["slack_moves"],
                "optimal": labels["optimal_moves"],
                "move_limit": labels["move_limit"],
                "status": r["status"],
                "ending": classify(r, calls),
                "solved": bool(out.get("won")),
                "truncated_replies": truncated,
                "clean": r["status"] == "completed" and truncated == 0,
                "at_limit_with_command": sum(
                    c["at_limit"] and not c["truncated"] for c in calls
                ),
                "model_calls": r.get("model_calls", 0),
                "format_errors": r.get("format_errors", 0),
                "commands": len(out.get("commands", [])),
                "command_lengths": [len(c) for c in out.get("commands", [])],
                **(
                    {
                        "refused_commands": counts["refused"],
                        "blocked_commands": counts["blocked"],
                        "show_commands": counts["show"],
                    }
                    if capped
                    else {}
                ),
                "moves_used": out.get("moves_used"),
                "pivot_command": out.get("pivot_command"),
                "cost_usd": round(sum(x["liability"] for x in rows) / NANO, 4),
                "output_tokens": sum(u["completion_tokens"] for u in usage),
                "seconds_per_call": _dist(
                    [c["seconds"] for c in calls if c["seconds"] is not None]
                )["mean"],
            }
        )
    completed = [g for g in games if g["status"] == "completed"]
    clean = [g for g in completed if g["clean"]]
    endings = {e: sum(g["ending"] == e for g in games) for e in ENDINGS}
    per_slack_all, per_slack_clean = {}, {}
    for slack in manifest["tasks"]["slacks"]:
        for target, pool in (
            (per_slack_all, completed),
            (per_slack_clean, clean),
        ):
            gs = [g for g in pool if g["slack"] == slack]
            failed = sum(not g["solved"] for g in gs)
            low, high = wilson(failed, len(gs))
            target[slack] = {
                "games": len(gs),
                "solved": len(gs) - failed,
                "failed": failed,
                "failure_rate": round(failed / len(gs), 3) if gs else None,
                "wilson_95": [round(low, 3), round(high, 3)],
                "endings": {
                    e: sum(g["ending"] == e for g in gs)
                    for e in ENDINGS
                    if any(g["ending"] == e for g in gs)
                },
            }
    usage = [x["usage"] for x in ledger if x["usage"]]
    outs = [u["completion_tokens"] for u in usage]
    by_status: Dict[str, int] = {}
    for x in ledger:
        by_status[x["status"]] = by_status.get(x["status"], 0) + 1
    total = sum(x["liability"] for x in ledger) / NANO
    at_limit = sum(o >= policy.max_output for o in outs)
    below = [o for o in outs if o < policy.max_output]
    report = {
        "schema": "caaf.m4.sokoban_pilot_report/2",
        "stage": manifest["stage"],
        "design_sha256": m4stag.design_sha256(manifest),
        "cap_usd": manifest["authorization"]["authorized_usd"],
        "games_in_manifest": len(manifest["jobs"]),
        "games_recorded": len(games),
        "games_completed": len(completed),
        "games_clean": len(clean),
        "endings": endings,
        "truncated_replies": sum(g["truncated_replies"] for g in games),
        "games_with_truncation": sum(g["truncated_replies"] > 0 for g in games),
        "ledger": {
            "total_usd": round(total, 4),
            "within_cap": total <= manifest["authorization"]["authorized_usd"],
            "requests": len(ledger),
            "by_status": by_status,
            "usd_per_request": round(total / len(ledger), 5) if ledger else None,
            "max_output_tokens": policy.max_output,
            "replies_at_limit": at_limit,
            "output_tokens": _dist(outs),
            "output_tokens_below_limit": _dist(below),
        },
        "cost_per_game_usd": _dist([g["cost_usd"] for g in completed]),
        "cost_per_clean_game_usd": _dist([g["cost_usd"] for g in clean]),
        "calls_per_game": _dist([g["model_calls"] for g in completed]),
        "calls_per_clean_game": _dist([g["model_calls"] for g in clean]),
        "seconds_per_call": _dist(
            [g["seconds_per_call"] for g in games if g["seconds_per_call"]]
        ),
        "per_slack_all_games": per_slack_all,
        "per_slack_clean_games": per_slack_clean,
        "slack_rule": slack_rule(
            per_slack_clean,
            "without a third pilot" in manifest["analysis"]["slack_rule"],
        )
        if "slack_rule" in manifest["analysis"]
        else None,
        "move_cap_estimate": None
        if capped
        else move_cap_estimate(
            games,
            {
                j: [
                    x["usage"] for x in ledger if x["job_id"] == j and x["usage"]
                ]
                for j in order
            },
        ),
        "slack_estimate": None if capped else slack_estimate(games),
        "chess_comparison": {
            "decisions": chess_decisions(),
            "m1_default_effort": m1_chess_replies(),
            "m3_high_effort": [
                {"run": n, "max_tokens": m, "at_limit": k, "replies": t}
                for n, m, k, t in M3_HIGH
            ],
        },
        "games": games,
    }
    if capped:
        report["max_steps_per_command"] = capped
        report["capped_decisions"] = capped_decisions(
            games, report["chess_comparison"]["decisions"]
        )
        # Replies the 16,000-token limit of pilot 1 (and of chess) would cut.
        report["capped_decisions"]["replies_above_16000_tokens"] = sum(
            o > m3poli.H5.max_output for o in outs
        )
        pilot1 = stage_dir.parent / STAGE / "report.json"
        runs = "blame_selection_3_3" in manifest["analysis"]
        if runs:
            report.update(_runs_sections(stage_dir, manifest, results, games))
        elif pilot1.exists():
            ref = json.loads(pilot1.read_text())
            report["pilot1_reference"] = {
                "cost_per_game_usd_mean": ref["cost_per_game_usd"]["mean"],
                "cap_estimate_cost_per_game_usd_mean": ref["move_cap_estimate"][
                    "per_cap"
                ][str(capped)]["cost_per_game_usd"]["mean"],
                "clean_failure_rates": {
                    k: v["failure_rate"]
                    for k, v in ref["per_slack_clean_games"].items()
                },
            }
    return report


def _runs_sections(
    stage_dir: pathlib.Path,
    manifest: Dict,
    results: List[Dict],
    games: List[Dict],
) -> Dict:
    """
    Return the natural-runs sections: failures, stage 3.3's selection, and
    the second pilot's rates for reference.

    :param stage_dir: stage folder
    :param manifest: stage manifest
    :param results: `results_live.json`
    :param games: per-game rows of the report
    :return: report keys
    """
    order = [j["job_id"] for j in manifest["jobs"]]
    truncated = {g["job_id"]: g["truncated_replies"] for g in games}
    rows = {r["job_id"]: r for r in sokbls.game_rows(results, truncated)}
    failures = [
        {
            "job_id": g["job_id"],
            "ending": g["ending"],
            "pivot_command": g["pivot_command"],
            "winnable_decisions": sokbls.winnable_decisions(rows[g["job_id"]]),
            "truncated_replies": g["truncated_replies"],
            "eligible_for_3_3": sokbls.skip_reason(rows[g["job_id"]]) is None,
        }
        for g in games
        if g["status"] == "completed" and not g["solved"]
    ]
    done = [g for g in games if g["status"] == "completed"]
    truncated_games = [g for g in done if g["truncated_replies"]]
    # Every completed game, a truncated one counted as a failure.
    failed = sum(not g["solved"] or g["truncated_replies"] > 0 for g in done)
    low, high = wilson(failed, len(done))
    out: Dict[str, Any] = {
        "failures": failures,
        "blame_selection_3_3": sokbls.select(list(rows.values()), order),
        "truncated_games": {
            "games": len(truncated_games),
            "failed": sum(not g["solved"] for g in truncated_games),
        },
        "failure_rate_truncated_as_failed": {
            "games": len(done),
            "failed": failed,
            "failure_rate": round(failed / len(done), 3) if done else None,
            "wilson_95": [round(low, 3), round(high, 3)],
        },
    }
    ref_path = stage_dir.parent / PILOT2 / "report.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        out["pilot2_reference"] = {
            "cost_per_game_usd_mean": ref["cost_per_game_usd"]["mean"],
            "clean": {
                k: {
                    "failure_rate": v["failure_rate"],
                    "wilson_95": v["wilson_95"],
                }
                for k, v in ref["per_slack_clean_games"].items()
            },
        }
    return out


def _runs_lines(report: Dict) -> List[str]:
    """
    Return the natural-runs markdown: failures and stage 3.3's selection.

    :param report: output of `build_report()`
    :return: markdown lines
    """
    sel = report["blame_selection_3_3"]
    lines = [
        "",
        "# Failures",
        "",
        "| Job | Ending | Pivot | Winnable decisions | Truncated | Eligible "
        "for 3.3 |",
        "| :-- | :----- | ----: | -----------------: | --------: | :------- |",
    ]
    for f in report["failures"]:
        lines.append(
            f"| `{f['job_id']}` | {f['ending']} | {_fmt(f['pivot_command'])} | "
            f"{f['winnable_decisions']} | {f['truncated_replies']} | "
            f"{'yes' if f['eligible_for_3_3'] else 'no'} |"
        )
    lines += [
        "",
        "# Stage 3.3 Selection (Rule Frozen in This Manifest)",
        "",
        f"- Eligible failed games: {sel['eligible_games']}; selected: "
        f"{len(sel['selected'])}; decisions: {sel['decisions']}; "
        f"continuations: {sel['continuations']} (10 per arm)",
        f"- Stage 3.3 may run (at least {sokbls.MIN_GAMES} eligible games): "
        f"{'yes' if sel['runs'] else 'no'}",
        "",
        "| Game | Pivot | Winnable decisions | Profiled decisions |",
        "| :--- | ----: | -----------------: | :----------------- |",
    ]
    for g in sel["selected"]:
        lines.append(
            f"| `{g['job_id']}` | {g['pivot_command']} | "
            f"{g['winnable_decisions']} | {g['decisions']} |"
        )
    skipped = [s for s in sel["skipped"] if s["reason"] != "solved"]
    if skipped:
        lines += ["", "Not eligible:"]
        lines += [f"- `{s['job_id']}`: {s['reason']}" for s in skipped]
    return lines


# #############################################################################
# Markdown
# #############################################################################


def _fmt(x: Any) -> str:
    return "-" if x is None else str(x)


def _usd(x: Optional[float]) -> str:
    return "-" if x is None else f"${x:.4f}"


def _estimate_lines(report: Dict) -> List[str]:
    """
    Return the move-cap and slack estimate sections (a stage with no cap).

    :param report: output of `build_report()`
    :return: markdown lines
    """
    chd = report["chess_comparison"]["decisions"]
    cap_est = report["move_cap_estimate"]
    sl_est = report["slack_estimate"]
    lines = [
        "",
        "# Decisions per Game under a Move Cap (Estimate)",
        "",
        f"- {cap_est['assumption']}",
        f"- Each added call: {cap_est['later_reply_median_tokens']:,.0f} "
        "output tokens (median of later untruncated pilot replies) and "
        f"{cap_est['prompt_growth_per_call_tokens']:,.0f} new prompt tokens; "
        f"{cap_est['games']} games with commands ("
        f"{len(cap_est['excluded'])} excluded: no command sent)",
        f"- Chess: M1 games made {chd['m1_calls_per_game']['mean']} calls "
        f"on average (max {chd['m1_calls_per_game']['max']}); the 7 M2 failed "
        f"runs had {chd['m2_decisions_per_failed_run']} decisions, of which "
        f"{chd['m2_winnable_decisions_per_failed_run']} were taken while the "
        "tablebase still found a win (chess plays on after the pivot until "
        "the fifty-move rule)",
        "- Winnable decisions of a failed game: move commands up to and "
        "including the pivot, split by the cap (an upper bound: the chunks of "
        "the pivot command after the losing push are counted)",
        "",
        "| Steps per command | Calls per game (mean, median, max) | "
        "Calls per failed game (mean) | Winnable decisions per failed game | "
        "Cost per game (mean, max) |",
        "| :---------------- | :--------------------------------- | "
        "---------------------------: | :--------------------------------- | "
        ":------------------------ |",
    ]
    for cap, v in cap_est["per_cap"].items():
        c, f, k = (
            v["calls_per_game"],
            v["calls_per_failed_game"],
            v["cost_per_game_usd"],
        )
        lines.append(
            f"| {'no cap (pilot)' if cap == 'none' else 'at most ' + cap} | "
            f"{c['mean']:.1f}, {c['median']:g}, {c['max']} | "
            f"{f['mean']:.1f} | {v['winnable_decisions_per_failed_game']} | "
            f"{_usd(k['mean'])}, {_usd(k['max'])} |"
        )
    lines += [
        "",
        "# Failure Rate at Smaller Slacks (Estimate)",
        "",
        f"- {sl_est['assumption']}; clean games only",
        f"- Excess moves over optimal, solved clean games: "
        f"{sl_est['excess_moves_of_solved_clean_games']}",
        "",
        "| Slack | Games | Failed | Failure rate |",
        "| ----: | ----: | -----: | -----------: |",
    ]
    for s, v in sl_est["per_slack"].items():
        lines.append(
            f"| +{s} | {v['games']} | {v['failed']} | "
            f"{_fmt(v['failure_rate'])} |"
        )
    return lines


def _capped_lines(report: Dict) -> List[str]:
    """
    Return the measured-decisions section (a stage with a cap per command).

    :param report: output of `build_report()`
    :return: markdown lines
    """
    cd = report["capped_decisions"]
    solved, failed = cd["calls_per_solved_game"], cd["calls_per_failed_game"]
    lines = [
        "",
        f"# Decisions per Game (at most {report['max_steps_per_command']} "
        "steps per command)",
        "",
        f"- Calls per solved game: mean {_fmt(solved['mean'])}, median "
        f"{_fmt(solved['median'])}, max {_fmt(solved['max'])}; per failed "
        f"game: mean {_fmt(failed['mean'])}, max {_fmt(failed['max'])}",
        f"- Replies above 16,000 output tokens (cut at pilot 1's and chess's "
        f"limit): {cd['replies_above_16000_tokens']}",
        f"- Over-long commands refused by the cap: {cd['refused_commands']} in "
        f"{cd['games_with_refusals']} games; `play show` commands: "
        f"{cd['show_commands']}",
        "- Winnable decisions per failed game (move commands up to and "
        f"including the pivot): {cd['winnable_decisions_per_failed_game']}; "
        "M2 chess failed runs: "
        f"{cd['chess_m2_winnable_decisions_per_failed_run']}",
    ]
    ref2 = report.get("pilot2_reference")
    if ref2:
        rates = "; ".join(
            f"+{k} {_fmt(v['failure_rate'])} [{v['wilson_95'][0]:.2f}, "
            f"{v['wilson_95'][1]:.2f}]"
            for k, v in ref2["clean"].items()
        )
        lines.append(
            "- Second pilot (same policy and cap): mean "
            f"{_usd(ref2['cost_per_game_usd_mean'])} per game; clean failure "
            f"rates with Wilson 95%: {rates}"
        )
        lines.append(
            "- Caveat: in the second pilot +4 and +6 were both in the band and "
            "their intervals overlap widely; +6 is an operating point, not a "
            "measured difficulty step"
        )
    ref = report.get("pilot1_reference")
    if ref:
        lines.append(
            f"- Pilot 1 (no cap, max_tokens 16,000): mean "
            f"{_usd(ref['cost_per_game_usd_mean'])} per game; estimated "
            f"{_usd(ref['cap_estimate_cost_per_game_usd_mean'])} under this "
            "cap; clean failure rates "
            + ", ".join(
                f"+{k} {_fmt(v)}" for k, v in ref["clean_failure_rates"].items()
            )
        )
    return lines


def write_markdown(report: Dict, path: pathlib.Path) -> None:
    """
    Write `REPORT.md`, with the hand-written `fix_proposal.md` beside it.

    :param report: output of `build_report()`
    :param path: destination
    """
    led = report["ledger"]
    rule = report["slack_rule"]
    m1 = report["chess_comparison"]["m1_default_effort"]
    lines = [
        TITLES.get(report["stage"], f"# M4 {report['stage']}"),
        "",
        f"- Design sha256 `{report['design_sha256'][:16]}...`, frozen before "
        f"any outcome; cap ${report['cap_usd']:.2f}; Haiku 5.5, default "
        f"effort, max_tokens {led['max_output_tokens']:,}",
        f"- Games: {report['games_completed']} completed of "
        f"{report['games_in_manifest']}; {report['games_clean']} with no "
        "truncated reply",
        f"- Ledger: ${led['total_usd']:.4f} for {led['requests']} requests; "
        f"within the cap: {led['within_cap']}",
        "",
        "# Endings",
        "",
        "- Truncated reply: the reply reached the output-token limit with no "
        "command (the thinking used the whole budget). This is a harness "
        "limit, not an agent decision",
        "- Truncated game: ended by 3 format errors in a row, at least one of "
        "them a truncated reply",
        "",
        "| Ending | Games |",
        "| :----- | ----: |",
    ]
    for ending, n in report["endings"].items():
        if n:
            lines.append(f"| {ending} | {n} |")
    lines += [
        "",
        f"- Truncated replies: {report['truncated_replies']} in "
        f"{report['games_with_truncation']} games; replies at the "
        f"{led['max_output_tokens']:,}-token limit: {led['replies_at_limit']} "
        f"of {led['requests']}",
        f"- Output tokens per reply: median "
        f"{_fmt(led['output_tokens']['median'])}; below the limit, median "
        f"{_fmt(led['output_tokens_below_limit']['median'])} and max "
        f"{_fmt(led['output_tokens_below_limit']['max'])}",
        f"- Seconds per call (mean over games): "
        f"{_fmt(report['seconds_per_call']['mean'])}",
        "",
        "# Failures per Slack",
        "",
        "The frozen rule is applied only to games with no truncated reply."
        if rule is not None
        else "Clean games: games with no truncated reply.",
        "",
        "| Slack | Games | Clean games | Clean solved | Clean failed | "
        "Clean failure rate | Wilson 95% |",
        "| ----: | ----: | ----------: | -----------: | -----------: | "
        "-----------------: | :--------- |",
    ]
    for slack, c in report["per_slack_clean_games"].items():
        a = report["per_slack_all_games"][slack]
        lines.append(
            f"| +{slack} | {a['games']} | {c['games']} | {c['solved']} | "
            f"{c['failed']} | {_fmt(c['failure_rate'])} | "
            f"[{c['wilson_95'][0]:.2f}, {c['wilson_95'][1]:.2f}] |"
        )
    if rule is not None:
        lines += [
            "",
            f"- **Frozen slack rule: {rule['reason']}**",
        ]
    else:
        lines += [
            "",
            "- The slack is fixed (no slack rule in this stage): +6, chosen by "
            "the second pilot's frozen rule",
        ]
    if rule is not None and rule["chosen_slack"] is not None:
        lines.append(f"- **Chosen slack: +{rule['chosen_slack']}**")
    if rule is not None and "sides" in rule:
        lines.append(
            "- Side of the band [1/3, 2/3], clean games: "
            + "; ".join(f"+{s} {side}" for s, side in rule["sides"].items())
        )
    trunc = report.get("truncated_games")
    if trunc and trunc["games"] and trunc["failed"] == trunc["games"]:
        every = report["failure_rate_truncated_as_failed"]
        lines += [
            f"- All {trunc['games']} truncated games failed: excluding them "
            "removes only failures, so the clean failure rate is biased low "
            "(certainly, not possibly)",
            f"- **Failure rate with truncated games counted as failures: "
            f"{every['failed']} of {every['games']} = "
            f"{_fmt(every['failure_rate'])}, Wilson 95% "
            f"[{every['wilson_95'][0]:.2f}, {every['wilson_95'][1]:.2f}]**",
        ]
    else:
        lines.append(
            "- Excluding truncated games is not neutral: if harder levels make "
            "the model think longer, the clean games lean toward the easier "
            "ones"
        )
    lines += [
        "",
        "# Cost",
        "",
        f"- Per game: mean {_usd(report['cost_per_game_usd']['mean'])}, max "
        f"{_usd(report['cost_per_game_usd']['max'])}; clean games: mean "
        f"{_usd(report['cost_per_clean_game_usd']['mean'])}",
        f"- Calls per game: mean {_fmt(report['calls_per_game']['mean'])}; "
        f"clean games: mean {_fmt(report['calls_per_clean_game']['mean'])}, "
        f"max {_fmt(report['calls_per_clean_game']['max'])}",
        f"- Per request: ${led['usd_per_request']}",
        "",
        "# Chess Comparison",
        "",
        "| Run | Effort | max_tokens | Replies at the limit |",
        "| :-- | :----- | ---------: | -------------------: |",
        f"| M1 chess (Haiku 5.5) | default | "
        f"{', '.join(f'{m:,}' for m in m1['max_tokens'])} | "
        f"{m1['at_limit']} of {m1['replies']:,} |",
    ]
    for row in report["chess_comparison"]["m3_high_effort"]:
        lines.append(
            f"| {row['run']} | high | {row['max_tokens']:,} | "
            f"{row['at_limit']} of {row['replies']:,} |"
        )
    this_run = (
        "3.2 natural runs"
        if "blame_selection_3_3" in report
        else "This pilot (Sokoban)"
    )
    lines += [
        f"| {this_run} | default | {led['max_output_tokens']:,} | "
        f"{led['replies_at_limit']} of {led['requests']} |",
        "",
        f"- M1 chess replies: median {m1['median']:,} output tokens, 99th "
        f"percentile {m1['p99']:,}",
    ]
    lines += (
        _estimate_lines(report)
        if report["move_cap_estimate"] is not None
        else _capped_lines(report)
    )
    if "blame_selection_3_3" in report:
        lines += _runs_lines(report)
    lines += [
        "",
        "# Games",
        "",
        "| Job | Optimal | Budget | Ending | Truncated | Calls | Commands | "
        "Moves | Cost |",
        "| :-- | ------: | -----: | :----- | --------: | ----: | -------: | "
        "----: | ---: |",
    ]
    for g in report["games"]:
        lines.append(
            f"| `{g['job_id']}` | {g['optimal']} | {g['move_limit']} | "
            f"{g['ending']} | {g['truncated_replies']} | {g['model_calls']} | "
            f"{g['commands']} | {_fmt(g['moves_used'])} | "
            f"{_usd(g['cost_usd'])} |"
        )
    proposal = path.parent / "fix_proposal.md"
    if proposal.exists():
        lines += ["", proposal.read_text().strip()]
    lines += [
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_sokoban_pilot.py"
        + ("" if report["stage"] == STAGE else f" --stage {report['stage']}"),
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    """
    Build and write the report; print the headline.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", default=STAGE, help="experiments/<stage>")
    args = ap.parse_args()
    stage_dir = m4offl.EXPERIMENTS / args.stage
    report = build_report(stage_dir)
    m4stag.save_json(stage_dir / "report.json", report)
    write_markdown(report, stage_dir / "REPORT.md")
    keys = (
        "games_completed",
        "games_clean",
        "endings",
        "truncated_replies",
        "games_with_truncation",
        "ledger",
        "cost_per_game_usd",
        "cost_per_clean_game_usd",
        "calls_per_clean_game",
        "seconds_per_call",
        "per_slack_clean_games",
        "slack_rule",
        "move_cap_estimate",
        "slack_estimate",
        "capped_decisions",
    )
    print(json.dumps({k: report.get(k) for k in keys}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
