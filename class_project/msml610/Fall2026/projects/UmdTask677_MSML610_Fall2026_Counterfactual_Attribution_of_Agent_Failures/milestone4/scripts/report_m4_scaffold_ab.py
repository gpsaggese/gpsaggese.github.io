#!/usr/bin/env python3
"""
Report the Phase 4b chess scaffold A/B test: the win rate per arm, their
difference with a Newcombe 95% interval and a Fisher exact p, the paired sign
test over positions, `play replies` (F1) use and the secondary measures.

The changed arm is reported as what it tested: the clock line plus an offered
`play replies` tool the agent did not use in the 4a pilots, so a difference is
not attributed to F1 (the approver's reporting note in the manifest's
`mid_run_amendments`).

Reads  : `experiments/m4_scaffold_ab_v1/`: the manifest, `results_live.json`,
         `ledger.sqlite` (read-only), the tapes and the first context of each
         game in `store/` (read-only), via the 4a report's per-game rows
Writes : `experiments/m4_scaffold_ab_v1/report.json` and `REPORT.md`

The rate-limit headers (`ratelimit_headers.jsonl`) are account information:
the report gives only whether any request was refused for the rate limit.

Usage:
> .venv/bin/python scripts/report_m4_scaffold_ab.py

No model calls, no network.
"""

import argparse
import importlib.util
import gzip
import json
import logging
import math
import pathlib
import sys
from typing import Any, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_scaffold_ab_v1"
ARMS = ("baseline", "scaffold")
Z95 = 1.959964
# Both arms at or below this win rate (or at or above 1 minus it): a floor or
# ceiling result, reported as uninformative rather than as no effect.
FLOOR = 0.05


def _pilot_report() -> Any:
    path = ROOT / "scripts" / "report_m4_scaffold_pilot.py"
    spec = importlib.util.spec_from_file_location("scaffold_pilot_report", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# #############################################################################
# Statistics
# #############################################################################


def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float]:
    """
    Return the Wilson score interval of a proportion.

    :param k: successes
    :param n: trials
    :param z: normal quantile
    :return: (low, high)
    """
    out = (0.0, 1.0)
    if n > 0:
        p = k / n
        den = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / den
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        out = (max(0.0, mid - half), min(1.0, mid + half))
    return out


def newcombe(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float]:
    """
    Return Newcombe's hybrid score interval (method 10) for p1 - p2.

    :param k1: successes in group 1
    :param n1: trials in group 1
    :param k2: successes in group 2
    :param n2: trials in group 2
    :return: (low, high) of the difference
    """
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    out = (
        d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
        d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2),
    )
    return out


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """
    Return the two-sided Fisher exact p of the table [[a, b], [c, d]].

    Sums the hypergeometric probabilities of all tables with the same margins
    that are no more likely than the observed one.

    :return: p-value
    """
    row1, col1, n = a + b, a + c, a + b + c + d
    total = math.comb(n, col1)

    lo, hi = max(0, col1 - (n - row1)), min(row1, col1)
    probs = {
        x: math.comb(row1, x) * math.comb(n - row1, col1 - x) / total
        for x in range(lo, hi + 1)
    }
    # Tables no more likely than the observed one (with a float tolerance).
    p = sum(q for q in probs.values() if q <= probs[a] * (1 + 1e-7))
    out = min(1.0, p)
    return out


def sign_test(k: int, n: int) -> float:
    """
    Return the two-sided exact sign test p for k of n in one direction.

    :param k: positions where the changed arm did better
    :param n: positions where the arms differ
    :return: p-value
    """
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    out = min(1.0, 2 * tail)
    return out


# #############################################################################
# Report
# #############################################################################


def _rate(k: int, n: int) -> Dict[str, Any]:
    low, high = wilson(k, n)
    return {
        "wins": k,
        "games": n,
        "win_rate": round(k / n, 4) if n else None,
        "wilson_95": [round(low, 4), round(high, 4)],
    }


def _uses(stage_dir: pathlib.Path, games: List[Dict]) -> List[Dict]:
    """
    Return each `play replies` command of the given games, with its game's end.

    :param stage_dir: stage folder
    :param games: per-game rows of games that used `play replies`
    :return: one row per command
    """
    # Large stages ship their results gzipped, so read either form.
    _rp = stage_dir / "results_live.json"
    _gz = _rp.with_name(_rp.name + ".gz")
    results = json.loads(
        _rp.read_text() if _rp.exists() else gzip.open(_gz, "rt").read()
    )
    branch = {r["job_id"]: r["branch_id"] for r in results}
    commands = _pilot_report()._commands
    out = [
        {
            "job_id": g["job_id"],
            "command": c["command"],
            "returncode": c["returncode"],
            "end": g["end"],
            "won": g["won"],
        }
        for g in games
        for c in commands(stage_dir / "store", branch[g["job_id"]])
        if c["command"].startswith("play replies")
    ]
    return out


def build_report(stage_dir: pathlib.Path) -> Dict[str, Any]:
    """
    Build the A/B report from the stage's records.

    :param stage_dir: stage folder
    :return: report
    """
    manifest = json.loads((stage_dir / "experiment_manifest.json").read_text())
    base = _pilot_report().build_report(stage_dir)
    labels = {j["job_id"]: j["labels"] for j in manifest["jobs"]}
    games = [g for g in base["games"] if g["status"] == "completed"]
    for g in games:
        g["bin"] = g["position"].split("-")[1]
        g["dtz"] = labels[g["job_id"]]["dtz"]
    arm = {a: [g for g in games if g["arm"] == a] for a in ARMS}
    wins = {a: sum(g["won"] for g in arm[a]) for a in ARMS}
    n = {a: len(arm[a]) for a in ARMS}
    primary: Dict[str, Any] = {a: _rate(wins[a], n[a]) for a in ARMS}
    if all(n.values()):
        low, high = newcombe(
            wins["scaffold"], n["scaffold"], wins["baseline"], n["baseline"]
        )
        rates = [wins[a] / n[a] for a in ARMS]
        primary["difference"] = {
            "scaffold_minus_baseline": round(rates[1] - rates[0], 4),
            "newcombe_95": [round(low, 4), round(high, 4)],
            "fisher_two_sided_p": round(
                fisher_two_sided(
                    wins["scaffold"],
                    n["scaffold"] - wins["scaffold"],
                    wins["baseline"],
                    n["baseline"] - wins["baseline"],
                ),
                4,
            ),
            "floor_or_ceiling": all(r <= FLOOR for r in rates)
            or all(r >= 1 - FLOOR for r in rates),
        }
    # Paired check: per position, wins in each arm over its replicates.
    per_pos: Dict[str, Dict[str, int]] = {}
    for g in games:
        per_pos.setdefault(g["position"], {a: 0 for a in ARMS})
        per_pos[g["position"]][g["arm"]] += int(g["won"])
    better = sum(v["scaffold"] > v["baseline"] for v in per_pos.values())
    worse = sum(v["scaffold"] < v["baseline"] for v in per_pos.values())
    paired = {
        "positions": len(per_pos),
        "scaffold_better": better,
        "baseline_better": worse,
        "tied": len(per_pos) - better - worse,
        "sign_test_two_sided_p": round(sign_test(better, better + worse), 4),
    }
    bins = sorted({g["bin"] for g in games}, key=lambda b: int(b[1:]))
    per_bin = {
        b: {
            "dtz": sorted({g["dtz"] for g in games if g["bin"] == b}),
            **{
                a: _rate(
                    sum(g["won"] for g in arm[a] if g["bin"] == b),
                    sum(g["bin"] == b for g in arm[a]),
                )
                for a in ARMS
            },
        }
        for b in bins
    }
    scaf = arm["scaffold"]
    f1 = {
        "play_replies_commands": sum(g["play_replies"] for g in scaf),
        "scaffold_arm_commands": sum(g["commands"] for g in scaf),
        "games_using_play_replies": sum(g["play_replies"] > 0 for g in scaf),
        "games": len(scaf),
        "per_game_mean": round(
            sum(g["play_replies"] for g in scaf) / len(scaf), 4
        )
        if scaf
        else None,
        "exit_codes": sorted(
            {c for g in scaf for c in g["play_replies_exit_codes"]}
        ),
        "uses": _uses(stage_dir, [g for g in scaf if g["play_replies"]]),
    }
    report = {
        "schema": "caaf.m4.scaffold_ab_report/1",
        "stage": manifest["stage"],
        "design_sha256": base["design_sha256"],
        "cap_usd": base["cap_usd"],
        "workers": manifest["design"]["workers"],
        "games_in_manifest": base["games_in_manifest"],
        "games_completed": len(games),
        "games_not_completed": [
            g["job_id"] for g in base["games"] if g["status"] != "completed"
        ],
        "ledger": base["ledger"],
        "reporting_note": [
            a["change"] for a in manifest.get("mid_run_amendments", [])
        ],
        "primary": primary,
        "paired_check": paired,
        "f1_use": f1,
        "scaffold_works_live": {
            k: base["works_live"][k]
            for k in (
                "help_line_in_every_scaffold_prompt",
                "clock_line_in_every_scaffold_prompt",
                "scaffold_boards_with_clock_line",
                "baseline_free_of_scaffold",
            )
        },
        "per_arm": base["per_arm"],
        "per_bin": per_bin,
        "games": games,
    }
    return report


# #############################################################################
# Markdown
# #############################################################################


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _times(k: int) -> str:
    out = {0: "0 times", 1: "once"}.get(k, f"{k} times")
    return out


def write_markdown(report: Dict, path: pathlib.Path) -> None:
    """
    Write the human-readable report.

    :param report: output of `build_report()`
    :param path: markdown file to write
    """
    led = report["ledger"]
    prim = report["primary"]
    f1 = report["f1_use"]
    live = report["scaffold_works_live"]
    lines = [
        "# M4 Phase 4b: Chess Scaffold A/B Test",
        "",
        f"- Design sha256 `{report['design_sha256'][:16]}...`, frozen before "
        f"any outcome; cap ${report['cap_usd']:.2f}; {report['workers']} "
        "workers; Haiku 5.5, default effort, max_tokens 16,000 in both arms",
        f"- Games: {report['games_completed']} completed of "
        f"{report['games_in_manifest']} (120 unseen positions x 2 arms x 2)",
        f"- Ledger: ${led['total_usd']:.4f} for {led['requests']} requests "
        f"({led['by_status']}); within the cap: "
        f"{led['total_usd'] <= report['cap_usd']}",
    ]
    if report["games_not_completed"]:
        lines.append(f"- Not completed: {report['games_not_completed']}")
    lines += [
        "",
        "# What the Arms Test",
        "",
        "- Baseline: the unchanged chess environment and agent config",
        "- Changed arm: a clock line under every board (White's moves left "
        "before the fifty-move rule), the help text for `play replies "
        "<move>`, and one task line suggesting it before critical moves",
        f"- The agent ran `play replies` {_times(f1['play_replies_commands'])} "
        f"in {f1['scaffold_arm_commands']:,} changed-arm commands "
        f"({f1['games_using_play_replies']} of {f1['games']} games). The "
        "changed arm therefore tests the clock line plus an offered but "
        + ("unused" if f1["play_replies_commands"] == 0 else "rarely used")
        + " verification tool: a difference cannot be attributed to F1",
        "",
        "# Primary Result: Win Rate per Arm",
        "",
        "| Arm | Games | Wins | Win rate | Wilson 95% |",
        "| :-- | ----: | ---: | -------: | :--------- |",
    ]
    for a in ARMS:
        r = prim[a]
        lines.append(
            f"| {a} | {r['games']} | {r['wins']} | {_pct(r['win_rate'])} | "
            f"[{_pct(r['wilson_95'][0])}, {_pct(r['wilson_95'][1])}] |"
        )
    d = prim.get("difference")
    if d:
        lines += [
            "",
            f"- **Difference (changed arm - baseline): "
            f"{100 * d['scaffold_minus_baseline']:+.1f} pp, Newcombe 95% "
            f"[{100 * d['newcombe_95'][0]:+.1f}, "
            f"{100 * d['newcombe_95'][1]:+.1f}] pp; Fisher exact two-sided "
            f"p = {d['fisher_two_sided_p']:.4f}**",
            "- The test treats the two games on each position as independent; "
            "the paired check below does not",
        ]
        # State the reading in words, so the point estimate is never read as
        # a measured improvement.
        low, high = d["newcombe_95"]
        if low <= 0 <= high:
            lines.append(
                "- **The interval includes 0: no win-rate improvement is "
                "shown.** Effects up to the interval's upper end "
                f"({100 * high:+.1f} pp) are not ruled out"
            )
        if d["floor_or_ceiling"]:
            lines.append(
                "- Both arms are at the floor or the ceiling: the result is "
                "uninformative, not evidence of no effect"
            )
    p = report["paired_check"]
    lines += [
        "",
        "# Paired Check over Positions",
        "",
        f"- {p['positions']} positions: changed arm better on "
        f"{p['scaffold_better']}, baseline better on {p['baseline_better']}, "
        f"tied on {p['tied']} (wins out of 2 per arm)",
        f"- Exact sign test over the {p['scaffold_better'] + p['baseline_better']}"
        f" positions that differ: two-sided p = "
        f"{p['sign_test_two_sided_p']:.4f}",
        "",
        "# Finding: the Agent Did Not Use the Verification Tool",
        "",
        f"- `play replies` in the changed arm: {f1['play_replies_commands']} "
        f"of {f1['scaffold_arm_commands']:,} commands, in "
        f"{f1['games_using_play_replies']} of {f1['games']} games (mean "
        f"{f1['per_game_mean']} per game)",
    ]
    for u in f1["uses"]:
        lines.append(
            f"- `{u['job_id']}`: `{u['command']}` (exit code "
            f"{u['returncode']}); the game ended by {u['end']}, "
            f"{'won' if u['won'] else 'not won'}"
        )
    lines += [
        "- The agent did not use the verification tool when offered, even "
        "with a hint: 0 of 36 commands in the 4a pilot, 0 of 34 in the "
        "re-pilot that added the task line, and "
        f"{f1['play_replies_commands']} of {f1['scaffold_arm_commands']:,} "
        "here",
        f"- The scaffold reached the agent: help line in every changed-arm "
        f"prompt: {live['help_line_in_every_scaffold_prompt']}; clock line "
        f"under {live['scaffold_boards_with_clock_line'][0]} of "
        f"{live['scaffold_boards_with_clock_line'][1]} boards shown during "
        f"play; baseline free of the scaffold: "
        f"{live['baseline_free_of_scaffold']}",
        "",
        "# Secondary Measures (Descriptive and Exploratory)",
        "",
        "None of these was a frozen test: no p-values, and no claim rests on "
        "them.",
        "",
        "| Arm | Endings | Calls per game | Cost per game | Step-limit hits | "
        "Replies at 16,000 | Format errors |",
        "| :-- | :------ | -------------: | ------------: | --------------: | "
        "----------------: | ------------: |",
    ]
    for a in ARMS:
        v = report["per_arm"][a]
        ends = ", ".join(f"{k} {c}" for k, c in sorted(v["endings"].items()))
        lines.append(
            f"| {a} | {ends} | {v['calls_per_game']} | "
            f"${v['cost_per_game_usd']:.4f} | {v['step_limit_hits']} | "
            f"{v['replies_at_limit']} | {v['format_errors']} |"
        )
    lines += [
        "",
        "- Endings: `insufficient_material` means White lost the rook. The "
        "difference in lost rooks between the arms is descriptive and "
        "exploratory, not a tested result",
        "",
        "Win rate per difficulty bin (descriptive and exploratory: 24 "
        "positions x 2 games per arm, not powered for per-bin claims; no "
        "test):",
        "",
        "| Bin | DTZ | Baseline | Changed arm |",
        "| :-- | --: | -------: | ----------: |",
    ]
    for b, v in report["per_bin"].items():
        lines.append(
            f"| {b} | {', '.join(map(str, v['dtz']))} | "
            f"{v['baseline']['wins']}/{v['baseline']['games']} | "
            f"{v['scaffold']['wins']}/{v['scaffold']['games']} |"
        )
    lines += [
        "",
        "# Future Work",
        "",
        "- Stronger forms of F1 that do not rely on the agent choosing the "
        "tool: show Black's replies to the candidate move automatically, or "
        "make one check a required step before each move",
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_scaffold_ab.py",
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    """
    Build and write the report.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", default=STAGE, help="experiments/<stage>")
    args = ap.parse_args()
    stage_dir = m4offl.EXPERIMENTS / args.stage
    report = build_report(stage_dir)
    m4stag.save_json(stage_dir / "report.json", report)
    write_markdown(report, stage_dir / "REPORT.md")
    keys = ("primary", "paired_check", "f1_use", "ledger")
    print(json.dumps({k: report[k] for k in keys}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
