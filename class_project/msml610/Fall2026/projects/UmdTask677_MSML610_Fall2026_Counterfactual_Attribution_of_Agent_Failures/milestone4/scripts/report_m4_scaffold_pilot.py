#!/usr/bin/env python3
"""
Report the Phase 4a chess scaffold pilot: whether the scaffold works live, the
arms side by side (descriptive only) and the input to 4b's size rule.

Reads  : `experiments/m4_scaffold_pilot_v1/`: the manifest, `results_live.json`,
         `ledger.sqlite` (read-only), the tapes and the first context of each
         game in `store/` (read-only)
Writes : `experiments/m4_scaffold_pilot_v1/report.json` and `REPORT.md`

Usage:
> .venv/bin/python scripts/report_m4_scaffold_pilot.py
> .venv/bin/python scripts/report_m4_scaffold_pilot.py --stage m4_scaffold_pilot_v2

No model calls, no network.
"""

import argparse
import gzip
import json
import logging
import pathlib
import sqlite3
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import caaf_chess as cchess  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_scaffold_pilot_v1"
TITLES = {
    "m4_scaffold_pilot_v1": "# M4 Phase 4a: Chess Scaffold Pilot",
    "m4_scaffold_pilot_v2": "# M4 Phase 4a v2: Chess Scaffold Re-Pilot",
}
NANO = 1_000_000_000
HELP_LINE = "play replies <move>"
CLOCK = "Clock:"
# Frozen in the manifest: 4b's size, from the mean cost per game.
SIZE_RULE_USD = 0.015
MAX_OUTPUT = 16_000


def _mean(values: List[float]) -> Any:
    out = round(sum(values) / len(values), 4) if values else None
    return out


def _ledger(path: pathlib.Path) -> List[Dict]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = [
            {
                "job_id": r[0],
                "status": r[1],
                "usd": r[2] / NANO,
                "output_tokens": json.loads(r[3])["completion_tokens"]
                if r[3]
                else None,
            }
            for r in db.execute(
                "select job_id, status, liability, usage_json from requests"
            )
        ]
    finally:
        db.close()
    return rows


def _first_prompt(store: pathlib.Path, branch_id: str) -> str:
    db = sqlite3.connect(f"file:{store / 'manifest.sqlite'}?mode=ro", uri=True)
    try:
        (ctx,) = db.execute(
            "select context_hash from snapshots where branch_id=? order by seq "
            "limit 1",
            (branch_id,),
        ).fetchone()
    finally:
        db.close()
    path = store / "blobs" / "context" / f"{ctx}.json.gz"
    doc = json.loads(gzip.decompress(path.read_bytes()))
    content = next(m for m in doc["messages"] if m.get("role") == "user")[
        "content"
    ]
    text = content if isinstance(content, str) else json.dumps(content)
    return text


def _commands(store: pathlib.Path, branch_id: str) -> List[Dict]:
    path = store / "tapes" / f"{branch_id}.jsonl"
    out = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["kind"] == "command":
            out.append(
                {
                    "command": (e["request"] or {}).get("command", "").strip(),
                    "output": (e["response"] or {}).get("output", ""),
                    "returncode": (e["response"] or {}).get("returncode"),
                }
            )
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
    store = stage_dir / "store"
    order = [j["job_id"] for j in manifest["jobs"]]
    labels = {j["job_id"]: j["labels"] for j in manifest["jobs"]}
    games = []
    for r in sorted(results, key=lambda r: order.index(r["job_id"])):
        out = r.get("outcome") or {}
        cmds = _commands(store, r["branch_id"])
        prompt = _first_prompt(store, r["branch_id"])
        rows = [x for x in ledger if x["job_id"] == r["job_id"]]
        replies = [c for c in cmds if c["command"].startswith("play replies")]
        # `play replies` lists Black's replies and shows no board.
        boards = [
            c
            for c in cmds
            if cchess.GAME_OVER not in c["output"] and c not in replies
        ]
        games.append(
            {
                "job_id": r["job_id"],
                "position": r["job_id"].split(":")[0],
                "arm": r["job_id"].split(":")[1],
                "status": r["status"],
                "won": bool(out.get("won")),
                "end": out.get("end"),
                "model_calls": r.get("model_calls", 0),
                "step_limit": labels[r["job_id"]]["step_limit"],
                "hit_step_limit": r.get("model_calls", 0)
                >= labels[r["job_id"]]["step_limit"],
                "format_errors": r.get("format_errors", 0),
                "replies_at_limit": sum(
                    (x["output_tokens"] or 0) >= MAX_OUTPUT for x in rows
                ),
                "cost_usd": round(sum(x["usd"] for x in rows), 4),
                "commands": len(cmds),
                "play_replies": len(replies),
                "play_replies_exit_codes": sorted(
                    {c["returncode"] for c in replies}
                ),
                "help_line_in_prompt": HELP_LINE in prompt,
                "clock_line_in_prompt": CLOCK in prompt,
                "boards_during_play": len(boards),
                "boards_with_clock_line": sum(
                    CLOCK in c["output"] for c in boards
                ),
            }
        )
    per_arm = {}
    for arm in ("baseline", "scaffold"):
        gs = [g for g in games if g["arm"] == arm]
        ends: Dict[str, int] = {}
        for g in gs:
            ends[g["end"]] = ends.get(g["end"], 0) + 1
        per_arm[arm] = {
            "games": len(gs),
            "wins": sum(g["won"] for g in gs),
            "endings": ends,
            "calls_per_game": _mean([g["model_calls"] for g in gs]),
            "cost_per_game_usd": _mean([g["cost_usd"] for g in gs]),
            "replies_at_limit": sum(g["replies_at_limit"] for g in gs),
            "step_limit_hits": sum(g["hit_step_limit"] for g in gs),
            "format_errors": sum(g["format_errors"] for g in gs),
        }
    scaf = [g for g in games if g["arm"] == "scaffold"]
    base = [g for g in games if g["arm"] == "baseline"]
    works = {
        "play_replies_commands": sum(g["play_replies"] for g in scaf),
        "scaffold_games_using_play_replies": [
            sum(g["play_replies"] > 0 for g in scaf),
            len(scaf),
        ],
        "scaffold_arm_commands": sum(g["commands"] for g in scaf),
        "play_replies_exit_codes": sorted(
            {c for g in scaf for c in g["play_replies_exit_codes"]}
        ),
        "help_line_in_every_scaffold_prompt": all(
            g["help_line_in_prompt"] for g in scaf
        ),
        "clock_line_in_every_scaffold_prompt": all(
            g["clock_line_in_prompt"] for g in scaf
        ),
        "scaffold_boards_with_clock_line": [
            sum(g["boards_with_clock_line"] for g in scaf),
            sum(g["boards_during_play"] for g in scaf),
        ],
        "baseline_free_of_scaffold": not any(
            g["help_line_in_prompt"]
            or g["clock_line_in_prompt"]
            or g["boards_with_clock_line"]
            or g["play_replies"]
            for g in base
        ),
    }
    total = sum(x["usd"] for x in ledger)
    mean_cost = total / len(games)
    by_status: Dict[str, int] = {}
    for x in ledger:
        by_status[x["status"]] = by_status.get(x["status"], 0) + 1
    report = {
        "schema": "caaf.m4.scaffold_pilot_report/1",
        "stage": manifest["stage"],
        "design_sha256": m4stag.design_sha256(manifest),
        "cap_usd": manifest["authorization"]["authorized_usd"],
        "games_in_manifest": len(manifest["jobs"]),
        "games_completed": sum(g["status"] == "completed" for g in games),
        "ledger": {
            "total_usd": round(total, 4),
            "requests": len(ledger),
            "by_status": by_status,
            "max_output_tokens": max((x["output_tokens"] or 0) for x in ledger),
        },
        "works_live": works,
        "per_arm": per_arm,
        "size_rule": {
            "mean_cost_per_game_usd": round(mean_cost, 4),
            "threshold_usd": SIZE_RULE_USD,
            "phase_4b_games": 480 if mean_cost <= SIZE_RULE_USD else 240,
        },
        "games": games,
    }
    v1 = stage_dir.parent / STAGE / "report.json"
    if manifest["stage"] != STAGE and v1.exists():
        ref = json.loads(v1.read_text())
        report["v1_reference"] = {
            "play_replies_commands": ref["works_live"]["play_replies_commands"],
            "scaffold_arm_commands": ref["works_live"]["scaffold_arm_commands"],
            "per_arm": {
                arm: {k: v[k] for k in ("wins", "games", "cost_per_game_usd")}
                for arm, v in ref["per_arm"].items()
            },
            "mean_cost_per_game_usd": ref["size_rule"]["mean_cost_per_game_usd"],
        }
    return report


def write_markdown(report: Dict, path: pathlib.Path) -> None:
    """
    Write `REPORT.md`.

    :param report: output of `build_report()`
    :param path: destination
    """
    w, led, size = report["works_live"], report["ledger"], report["size_rule"]
    lines = [
        TITLES.get(report["stage"], f"# M4 {report['stage']}"),
        "",
        f"- Design sha256 `{report['design_sha256'][:16]}...`, frozen before "
        f"any outcome; cap ${report['cap_usd']:.2f}; Haiku 5.5, default "
        "effort, max_tokens 16,000 in both arms",
        f"- Games: {report['games_completed']} completed of "
        f"{report['games_in_manifest']} (5 positions x 2 arms)",
        f"- Ledger: ${led['total_usd']:.4f} for {led['requests']} requests "
        f"({led['by_status']}); largest reply {led['max_output_tokens']:,} "
        "output tokens",
        "",
        "# Does the Scaffold Work Live",
        "",
        f"- `play replies` commands in the changed arm: "
        f"{w['play_replies_commands']} of {w['scaffold_arm_commands']} "
        "commands, in "
        f"{w['scaffold_games_using_play_replies'][0]} of "
        f"{w['scaffold_games_using_play_replies'][1]} games",
        f"- Help line in every changed-arm prompt: "
        f"{w['help_line_in_every_scaffold_prompt']}; clock line in every "
        f"changed-arm prompt: {w['clock_line_in_every_scaffold_prompt']}",
        f"- Clock line under every board shown during play: "
        f"{w['scaffold_boards_with_clock_line'][0]} of "
        f"{w['scaffold_boards_with_clock_line'][1]} (the final position, "
        "after the game ends, has none by design)",
        f"- Baseline arm free of the scaffold: {w['baseline_free_of_scaffold']}",
    ]
    ref = report.get("v1_reference")
    if ref:
        arms = "; ".join(
            f"{arm} {v['wins']}/{v['games']} wins, ${v['cost_per_game_usd']:.4f} "
            "per game"
            for arm, v in ref["per_arm"].items()
        )
        lines.append(
            f"- v1 (same positions, without the added line): "
            f"{ref['play_replies_commands']} `play replies` in "
            f"{ref['scaffold_arm_commands']} changed-arm commands; {arms}"
        )
    lines += [
        "",
        "# Arms (Descriptive Only)",
        "",
        "Five games per arm cannot show a difference: these rows check the "
        "arms run as designed.",
        "",
        "| Arm | Games | Wins | Endings | Calls per game | Cost per game | "
        "Replies at 16,000 | Step-limit hits | Format errors |",
        "| :-- | ----: | ---: | :------ | -------------: | ------------: | "
        "----------------: | --------------: | ------------: |",
    ]
    for arm, v in report["per_arm"].items():
        ends = ", ".join(f"{k} {n}" for k, n in sorted(v["endings"].items()))
        lines.append(
            f"| {arm} | {v['games']} | {v['wins']} | {ends} | "
            f"{v['calls_per_game']} | ${v['cost_per_game_usd']:.4f} | "
            f"{v['replies_at_limit']} | {v['step_limit_hits']} | "
            f"{v['format_errors']} |"
        )
    lines += [
        "",
        "# Size Rule for 4b",
        "",
        f"- Mean cost per game over all {report['games_in_manifest']} games: "
        f"${size['mean_cost_per_game_usd']:.4f}; frozen threshold "
        f"${size['threshold_usd']}",
        f"- **Phase 4b runs {size['phase_4b_games']} games**",
        "",
        "# Games",
        "",
        "| Job | Won | End | Calls | Step limit | `play replies` | Cost |",
        "| :-- | :-- | :-- | ----: | ---------: | -------------: | ---: |",
    ]
    for g in report["games"]:
        lines.append(
            f"| `{g['job_id']}` | {g['won']} | {g['end']} | "
            f"{g['model_calls']} | {g['step_limit']} | {g['play_replies']} | "
            f"${g['cost_usd']:.4f} |"
        )
    lines += [
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_scaffold_pilot.py"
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
    keys = ("works_live", "per_arm", "size_rule", "ledger")
    print(json.dumps({k: report[k] for k in keys}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
