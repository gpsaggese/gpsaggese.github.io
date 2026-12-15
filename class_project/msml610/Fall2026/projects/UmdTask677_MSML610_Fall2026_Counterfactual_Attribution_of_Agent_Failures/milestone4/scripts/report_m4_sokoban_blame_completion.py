#!/usr/bin/env python3
"""
Report stage 3.3b next to stage 3.3: 3.3 as frozen and the completed counts.

Stage 3.3b runs the 78 continuations stage 3.3 did not complete. This report
shows, per decision, 3.3's frozen result unchanged and, beside it, the same
analysis (3.3's code, unchanged) on every completed 3.3 and 3.3b continuation.
3.3b was added after 3.3's per-decision results were seen, so the completed
column is a completion check, reported next to 3.3 as frozen, never instead.

Reads  : `experiments/m4_sokoban_blame_v1/` (manifest, `report.json`, live
         results and store tapes; read only) and
         `experiments/m4_sokoban_blame_v1b/` (manifest and freeze record,
         results, ledger and store tapes; read only)
Writes : `experiments/m4_sokoban_blame_v1b/report.json` and `REPORT.md`
         (live); `--mode dryrun` checks the code on the mocked records and
         only prints

Usage:
> .venv/bin/python scripts/report_m4_sokoban_blame_completion.py
> .venv/bin/python scripts/report_m4_sokoban_blame_completion.py --mode dryrun

No model calls, no network.
"""

import argparse
import importlib.util
import json
import logging
import pathlib
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_blame_v1b"
BASE = "m4_sokoban_blame_v1"
# The frozen 3.3 fields shown beside the completed analysis.
FIELDS = (
    "decision_id",
    "at_pivot",
    "balanced_n",
    "keep_wins",
    "keep_n",
    "redecide_wins",
    "redecide_n",
    "G",
    "newcombe_95",
    "fisher_p",
    "holm_p",
    "resolved",
    "uninformative",
)


def _script(name: str) -> Any:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 3.3's report: its records reader and analysis, reused unchanged.
_BL = _script("report_m4_sokoban_blame")


# #############################################################################
# Analysis
# #############################################################################


def combine(base_rows: List[Dict], new_rows: List[Dict]) -> List[Dict]:
    """
    Return 3.3's completed continuations with all of 3.3b's records.

    A job completed in both stages would be counted twice, so it is refused.

    :param base_rows: 3.3's rows (`continuation_rows()`)
    :param new_rows: 3.3b's rows
    :return: one row per job with a record, 3.3's errors left out
    """
    done = {r["job_id"] for r in base_rows if r["completed"]}
    twice = sorted(done & {r["job_id"] for r in new_rows})
    if twice:
        raise ValueError(f"Jobs recorded in both stages: {twice[:3]}")
    out = [r for r in base_rows if r["completed"]] + list(new_rows)
    return out


def build_report(
    stage_dir: pathlib.Path, base_dir: pathlib.Path, *, mode: str = "live"
) -> Dict[str, Any]:
    """
    Build the 3.3b report.

    :param stage_dir: stage 3.3b's folder
    :param base_dir: stage 3.3's folder
    :param mode: `live`, or `dryrun` to check the code on the mocked records
    :return: report
    """
    manifest = m4stag.load_stage(stage_dir)
    base = json.loads((base_dir / "experiment_manifest.json").read_text())
    frozen = json.loads((base_dir / "report.json").read_text())
    base_rows = _BL.continuation_rows(base_dir, _BL._results(base_dir, "live"))
    new_rows = _BL.continuation_rows(stage_dir, _BL._results(stage_dir, mode))
    completed = _BL.analyze(base["jobs"], combine(base_rows, new_rows))
    led = _BL._ledger(stage_dir) if mode == "live" else None
    cap = (manifest.get("authorization") or {}).get("authorized_usd")
    report = {
        "schema": "caaf.m4.sokoban_blame_completion_report/1",
        "stage": manifest["stage"],
        "mode": mode,
        "design_sha256": m4stag.design_sha256(manifest),
        "base_design_sha256": manifest["design_basis"]["base_design_sha256"],
        "timing": manifest["analysis"]["timing"],
        "cap_usd": cap,
        "continuations_in_manifest": len(manifest["jobs"]),
        "continuations_recorded": len(new_rows),
        "continuations_completed": sum(r["completed"] for r in new_rows),
        "not_completed": sorted(
            f"{r['job_id']}: {r['status']}"
            for r in new_rows
            if not r["completed"]
        ),
        "not_recorded": len(manifest["jobs"]) - len(new_rows),
        "ledger": led,
        "within_cap": None
        if led is None or cap is None
        else led["total_usd"] <= cap,
        "frozen_3_3": {
            "decisions": [
                {k: d[k] for k in FIELDS} for d in frozen["decisions"]
            ],
            "resolved": frozen["resolved"],
            "informative": frozen["informative"],
        },
        "completed_3_3_plus_3_3b": completed,
        "exploratory_post_hoc": {
            "pooled_pivots": _BL.pooled_pivots(completed["decisions"])
        },
        "amendments": manifest.get("mid_run_amendments", []),
    }
    return report


# #############################################################################
# Markdown
# #############################################################################


def _status(r: Dict) -> str:
    out = "resolved" if r["resolved"] else ""
    if not out and r["uninformative"]:
        out = "uninformative"
    return out


def write_markdown(report: Dict, path: pathlib.Path) -> None:
    """
    Write the report.

    :param report: output of `build_report()`
    :param path: markdown file
    """
    comp = report["completed_3_3_plus_3_3b"]
    frozen = {d["decision_id"]: d for d in report["frozen_3_3"]["decisions"]}
    led = report["ledger"] or {}
    lines = [
        "# M4 Stage 3.3b: Completing the Sokoban Blame Profiles",
        "",
        f"- Design sha256 `{report['design_sha256'][:16]}...`; it completes "
        f"3.3 (design `{report['base_design_sha256'][:8]}`) with the 3.3 jobs "
        "that had no completed record, unchanged",
        f"- **Timing**: {report['timing']}",
        f"- Continuations: {report['continuations_completed']} completed of "
        f"{report['continuations_in_manifest']}; "
        f"{len(report['not_completed'])} errors (not retried); "
        f"{report['not_recorded']} not run",
        f"- Ledger: ${led.get('total_usd', 0):.4f} "
        f"({led.get('by_status', {})}); cap ${report['cap_usd']}; within the "
        f"cap: {report['within_cap']}",
        "",
        "# Per Decision: 3.3 as Frozen and Completed (3.3 + 3.3b)",
        "",
        "| Decision | 3.3 n | 3.3 keep / re-decide | 3.3 G | 3.3 Holm p | "
        "Completed n | Keep / re-decide | G | Newcombe 95% | Fisher p | "
        "Holm p | Status |",
        "| :------- | ----: | :------------------- | ----: | ---------: | "
        "----------: | :--------------- | --: | :----------- | -------: | "
        "-----: | :----- |",
    ]
    for d in comp["decisions"]:
        f = frozen[d["decision_id"]]
        pivot = " (pivot)" if d["at_pivot"] else ""
        lines.append(
            f"| `{d['decision_id']}`{pivot} | {f['balanced_n']} | "
            f"{f['keep_wins']} / {f['redecide_wins']} | {_BL._g(f)} | "
            f"{_BL._p(f['holm_p'])} | {d['balanced_n']} | "
            f"{d['keep_wins']} / {d['redecide_wins']} | {_BL._g(d)} | "
            f"{_BL._ci(d)} | {_BL._p(d['fisher_p'])} | "
            f"{_BL._p(d['holm_p'])} | {_status(d)} |"
        )
    every = comp["check_every_completed"]
    # An unadjusted interval that excludes 0 is easy to misread next to a
    # Holm p of 1, so the sheet says what it does and does not show.
    excl = [
        d
        for d in comp["decisions"]
        if d["newcombe_95"]
        and (d["newcombe_95"][0] > 0 or d["newcombe_95"][1] < 0)
    ]
    unadjusted = (
        "- Unadjusted Newcombe intervals that exclude 0: "
        + ", ".join(
            f"`{d['decision_id']}`{' (pivot)' if d['at_pivot'] else ''}"
            for d in excl
        )
        + ". They are not adjusted for the 20 decisions, and none is resolved "
        "after Holm. At a pivot the keep arm cannot win, so there the "
        "interval shows only that the re-decide arm's recovery rate is above 0"
        if excl
        else "- Every Newcombe interval includes 0"
    )
    lines += [
        unadjusted,
        "",
        f"- Resolved after Holm, 3.3 as frozen: "
        f"{', '.join(report['frozen_3_3']['resolved']) or 'none'}; completed: "
        f"{', '.join(comp['resolved']) or 'none'}",
        f"- Informative decisions: {report['frozen_3_3']['informative']} of 20 "
        f"as frozen, {comp['informative']} of 20 completed",
        f"- Check on every completed continuation (no balancing): resolved "
        f"{', '.join(every['resolved']) or 'none'}",
        f"- Keep-arm wins at a pivot (the referee allows none): "
        f"{', '.join(comp['keep_wins_at_pivot']) or 'none'}",
        "- The completed column is a completion check added after 3.3's "
        "per-decision results were seen; 3.3 as frozen stays the primary "
        "record. An interval that includes 0 shows no effect is measured, "
        "not that there is none",
    ]
    pool = report["exploratory_post_hoc"]["pooled_pivots"]
    if pool["difference"] is not None:
        low, high = pool["newcombe_95"]
        lines += [
            "",
            "# Exploratory, Post Hoc: Pivots Pooled (Completed Counts)",
            "",
            f"- 3.3's amendment 6 summary on the completed counts, not "
            f"pre-specified, not confirmatory, no p-value: keep "
            f"{pool['keep_wins']}/{pool['keep_n']}, re-decide "
            f"{pool['redecide_wins']}/{pool['redecide_n']}; difference "
            f"{pool['difference']:+.2f}, Newcombe 95% [{low:+.2f}, "
            f"{high:+.2f}]",
            "- The keep arm cannot win at a pivot, so the difference is the "
            "re-decide arm's recovery rate there; pooling ignores "
            "differences between the 6 games",
        ]
    if report["not_completed"]:
        lines += ["", "Request errors (not retried):", ""]
        lines += [f"- `{x}`" for x in report["not_completed"]]
    lines += ["", "# Amendments", ""]
    lines += [
        f"- {a['date']}, outcomes seen: {a['outcomes_seen']}: {a['change']}"
        for a in report["amendments"]
    ] or ["- none"]
    lines += [
        "",
        "# Limits",
        "",
        "- Added after 3.3's per-decision results were seen (see Timing); "
        "the completed analysis uses 3.3's code and rules unchanged, but its "
        "existence was decided with those results in view",
        "- 10 continuations per arm resolve only effects of about 45-50 pp; "
        "6 games, all failed by using up the move budget",
        "- One model at default effort, one slack (+6), one Boxoban file",
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_sokoban_blame_completion.py",
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    """
    Build and write (live) or print (dryrun) the report.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--mode", default="live", choices=("live", "dryrun"))
    args = ap.parse_args()
    stage_dir = m4offl.EXPERIMENTS / STAGE
    report = build_report(stage_dir, m4offl.EXPERIMENTS / BASE, mode=args.mode)
    if args.mode == "live":
        m4stag.save_json(stage_dir / "report.json", report)
        write_markdown(report, stage_dir / "REPORT.md")
    comp = report["completed_3_3_plus_3_3b"]
    print(
        json.dumps(
            {
                "continuations_completed": report["continuations_completed"],
                "frozen_resolved": report["frozen_3_3"]["resolved"],
                "completed_resolved": comp["resolved"],
                "completed_informative": comp["informative"],
                "ledger": report["ledger"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
