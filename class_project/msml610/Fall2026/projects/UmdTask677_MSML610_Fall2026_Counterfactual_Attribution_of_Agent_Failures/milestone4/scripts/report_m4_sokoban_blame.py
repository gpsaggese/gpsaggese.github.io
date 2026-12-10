#!/usr/bin/env python3
"""
Report stage 3.3, the Sokoban blame profiles, as frozen in 3.2's manifest.

Per profiled decision: keep and re-decide wins, `G` = re-decide win rate - keep
win rate, its Newcombe 95% interval, the two-sided Fisher exact p and the
Holm-adjusted p over all profiled decisions. A decision with both arms at 0
wins, or both at every win, is uninformative, not "no effect". At the pivot
the keep arm cannot win, so `G` there is the re-decide win rate (checked: the
report flags any keep win at a pivot).

A continuation is won if it solves the level; one ended by a truncated reply
(the output-token limit reached with no command) counts as not won and is
listed per decision and arm.

Balanced count (the approver's rule, recorded in `mid_run_amendments` before
any per-decision result was read): where one arm of a decision has fewer
completed continuations (a cap stop or a request error), both arms are
analyzed at the smaller count, keeping each arm's lowest-numbered completed
replicates. The analysis with every completed continuation is reported next
to it as a check.

Reads  : `experiments/<stage>/`: the manifest, `results_<mode>.json` (or its
         `.gz`), the ledger (read-only) and the store's tapes (read-only)
Writes : `report.json` and `REPORT.md` in the stage folder (`--mode live`);
         with `--mode dryrun` only prints the report (a check of the code on
         the mocked records)

Usage:
> .venv/bin/python scripts/report_m4_sokoban_blame.py
> .venv/bin/python scripts/report_m4_sokoban_blame.py --mode dryrun

No model calls, no network.
"""

import argparse
import collections
import gzip
import importlib.util
import json
import logging
import pathlib
import sqlite3
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import sokoban_lite.blame_selection as sokbls  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_blame_v1"
KEEP, REDECIDE = sokbls.ARMS
ALPHA = 0.05


def _script(name: str) -> Any:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The 4b script's statistics and the 3.2 script's tape and ending helpers.
_AB = _script("report_m4_scaffold_ab")
_RUNS = _script("report_m4_sokoban_pilot")


# #############################################################################
# Statistics
# #############################################################################


def holm(pvalues: List[float]) -> List[float]:
    """
    Return Holm's step-down adjusted p-values, in the input order.

    :param pvalues: raw p-values
    :return: adjusted p-values
    """
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def gain(keep: int, redecide: int, n_keep: int, n_redecide: int) -> Dict:
    """
    Return `G`, its Newcombe 95% interval and the Fisher exact p.

    :param keep: keep-arm wins
    :param redecide: re-decide-arm wins
    :param n_keep: keep-arm continuations
    :param n_redecide: re-decide-arm continuations
    :return: G, interval, p and whether the decision is uninformative
    """
    out: Dict[str, Any] = {
        "keep_wins": keep,
        "keep_n": n_keep,
        "redecide_wins": redecide,
        "redecide_n": n_redecide,
        "G": None,
        "newcombe_95": None,
        "fisher_p": 1.0,
        "uninformative": True,
    }
    if n_keep and n_redecide:
        low, high = _AB.newcombe(redecide, n_redecide, keep, n_keep)
        out["G"] = round(redecide / n_redecide - keep / n_keep, 4)
        out["newcombe_95"] = [round(low, 4), round(high, 4)]
        out["fisher_p"] = _AB.fisher_two_sided(
            redecide, n_redecide - redecide, keep, n_keep - keep
        )
        floor = keep == 0 and redecide == 0
        ceiling = keep == n_keep and redecide == n_redecide
        out["uninformative"] = floor or ceiling
    return out


# #############################################################################
# Analysis
# #############################################################################


def decisions_of(jobs: List[Dict]) -> List[Dict]:
    """
    Return the profiled decisions in manifest order, with their labels.

    :param jobs: the manifest's jobs
    :return: one row per decision
    """
    seen: Dict[str, Dict] = {}
    for j in jobs:
        if j["decision_id"] not in seen:
            lab = j["labels"]
            seen[j["decision_id"]] = {
                "decision_id": j["decision_id"],
                "game": j["decision_id"].split(":")[0],
                "decision": lab["decision"],
                "at_pivot": lab["at_pivot"],
                "pivot_command": lab["pivot_command"],
            }
    return list(seen.values())


def _balanced(rows: List[Dict], n: int) -> List[Dict]:
    """Keep the `n` lowest-numbered replicates (the approver's rule)."""
    return sorted(rows, key=lambda r: r["replicate"])[:n]


def analyze(jobs: List[Dict], rows: List[Dict]) -> Dict[str, Any]:
    """
    Apply the frozen per-decision analysis.

    :param jobs: the manifest's jobs
    :param rows: one row per recorded continuation, with `job_id`,
        `decision_id`, `arm`, `replicate`, `completed`, `won`, `ending`
    :return: per-decision results (balanced, primary) and the check with
        every completed continuation
    """
    decisions = decisions_of(jobs)
    planned = collections.Counter((j["decision_id"], j["arm"]) for j in jobs)
    done: Dict[Tuple[str, str], List[Dict]] = collections.defaultdict(list)
    for r in rows:
        if r["completed"]:
            done[(r["decision_id"], r["arm"])].append(r)
    primary, every = [], []
    for d in decisions:
        # Primary: both arms at the smaller completed count, so a request
        # error in one arm does not weigh the two arms differently.
        k_rows = done[(d["decision_id"], KEEP)]
        r_rows = done[(d["decision_id"], REDECIDE)]
        n = min(len(k_rows), len(r_rows))
        kb, rb = _balanced(k_rows, n), _balanced(r_rows, n)
        row = {
            **d,
            "planned_per_arm": planned[(d["decision_id"], KEEP)],
            "completed": {KEEP: len(k_rows), REDECIDE: len(r_rows)},
            "balanced_n": n,
            **gain(sum(r["won"] for r in kb), sum(r["won"] for r in rb), n, n),
            "truncated_endings": {
                KEEP: sorted(
                    r["job_id"] for r in kb if r["ending"] == "truncated"
                ),
                REDECIDE: sorted(
                    r["job_id"] for r in rb if r["ending"] == "truncated"
                ),
            },
        }
        primary.append(row)
        # Check: every completed continuation, unequal counts allowed.
        every.append(
            {
                "decision_id": d["decision_id"],
                **gain(
                    sum(r["won"] for r in k_rows),
                    sum(r["won"] for r in r_rows),
                    len(k_rows),
                    len(r_rows),
                ),
            }
        )
    # Holm over all profiled decisions, uninformative ones included (as
    # frozen): their Fisher p is 1, so they never change another's rank.
    for table in (primary, every):
        adjusted = holm([r["fisher_p"] for r in table])
        for r, p in zip(table, adjusted):
            r["fisher_p"] = round(r["fisher_p"], 6)
            r["holm_p"] = round(p, 6)
            r["resolved"] = p < ALPHA
    # The referee found no win after the pivot command, so a keep win there
    # would mean a broken fork or referee.
    keep_wins_at_pivot = [
        r["decision_id"] for r in primary if r["at_pivot"] and r["keep_wins"]
    ]
    out = {
        "decisions": primary,
        "resolved": [r["decision_id"] for r in primary if r["resolved"]],
        "informative": sum(not r["uninformative"] for r in primary),
        "balanced_below_plan": [
            r["decision_id"]
            for r in primary
            if r["balanced_n"] < r["planned_per_arm"]
        ],
        "keep_wins_at_pivot": keep_wins_at_pivot,
        "check_every_completed": {
            "decisions": every,
            "resolved": [r["decision_id"] for r in every if r["resolved"]],
            "same_resolved_set": sorted(
                r["decision_id"] for r in every if r["resolved"]
            )
            == sorted(r["decision_id"] for r in primary if r["resolved"]),
        },
    }
    return out


def secondary(rows: List[Dict], primary: List[Dict]) -> Dict[str, Any]:
    """
    Return the descriptive measures: per arm and per game.

    :param rows: per-continuation rows
    :param primary: `analyze()["decisions"]`
    :return: endings, calls, cost and truncated replies per arm; G per game
    """
    per_arm = {}
    for arm in (KEEP, REDECIDE):
        mine = [r for r in rows if r["arm"] == arm and r["completed"]]
        per_arm[arm] = {
            "continuations": len(mine),
            "wins": sum(r["won"] for r in mine),
            "endings": dict(collections.Counter(r["ending"] for r in mine)),
            "calls_mean": round(statistics.mean(r["calls"] for r in mine), 2)
            if mine
            else None,
            "cost_usd": round(sum(r["cost_usd"] for r in mine), 4),
            "cost_per_continuation_usd": round(
                sum(r["cost_usd"] for r in mine) / len(mine), 4
            )
            if mine
            else None,
            "truncated_replies": sum(r["truncated_replies"] for r in mine),
            "ended_by_truncation": sum(r["ending"] == "truncated" for r in mine),
        }
    per_game: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in primary:
        per_game[r["game"]].append(
            {
                "decision": r["decision"],
                "at_pivot": r["at_pivot"],
                "G": r["G"],
                "uninformative": r["uninformative"],
                "resolved": r["resolved"],
            }
        )
    return {"per_arm": per_arm, "per_game": dict(per_game)}


def pooled_pivots(decisions: List[Dict]) -> Dict[str, Any]:
    """
    Return the exploratory, post hoc summary of the pivots pooled together.

    Added at the approver's review after the results were read: it was not
    pre-specified and is not a confirmatory result. No p-value is given, so
    it cannot be read as a test.

    :param decisions: `analyze()["decisions"]`
    :return: pooled wins per arm with Wilson intervals, and the difference
        with its Newcombe interval
    """
    pivots = [d for d in decisions if d["at_pivot"]]
    keep = sum(d["keep_wins"] for d in pivots)
    n_keep = sum(d["keep_n"] for d in pivots)
    redecide = sum(d["redecide_wins"] for d in pivots)
    n_redecide = sum(d["redecide_n"] for d in pivots)
    out: Dict[str, Any] = {
        "label": "exploratory, post hoc: not pre-specified, not confirmatory",
        "pivots": [d["decision_id"] for d in pivots],
        # Each pivot contributes its balanced count, as in the primary result.
        "keep_wins": keep,
        "keep_n": n_keep,
        "redecide_wins": redecide,
        "redecide_n": n_redecide,
        "keep_wilson_95": None,
        "redecide_wilson_95": None,
        "difference": None,
        "newcombe_95": None,
    }
    if n_keep and n_redecide:
        out["keep_wilson_95"] = [round(x, 4) for x in _AB.wilson(keep, n_keep)]
        out["redecide_wilson_95"] = [
            round(x, 4) for x in _AB.wilson(redecide, n_redecide)
        ]
        out["difference"] = round(redecide / n_redecide - keep / n_keep, 4)
        out["newcombe_95"] = [
            round(x, 4) for x in _AB.newcombe(redecide, n_redecide, keep, n_keep)
        ]
    return out


# #############################################################################
# Records
# #############################################################################


def _results(stage_dir: pathlib.Path, mode: str) -> List[Dict]:
    path = stage_dir / f"results_{mode}.json"
    gz = path.with_name(path.name + ".gz")
    text = path.read_text() if path.exists() else gzip.open(gz, "rt").read()
    out: List[Dict] = json.loads(text)
    return out


def continuation_rows(
    stage_dir: pathlib.Path, results: List[Dict]
) -> List[Dict]:
    """
    Return one row per recorded continuation, with its ending from the tape.

    :param stage_dir: stage folder
    :param results: the stage's records
    :return: rows for `analyze()` and `secondary()`
    """
    store = stage_dir / "store"
    rows = []
    for r in results:
        calls = _RUNS._tape_calls(store, r.get("branch_id"))
        out = r.get("outcome") or {}
        ending = _RUNS.classify(r, calls)
        rows.append(
            {
                "job_id": r["job_id"],
                "decision_id": r["decision_id"],
                "arm": r["arm"],
                "replicate": r["replicate"],
                "status": r["status"],
                "completed": r["status"] == "completed",
                # Solved only: a truncated ending is never a win.
                "won": bool(out.get("won")) and ending == "solved",
                "ending": ending,
                "calls": r.get("model_calls") or 0,
                "cost_usd": float(out.get("cost_usd") or 0.0),
                "truncated_replies": sum(c["truncated"] for c in calls),
            }
        )
    return rows


def _ledger(stage_dir: pathlib.Path) -> Optional[Dict]:
    path = stage_dir / "ledger.sqlite"
    out = None
    if path.exists():
        rows = _RUNS._ledger(path)
        by: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            by[r["status"]][0] += 1
            by[r["status"]][1] += int(r["liability"] or 0)
        # Error type of each failed request, as the client logged it.
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            errors = collections.Counter(
                e
                for (e,) in db.execute(
                    "select error_type from requests where status != 'settled'"
                )
            )
        finally:
            db.close()
        out = {
            "total_usd": round(sum(v[1] for v in by.values()) / 1e9, 4),
            "requests": len(rows),
            "by_status": {
                k: {"requests": v[0], "usd": round(v[1] / 1e9, 4)}
                for k, v in sorted(by.items())
            },
            "failed_request_types": dict(sorted(errors.items())),
        }
    return out


def build_report(
    stage_dir: pathlib.Path, *, mode: str = "live"
) -> Dict[str, Any]:
    """
    Build the stage 3.3 report.

    :param stage_dir: stage folder
    :param mode: `live`, or `dryrun` to check the code on the mocked records
    :return: report
    """
    manifest = json.loads((stage_dir / "experiment_manifest.json").read_text())
    results = _results(stage_dir, mode)
    rows = continuation_rows(stage_dir, results)
    analysis = analyze(manifest["jobs"], rows)
    led = _ledger(stage_dir) if mode == "live" else None
    cap = (manifest.get("authorization") or {}).get("authorized_usd")
    report = {
        "schema": "caaf.m4.sokoban_blame_report/1",
        "stage": manifest["stage"],
        "mode": mode,
        "design_sha256": m4stag.design_sha256(manifest),
        "cap_usd": cap,
        "workers": manifest["design"]["workers"],
        "continuations_in_manifest": len(manifest["jobs"]),
        "continuations_recorded": len(rows),
        "continuations_completed": sum(r["completed"] for r in rows),
        "not_completed": sorted(
            f"{r['job_id']}: {r['status']}" for r in rows if not r["completed"]
        ),
        "not_recorded": len(manifest["jobs"]) - len(rows),
        "ledger": led,
        "within_cap": None
        if led is None or cap is None
        else led["total_usd"] <= cap,
        "amendments": manifest.get("mid_run_amendments", []),
        "analysis_frozen": manifest["analysis"]["frozen_in_3_2"]["analysis"],
        **analysis,
        "secondary": secondary(rows, analysis["decisions"]),
        "exploratory_post_hoc": {
            "pooled_pivots": pooled_pivots(analysis["decisions"])
        },
    }
    return report


# #############################################################################
# Markdown
# #############################################################################


def _p(x: float) -> str:
    return f"{x:.3f}" if x >= 0.001 else f"{x:.1e}"


def _g(r: Dict) -> str:
    out = "n/a" if r["G"] is None else f"{r['G']:+.2f}"
    return out


def _ci(r: Dict) -> str:
    ci = r["newcombe_95"]
    out = "n/a" if ci is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
    return out


def _flag(r: Dict) -> str:
    out = ""
    if r["resolved"]:
        out = "resolved"
    elif r["uninformative"]:
        out = "uninformative"
    return out


def _pooled_markdown(pool: Dict) -> List[str]:
    """
    Return the section of the exploratory, post hoc pooled pivot summary.

    :param pool: `pooled_pivots()` output
    :return: markdown lines
    """
    lines = [
        "",
        "# Exploratory, Post Hoc: Pivots Pooled (Not Pre-Specified)",
        "",
        "- Added at the approver's review after every result above had been "
        "read (see Amendments). It was not pre-specified and is not a "
        "confirmatory result; the primary result is the per-decision analysis "
        "above, where no decision is resolved",
        f"- Pooled over the {len(pool['pivots'])} pivots at their balanced "
        "counts",
    ]
    if pool["difference"] is not None:
        lines += [
            "",
            "| Arm | Wins | Continuations | Rate | Wilson 95% |",
            "| :-- | ---: | ------------: | ---: | :--------- |",
        ]
        for name, arm in (("Keep", "keep"), ("Re-decide", "redecide")):
            k, n = pool[f"{arm}_wins"], pool[f"{arm}_n"]
            low, high = pool[f"{arm}_wilson_95"]
            lines.append(
                f"| {name} | {k} | {n} | {k / n:.2f} | [{low:.2f}, {high:.2f}] |"
            )
        low, high = pool["newcombe_95"]
        lines += [
            "",
            f"- Difference (re-decide - keep): {pool['difference']:+.2f}, "
            f"Newcombe 95% [{low:+.2f}, {high:+.2f}]. No p-value is given",
            "- At a pivot the keep arm cannot win (the referee found no win "
            "within the moves left after the original command), so the keep "
            "rate is 0 by construction and the difference is the re-decide "
            "arm's recovery rate at the pivots. The Newcombe interval also "
            "allows for keep-arm uncertainty that the construction rules out; "
            "the re-decide Wilson interval is the interval of that rate",
            "- Pooling treats the continuations of the 6 pivots as one sample: "
            "the interval ignores differences between games and says nothing "
            "about pivots beyond these 6",
        ]
    return lines


def write_markdown(report: Dict, path: pathlib.Path) -> None:
    """
    Write the human-readable report.

    :param report: output of `build_report()`
    :param path: markdown file to write
    """
    led = report["ledger"] or {}
    lines = [
        "# M4 Stage 3.3: Sokoban Blame Profiles",
        "",
        f"- Design sha256 `{report['design_sha256'][:16]}...`; selection rule "
        "and analysis frozen in 3.2's manifest before any 3.2 outcome; cap "
        f"${report['cap_usd']:.2f}; {report['workers']} workers; Haiku 5.5, "
        "default effort, max_tokens 64,000, at most 5 steps per command",
        f"- Continuations: {report['continuations_completed']} completed of "
        f"{report['continuations_in_manifest']} "
        f"({len(report['not_completed'])} errors, {report['not_recorded']} "
        "not run)",
    ]
    if led:
        retained = led["by_status"].get("uncertain_maximum_retained")
        lines.append(
            f"- Ledger: ${led['total_usd']:.4f} for {led['requests']} requests; "
            + (
                f"includes {retained['requests']} failed requests kept at "
                f"their maximum (${retained['usd']:.4f}), whose real cost is "
                "unknown; "
                if retained
                else ""
            )
            + f"within the cap: {report['within_cap']}"
        )
    lines += [
        "",
        "# What Was Measured",
        "",
        "- Each continuation starts from the checkpoint before a decision's "
        "model call. `keep_original_reply` forces the original reply once; "
        "`redecide_reply` samples a new one; both play to the end",
        "- `G` = re-decide win rate - keep win rate. At the pivot the keep arm "
        "cannot win, so `G` there is the re-decide win rate",
        "- A continuation ended by a truncated reply counts as not won and is "
        "listed below",
        "- Where an arm has fewer completed continuations (a request error), "
        "both arms are analyzed at the smaller count with each arm's "
        "lowest-numbered replicates (the approver's rule, recorded before any "
        "per-decision result was read)",
        "",
        "# Primary Result: Gain per Decision",
        "",
        f"- Informative decisions: {report['informative']} of "
        f"{len(report['decisions'])}; resolved after Holm over all "
        f"{len(report['decisions'])} (Holm p < {ALPHA}): "
        f"{len(report['resolved'])}",
        "- Uninformative means both arms at 0 wins (or both at every win): a "
        'floor or ceiling, not "no effect"',
        "",
        "| Game | Decision | Pivot | Keep wins | Re-decide wins | G | "
        "Newcombe 95% | Fisher p | Holm p | |",
        "| :--- | -------: | :---: | --------: | -------------: | --: | :--- | "
        "-------: | -----: | :-- |",
    ]
    for r in report["decisions"]:
        lines.append(
            f"| `{r['game']}` | {r['decision']} | "
            f"{'yes' if r['at_pivot'] else ''} | "
            f"{r['keep_wins']}/{r['keep_n']} | "
            f"{r['redecide_wins']}/{r['redecide_n']} | {_g(r)} | {_ci(r)} | "
            f"{_p(r['fisher_p'])} | {_p(r['holm_p'])} | {_flag(r)} |"
        )
    if report["keep_wins_at_pivot"]:
        lines += [
            "",
            "- **Check failed**: the keep arm won at a pivot, where the "
            f"referee found no win: {report['keep_wins_at_pivot']}",
        ]
    below = report["balanced_below_plan"]
    check = report["check_every_completed"]
    lines += [
        "",
        "# Completion per Decision and Arm",
        "",
        (
            f"- Decisions analyzed below the planned 10 per arm: all {len(below)}"
            if len(below) == len(report["decisions"])
            else f"- Decisions analyzed below the planned 10 per arm: {len(below)}"
            + (f" ({', '.join(f'`{d}`' for d in below)})" if below else "")
        ),
        "- With every completed continuation (unbalanced) instead: resolved "
        f"{len(check['resolved'])}; same resolved set as the primary: "
        f"{check['same_resolved_set']}",
        "",
        "| Decision | Keep completed | Re-decide completed | Analyzed per arm |",
        "| :------- | -------------: | ------------------: | ---------------: |",
    ]
    for r in report["decisions"]:
        c = r["completed"]
        lines.append(
            f"| `{r['decision_id']}` | {c[KEEP]} | {c[REDECIDE]} | "
            f"{r['balanced_n']} |"
        )
    if report["not_completed"]:
        lines += ["", "Request errors (not retried):", ""]
        lines += [f"- `{x}`" for x in report["not_completed"]]
    sec = report["secondary"]
    lines += [
        "",
        "# Secondary Measures (Descriptive)",
        "",
        "| Arm | Continuations | Wins | Calls (mean) | Cost | Cost each | "
        "Truncated replies | Ended by truncation | Endings |",
        "| :-- | ------------: | ---: | -----------: | ---: | --------: | "
        "----------------: | ------------------: | :------ |",
    ]
    for arm, a in sec["per_arm"].items():
        endings = ", ".join(f"{k} {v}" for k, v in sorted(a["endings"].items()))
        lines.append(
            f"| `{arm}` | {a['continuations']} | {a['wins']} | "
            f"{a['calls_mean']} | ${a['cost_usd']:.2f} | "
            f"${a['cost_per_continuation_usd']} | {a['truncated_replies']} | "
            f"{a['ended_by_truncation']} | {endings} |"
        )
    lines += ["", "Per game, `G` by decision (descriptive):", ""]
    for game, ds in sec["per_game"].items():
        cells = ", ".join(
            f"d{d['decision']}{'*' if d['at_pivot'] else ''} "
            + ("n/a" if d["G"] is None else f"{d['G']:+.2f}")
            + (" (u)" if d["uninformative"] else "")
            for d in ds
        )
        lines.append(f"- `{game}`: {cells}")
    lines += ["", "(`*` pivot; `(u)` uninformative)"]
    truncated = [
        (r["decision_id"], arm, j)
        for r in report["decisions"]
        for arm, js in r["truncated_endings"].items()
        for j in js
    ]
    lines += [
        "",
        f"Continuations ended by a truncated reply (counted as not won): "
        f"{len(truncated)}",
    ]
    lines += [f"- `{j}`" for _, _, j in truncated]
    lines += _pooled_markdown(report["exploratory_post_hoc"]["pooled_pivots"])
    lines += ["", "# Amendments", ""]
    for a in report["amendments"]:
        lines.append(
            f"- {a['date']}, outcomes seen: {a['outcomes_seen']}"
            + (
                f" ({a['outcomes_seen_detail']})"
                if a.get("outcomes_seen_detail")
                else ""
            )
            + f": {a['change']}"
        )
    lines += [
        "",
        "# Limits",
        "",
    ]
    types = ", ".join(
        f"{v} {k}" for k, v in led.get("failed_request_types", {}).items()
    )
    lines += [
        f"- {len(report['not_completed'])} continuations were lost to network "
        "and provider errors (as logged by the client: "
        f"{types or 'none'}), and {report['not_recorded']} were not run "
        "because the stage ended at its last stop. None is outcome-related: "
        "each failed while its request was in flight, so it has no result, "
        "and which jobs were hit depended on timing and the job order (see "
        "Amendments for each stop and its cause)",
        "- Below the frozen 10 per arm, the analyzed counts resolve only "
        "larger effects: 10 per arm already resolves only about 45-50 pp",
        "- 6 games, all failed by using up the move budget; dead-square "
        "failures, decisions after the pivot, decisions before a game's last "
        "5 and games beyond the first 6 are not measured",
        "- One model at default effort, one slack (+6), one Boxoban file",
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_sokoban_blame.py",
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
    ap.add_argument("--stage", default=STAGE, help="experiments/<stage>")
    ap.add_argument("--mode", default="live", choices=("live", "dryrun"))
    args = ap.parse_args()
    stage_dir = m4offl.EXPERIMENTS / args.stage
    report = build_report(stage_dir, mode=args.mode)
    if args.mode == "live":
        m4stag.save_json(stage_dir / "report.json", report)
        write_markdown(report, stage_dir / "REPORT.md")
    keys = ("continuations_completed", "informative", "resolved", "ledger")
    print(json.dumps({k: report[k] for k in keys}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
