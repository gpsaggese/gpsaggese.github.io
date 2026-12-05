#!/usr/bin/env python3
"""
Build the stage 3.4 Sokoban taxonomy: label every decision of the 6 runs that
stage 3.3 profiled with the 4 task-independent categories of the handoff.

Three categories are checked by the solver and the replayed board, with no
judgment:

- `irreversible_loss`: a box pushed onto a dead square, or the level solvable
  (with no move budget) before the decision and proven unsolvable after it
- `budget_exhausted_while_winnable`: the level solvable within the moves left
  before the decision, not after it, while still solvable with no budget
- `revisiting_states`: a step of the command reaches a player-and-boxes
  position already reached earlier in the game (wasted moves)

The fourth, `false_claim_about_environment` (the reply claims a box can reach
a goal, a path is free, the level is or is not solvable, or a fact about the
board, and the board or the solver says otherwise), comes from a hand-written
review of every reply (`claims_review.json` in the stage folder), each claim
checked against the replayed board or the solver. Decisions without a review
are listed as pending.

Labels are descriptive and unreviewed until Linu reviews them. The measured
3.3 statistics are attached to the 20 profiled decisions; no label is a
causal claim.

Reads  : `experiments/m4_sokoban_runs_v1/` (manifest, results, tapes; read
         only), `experiments/m4_sokoban_blame_v1/` (manifest, `report.json`)
Writes : `experiments/m4_sokoban_taxonomy_v1/`: `taxonomy.json`,
         `taxonomy.csv`, `TAXONOMY.md` (the review sheet); with `--sheet
         <path>`, also a reading sheet (board, reply and solver facts per
         decision) for the claim review

Usage:
> .venv/bin/python scripts/build_m4_sokoban_taxonomy.py
> .venv/bin/python scripts/build_m4_sokoban_taxonomy.py --sheet /tmp/sheet.md

No model calls, no network.
"""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402

import sokoban.board as sboard  # noqa: E402
import sokoban.solver as ssolve  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = "m4_sokoban_taxonomy_v1"
SOURCE = "m4_sokoban_runs_v1"
BLAME = "m4_sokoban_blame_v1"
CLAIMS = "claims_review.json"
# Proposed new category, checked against the solver when tagged.
RESIGNATION = "premature_resignation"
# Move budget standing in for "no budget": far above any level's optimum here
# (30-40 moves), so a `None` from the solver means unsolvable, not too long.
UNBOUNDED = 400
LABELS = (
    "irreversible_loss",
    "budget_exhausted_while_winnable",
    "revisiting_states",
    "false_claim_about_environment",
)
DEFINITIONS = {
    "irreversible_loss": "A box pushed onto a dead square, or the level "
    "solvable with no move budget before the decision and proven unsolvable "
    "after it (chess: actual rook loss)",
    "budget_exhausted_while_winnable": "The level solvable within the moves "
    "left before the decision and not after it, while still solvable with no "
    "budget (chess: clock-aware win lost)",
    "revisiting_states": "A step of the command reaches a player-and-boxes "
    "position already reached earlier in the game; the moves in between are "
    "wasted (chess: board revisited while spending clock). Descriptive, not "
    "a cause",
    "false_claim_about_environment": "A specific factual statement in the "
    "public reply (a box can reach a goal, a path is free, the level is or "
    "is not solvable, where a box or goal is) contradicted by the replayed "
    "board or the solver (chess: false claim about attacks or replies). Not "
    "an inference about hidden reasoning",
}


# #############################################################################
# Records
# #############################################################################


def _load(path: pathlib.Path) -> Any:
    gz = path.with_name(path.name + ".gz")
    text = path.read_text() if path.exists() else gzip.open(gz, "rt").read()
    return json.loads(text)


def tape_decisions(tape_path: pathlib.Path) -> List[Dict]:
    """
    Return each accepted `play move` with the reply that sent it.

    A decision is a command the board accepted (its output starts with "You
    moved"), numbered from 1 as the referee numbers them; refused, blocked
    and `play show` commands are not decisions.

    :param tape_path: the game's tape
    :return: one row per decision, in order
    """
    entries = [json.loads(line) for line in tape_path.read_text().splitlines()]
    calls = {e["step"]: e for e in entries if e["kind"] == "model_call"}
    out = []
    for e in entries:
        if e["kind"] != "command":
            continue
        output = (e.get("response") or {}).get("output", "")
        if not output.startswith("You moved"):
            continue
        reply = calls[e["step"]]["response"]["content"]
        out.append(
            {
                "decision": len(out) + 1,
                "model_call_step": e["step"],
                "command": e["request"]["command"],
                "accepted": output.split("\n", 1)[0],
                "reply_text": reply,
                "reply_sha256": hashlib.sha256(reply.encode()).hexdigest(),
            }
        )
    return out


def replay(rows: List[str], commands: List[str]) -> Tuple[List, List[int]]:
    """
    Replay the accepted commands step by step.

    :param rows: level rows
    :param commands: accepted step letters per command
    :return: positions (player, boxes) at every step from the start, and the
        index of the position after each command
    """
    level = sboard.parse_level(tuple(rows))
    player, boxes = level.start_player, level.start_boxes
    positions = [(player, boxes)]
    ends = []
    for cmd in commands:
        for ch in cmd:
            player, boxes, _ = sboard.step(level, player, boxes, ch.upper())
            positions.append((player, boxes))
        ends.append(len(positions) - 1)
    return positions, ends


# #############################################################################
# Checks
# #############################################################################


def solvable(rows: List[str], position: Tuple, cache: Dict) -> Optional[bool]:
    """
    Return whether the level can be solved from a position with no budget.

    :param rows: level rows
    :param position: (player, boxes)
    :param cache: results by position
    :return: True, False (proven), or None if the search hit its node limit
    """
    if position not in cache:
        player, boxes = position
        level = sboard.parse_level(tuple(rows))
        try:
            best = (
                0
                if boxes == level.goals
                else ssolve.min_moves(tuple(rows), player, boxes, UNBOUNDED)
            )
            cache[position] = best is not None
        except ssolve.SearchLimit:
            cache[position] = None
    out: Optional[bool] = cache[position]
    return out


def revisits(positions: List, start: int, end: int) -> List[Dict]:
    """
    Return the steps in (start, end] that reach an earlier position.

    :param positions: every position of the game, from the start
    :param start: index of the position before the command
    :param end: index of the position after the command
    :return: per revisiting step: its index, the earlier index, wasted steps
    """
    first: Dict[Tuple, int] = {}
    for i, p in enumerate(positions[:start]):
        first.setdefault(p, i)
    out = []
    for i in range(start, end + 1):
        p = positions[i]
        if i > start and p in first:
            out.append(
                {"step": i, "earlier_step": first[p], "wasted": i - first[p]}
            )
        first.setdefault(p, i)
    return out


def auto_labels(before: Dict, after: Dict, dead_push: bool, rev: List) -> Dict:
    """
    Return the three labels checked by the solver and the board.

    :param before: facts before the decision (`win`, `solvable`)
    :param after: facts after it
    :param dead_push: a box was pushed onto a dead square
    :param rev: `revisits()` of the command
    :return: label -> True, False, or None (the solver could not decide)
    """
    # Irreversible: a dead-square push, or solvable before and proven
    # unsolvable after; unknown if the solver could not decide either side.
    if dead_push or (before["solvable"] and after["solvable"] is False):
        irreversible: Optional[bool] = True
    elif after["solvable"] is True or before["solvable"] is False:
        irreversible = False
    else:
        irreversible = None
    # Budget: winnable within the moves left before, not after, while still
    # solvable with no budget; unknown if the no-budget check is undecided.
    budget: Optional[bool] = None
    if after["solvable"] is not None:
        budget = bool(before["win"] and not after["win"] and after["solvable"])
    out = {
        "irreversible_loss": irreversible,
        "budget_exhausted_while_winnable": budget,
        "revisiting_states": bool(rev),
    }
    return out


# #############################################################################
# Build
# #############################################################################


def _stats(report: Dict) -> Dict[str, Dict]:
    out = {}
    for r in report["decisions"]:
        status = "unresolved"
        if r["resolved"]:
            status = "resolved"
        elif r["uninformative"]:
            status = "uninformative"
        out[r["decision_id"]] = {
            "G": r["G"],
            "newcombe_95": r["newcombe_95"],
            "fisher_p": r["fisher_p"],
            "holm_p": r["holm_p"],
            "keep": f"{r['keep_wins']}/{r['keep_n']}",
            "redecide": f"{r['redecide_wins']}/{r['redecide_n']}",
            "causal_status": status,
        }
    return out


def build(
    source_dir: pathlib.Path, blame_dir: pathlib.Path, stage_dir: pathlib.Path
) -> Dict[str, Any]:
    """
    Label every decision of the profiled runs.

    :param source_dir: stage 3.2 folder
    :param blame_dir: stage 3.3 folder
    :param stage_dir: this stage's folder (for the claim review)
    :return: taxonomy
    """
    manifest = json.loads((source_dir / "experiment_manifest.json").read_text())
    tasks = {j["job_id"]: j["task"] for j in manifest["jobs"]}
    results = {r["job_id"]: r for r in _load(source_dir / "results_live.json")}
    blame = json.loads((blame_dir / "experiment_manifest.json").read_text())
    stats = _stats(json.loads((blame_dir / "report.json").read_text()))
    claims_path = stage_dir / CLAIMS
    claims = (
        json.loads(claims_path.read_text())["decisions"]
        if claims_path.exists()
        else {}
    )
    rows_out = []
    for g in blame["selection"]["selected"]:
        job, task = results[g["job_id"]], tasks[g["job_id"]]
        game = g["job_id"].split(":")[0]
        out = job["outcome"]
        decisions = tape_decisions(
            source_dir / "store" / "tapes" / f"{job['branch_id']}.jsonl"
        )
        # The tape's accepted commands must be the referee's commands.
        letters = [d["accepted"].split()[2] for d in decisions]
        assert letters == out["commands"], game
        positions, ends = replay(task["level"], out["commands"])
        level = sboard.parse_level(tuple(task["level"]))
        dead = sboard.dead_squares(tuple(task["level"]))
        cache: Dict = {}
        for d in decisions:
            k = d["decision"]
            start = 0 if k == 1 else ends[k - 2]
            end = ends[k - 1]
            facts = []
            # Each step uses one move, so the position index is moves used.
            for used, j in ((start, k - 1), (end, k)):
                idx = used
                facts.append(
                    {
                        "player": list(positions[idx][0]),
                        "boxes": sorted(list(b) for b in positions[idx][1]),
                        "boxes_on_goals": len(positions[idx][1] & level.goals),
                        "moves_used": used,
                        "moves_left": task["move_limit"] - used,
                        "min_moves_left": out["min_moves_left"][j],
                        "win": out["min_moves_left"][j] is not None,
                        "solvable": solvable(
                            task["level"], positions[idx], cache
                        ),
                    }
                )
            before, after = facts
            pushed = [
                b
                for i in range(start + 1, end + 1)
                for b in positions[i][1] - positions[i - 1][1]
            ]
            dead_push = any(b in dead and b not in level.goals for b in pushed)
            rev = revisits(positions, start, end)
            labels = auto_labels(before, after, dead_push, rev)
            decision_id = f"{game}:d{k:02d}"
            review = claims.get(decision_id)
            labels["false_claim_about_environment"] = (
                None if review is None else bool(review["false_claim"])
            )
            new_labels = (review or {}).get("new_labels", [])
            # A proposed category is checked, not trusted: a resignation is a
            # false claim made while the solver wins within the moves left,
            # with a command that pushes no box.
            if RESIGNATION in new_labels:
                accepted = out["commands"][k - 1]
                assert before["win"] and accepted.islower(), decision_id
                assert labels["false_claim_about_environment"], decision_id
            rows_out.append(
                {
                    "decision_id": decision_id,
                    "game": game,
                    "level_id": task["level_id"],
                    "run_branch_id": job["branch_id"],
                    "decision": k,
                    "model_call_step": d["model_call_step"],
                    "profiled": k in g["decisions"],
                    "at_pivot": k == g["pivot_command"],
                    "after_pivot": k > g["pivot_command"],
                    "command": d["command"],
                    "accepted": out["commands"][k - 1],
                    "reply_text": d["reply_text"],
                    "reply_sha256": d["reply_sha256"],
                    "before": before,
                    "after": after,
                    "dead_square_push": dead_push,
                    "revisits": rev,
                    "labels": labels,
                    "observed_labels": [x for x in LABELS if labels[x]],
                    "new_labels": new_labels,
                    "uncertain": [x for x in LABELS if labels[x] is None]
                    + (
                        ["false_claim_interpretation"]
                        if review and review.get("uncertain")
                        else []
                    ),
                    "claim_review": review,
                    "m4_3_3_statistics": stats.get(decision_id),
                }
            )
    return {"decisions": rows_out, "summary": summarize(rows_out, claims_path)}


def _count(rows: List[Dict], label: str) -> Dict[str, int]:
    hit = [r for r in rows if r["labels"][label]]
    return {
        "decisions": len(hit),
        "runs": len({r["game"] for r in hit}),
        "levels": len({r["level_id"] for r in hit}),
    }


def _count_new(rows: List[Dict], name: str) -> Dict[str, int]:
    hit = [r for r in rows if name in r["new_labels"]]
    return {
        "decisions": len(hit),
        "runs": len({r["game"] for r in hit}),
        "levels": len({r["level_id"] for r in hit}),
    }


def summarize(rows: List[Dict], claims_path: pathlib.Path) -> Dict[str, Any]:
    """
    Return label counts with decision, run and level denominators.

    :param rows: labelled decisions
    :param claims_path: the hand-written claim review
    :return: summary
    """
    profiled = [r for r in rows if r["profiled"]]
    review = json.loads(claims_path.read_text()) if claims_path.exists() else {}
    out = {
        "schema": "caaf.m4.sokoban_taxonomy/1",
        "api_calls": 0,
        "api_cost_usd": 0,
        "denominators": {
            "decisions": len(rows),
            "runs": len({r["game"] for r in rows}),
            "levels": len({r["level_id"] for r in rows}),
            "profiled_decisions": len(profiled),
        },
        "label_counts": {x: _count(rows, x) for x in LABELS},
        "label_counts_profiled": {x: _count(profiled, x) for x in LABELS},
        "uncertain": {
            x: sum(x in r["uncertain"] for r in rows)
            for x in (*LABELS, "false_claim_interpretation")
        },
        "claims_reviewed": sum(r["claim_review"] is not None for r in rows),
        "categories_observed": [
            x for x in LABELS if any(r["labels"][x] for r in rows)
        ],
        "categories_not_observed": [
            x for x in LABELS if not any(r["labels"][x] for r in rows)
        ],
        "new_categories": [
            {
                **n,
                **_count_new(rows, n["name"]),
                "profiled_decisions": _count_new(profiled, n["name"])[
                    "decisions"
                ],
            }
            for n in review.get("new_categories", [])
        ],
        "review_status": review.get(
            "review_status", "unreviewed: pending Linu's review"
        ),
        "reviewer": review.get("reviewer"),
        "definitions": DEFINITIONS,
        "unbounded_budget": UNBOUNDED,
    }
    return out


# #############################################################################
# Outputs
# #############################################################################


def write_csv(rows: List[Dict], path: pathlib.Path) -> None:
    """
    Write one row per decision.

    :param rows: labelled decisions
    :param path: CSV file
    """
    cols = [
        "decision_id",
        "level_id",
        "decision",
        "profiled",
        "at_pivot",
        "accepted",
        *LABELS,
        "uncertain",
        "G",
        "causal_status",
    ]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            st = r["m4_3_3_statistics"] or {}
            w.writerow(
                [
                    r["decision_id"],
                    r["level_id"],
                    r["decision"],
                    r["profiled"],
                    r["at_pivot"],
                    r["accepted"],
                    *[r["labels"][x] for x in LABELS],
                    ";".join(r["uncertain"]),
                    st.get("G"),
                    st.get("causal_status"),
                ]
            )


def _mark(v: Optional[bool]) -> str:
    out = {True: "yes", False: "", None: "?"}[v]
    return out


def _findings(rows: List[Dict]) -> List[str]:
    """
    Return the descriptive findings: how each pivot was lost, where claims sit.

    :param rows: labelled decisions
    :return: markdown lines
    """
    pivots = [r for r in rows if r["at_pivot"]]
    budget = [
        r for r in pivots if r["labels"]["budget_exhausted_while_winnable"]
    ]
    zero = [
        r
        for r in budget
        if r["before"]["min_moves_left"] == r["before"]["moves_left"]
    ]
    false = [r for r in rows if r["labels"]["false_claim_about_environment"]]
    early = [r for r in false if not r["after_pivot"]]
    resign = [r for r in rows if RESIGNATION in r["new_labels"]]
    lines = [
        "# Findings (Descriptive)",
        "",
        f"- Pivots: {len(budget)} of {len(pivots)} lose the move budget while "
        "the level stays solvable; "
        + ", ".join(
            f"`{r['decision_id']}`"
            for r in pivots
            if r["labels"]["irreversible_loss"]
        )
        + " makes the level unsolvable. "
        f"{len(zero)} of the budget pivots are taken with no slack left "
        "(the minimum moves equal the moves left), so the slack was spent by "
        "earlier decisions",
        f"- False claims: {len(false)} decisions in "
        f"{len({r['game'] for r in false})} runs; {len(early)} before or at "
        "the pivot, all of them in profiled decisions"
        if all(r["profiled"] for r in early)
        else f"- False claims: {len(false)} decisions; {len(early)} before or "
        "at the pivot",
        f"- Proposed `{RESIGNATION}` (emerged after the 3.3 results were "
        f"seen; pending Linu's review): {len(resign)} decisions in "
        f"{len({r['game'] for r in resign})} runs ("
        + ", ".join(sorted({f"`{r['game']}`" for r in resign}))
        + "); "
        + f"{sum(r['at_pivot'] for r in resign)} of them are pivots",
        "- No profiled decision is resolved in 3.3, so no label has a "
        "measured effect; the labels describe what happened, not what caused "
        "the failure",
        "",
    ]
    return lines


def write_markdown(tax: Dict, path: pathlib.Path) -> None:
    """
    Write the review sheet.

    :param tax: output of `build()`
    :param path: markdown file
    """
    s = tax["summary"]
    den = s["denominators"]
    lines = [
        "# M4 Stage 3.4: Sokoban Taxonomy (Review Sheet)",
        "",
        f"- Status: **{s['review_status']}**",
        f"- Scope: every decision (accepted `play move`) of the "
        f"{den['runs']} runs profiled in 3.3: {den['decisions']} decisions on "
        f"{den['levels']} levels, {den['profiled_decisions']} of them "
        "profiled (with a measured `G`)",
        "- Three categories are checked by the solver and the replayed board; "
        "false claims come from reading every reply, each claim checked "
        "against the board or the solver",
        f"- Claim reviews: {s['claims_reviewed']} of {den['decisions']} "
        "decisions",
        "- $0, no API calls",
        "",
        "# Categories",
        "",
        "| Category | Decisions | Runs | Levels | Profiled decisions | "
        "Uncertain |",
        "| :------- | --------: | ---: | -----: | -----------------: | "
        "--------: |",
    ]
    # A reviewed claim label is never undecided; its uncertain readings are
    # counted here.
    extra = {
        "false_claim_about_environment": s["uncertain"][
            "false_claim_interpretation"
        ]
    }
    for x in LABELS:
        c, p = s["label_counts"][x], s["label_counts_profiled"][x]
        lines.append(
            f"| `{x}` | {c['decisions']} of {den['decisions']} | {c['runs']} "
            f"of {den['runs']} | {c['levels']} of {den['levels']} | "
            f"{p['decisions']} of {den['profiled_decisions']} | "
            f"{s['uncertain'][x] + extra.get(x, 0)} |"
        )
    lines += [
        "",
        f"- Observed: {', '.join(f'`{x}`' for x in s['categories_observed']) or 'none'}",
        "- Not observed: "
        + (", ".join(f"`{x}`" for x in s["categories_not_observed"]) or "none"),
        "- New categories: "
        + (
            "; ".join(
                f"`{n['name']}` ({n.get('status', 'proposed')}; "
                f"{n['decisions']} decisions in {n['runs']} runs, "
                f"{n['profiled_decisions']} profiled): {n['definition']}"
                for n in s["new_categories"]
            )
            or "none"
        ),
        "",
        *_findings(tax["decisions"]),
        "# Definitions",
        "",
    ]
    lines += [f"- `{k}`: {v}" for k, v in s["definitions"].items()]
    lines += [
        "",
        "# Profiled Decisions",
        "",
        "| Decision | Pivot | Moves left | Min moves left | Labels | G | "
        "Status |",
        "| :------- | :---: | ---------: | -------------: | :----- | --: | "
        ":----- |",
    ]
    for r in tax["decisions"]:
        if not r["profiled"]:
            continue
        st = r["m4_3_3_statistics"] or {}
        mm = (
            f"{r['before']['min_moves_left']} -> {r['after']['min_moves_left']}"
        ).replace("None", "none")
        lines.append(
            f"| `{r['decision_id']}` | {'yes' if r['at_pivot'] else ''} | "
            f"{r['before']['moves_left']} -> {r['after']['moves_left']} | {mm} "
            f"| {', '.join(r['observed_labels'] + r['new_labels']) or '-'} | "
            f"{st.get('G'):+.2f} | {st.get('causal_status')} |"
        )
    lines += ["", "# All Decisions by Game", ""]
    for game in dict.fromkeys(r["game"] for r in tax["decisions"]):
        lines += [
            f"## `{game}`",
            "",
            "| k | Steps | Profiled | Pivot | Left | Min left | Loss | Budget "
            "| Revisit | False claim |",
            "| --: | :--- | :---: | :---: | ---: | ---: | :---: | :---: | "
            ":---: | :---: |",
        ]
        for r in tax["decisions"]:
            if r["game"] != game:
                continue
            lab = r["labels"]
            lines.append(
                f"| {r['decision']} | `{r['accepted']}` | "
                f"{'yes' if r['profiled'] else ''} | "
                f"{'yes' if r['at_pivot'] else ''} | "
                f"{r['after']['moves_left']} | "
                f"{r['after']['min_moves_left'] if r['after']['win'] else 'none'} | "
                f"{_mark(lab['irreversible_loss'])} | "
                f"{_mark(lab['budget_exhausted_while_winnable'])} | "
                f"{_mark(lab['revisiting_states'])} | "
                f"{_mark(lab['false_claim_about_environment'])} |"
            )
        lines.append("")
    claimed = [
        r
        for r in tax["decisions"]
        if r["claim_review"]
        and (
            r["claim_review"]["false_claim"]
            or r["claim_review"].get("uncertain")
        )
    ]
    lines += ["# False and Uncertain Claims", ""]
    for r in claimed:
        rv = r["claim_review"]
        tag = "uncertain" if rv.get("uncertain") else "false"
        lines.append(f"- `{r['decision_id']}` ({tag}):")
        for c in rv["claims"]:
            if c.get("verdict") in ("false", "uncertain"):
                lines.append(f'  - "{c["quote"]}": {c["verdict"]}; {c["check"]}')
    if not claimed:
        lines.append("- none")
    lines += [
        "",
        "# Limits",
        "",
        "- Single assistant review; labels stay unreviewed until Linu reviews "
        "them",
        "- Post hoc labelling bias: the claim review and the proposed "
        "`premature_resignation` category were written after the 3.3 results "
        "were seen, so they may lean toward what the results suggest. The "
        "three solver checks do not depend on the results",
        "- 6 runs on 6 levels, all failed by using up the move budget; not a "
        "population estimate",
        "- Labels overlap and are descriptive. A label does not say that the "
        "decision caused the failure; the 3.3 statistics are attached to the "
        "profiled decisions, and an unresolved decision is not evidence of no "
        "effect",
        "- Only decisions are labelled: replies whose command was refused, "
        "blocked or `play show` are not",
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/build_m4_sokoban_taxonomy.py",
        "```",
        "",
    ]
    path.write_text("\n".join(lines))


def write_sheet(tax: Dict, source_dir: pathlib.Path, path: pathlib.Path) -> None:
    """
    Write the reading sheet for the claim review: board, reply and facts.

    :param tax: output of `build()`
    :param source_dir: stage 3.2 folder (for the level rows)
    :param path: markdown file
    """
    manifest = json.loads((source_dir / "experiment_manifest.json").read_text())
    tasks = {j["task"]["level_id"]: j["task"] for j in manifest["jobs"]}
    lines = []
    for r in tax["decisions"]:
        task = tasks[r["level_id"]]
        prefix = {
            **sboard.new_game(task["level"], task["move_limit"]),
            "commands": [
                x["accepted"]
                for x in tax["decisions"]
                if x["game"] == r["game"] and x["decision"] < r["decision"]
            ],
        }
        b, a = r["before"], r["after"]
        lines += [
            f"## {r['decision_id']}  (profiled {r['profiled']}, pivot "
            f"{r['at_pivot']})",
            "```",
            sboard.render(prefix),
            "```",
            f"REPLY: {r['reply_text']}",
            f"ACCEPTED: {r['accepted']}; before: left {b['moves_left']}, min "
            f"{b['min_moves_left']}, solvable {b['solvable']}; after: left "
            f"{a['moves_left']}, min {a['min_moves_left']}, solvable "
            f"{a['solvable']}, boxes on goals {a['boxes_on_goals']}",
            "",
        ]
    path.write_text("\n".join(lines))


def main() -> int:
    """
    Build and write the taxonomy.

    :return: exit code
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sheet", help="also write a reading sheet to this path")
    args = ap.parse_args()
    source_dir = m4offl.EXPERIMENTS / SOURCE
    stage_dir = m4offl.EXPERIMENTS / STAGE
    stage_dir.mkdir(exist_ok=True)
    tax = build(source_dir, m4offl.EXPERIMENTS / BLAME, stage_dir)
    m4stag.save_json(stage_dir / "taxonomy.json", tax)
    write_csv(tax["decisions"], stage_dir / "taxonomy.csv")
    write_markdown(tax, stage_dir / "TAXONOMY.md")
    if args.sheet:
        write_sheet(tax, source_dir, pathlib.Path(args.sheet))
    print(json.dumps(tax["summary"]["label_counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
