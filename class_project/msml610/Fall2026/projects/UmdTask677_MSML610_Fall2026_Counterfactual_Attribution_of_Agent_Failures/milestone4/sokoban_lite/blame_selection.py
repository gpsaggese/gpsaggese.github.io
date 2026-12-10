"""
The stage 3.3 selection rule, frozen in stage 3.2's manifest before any 3.2
outcome: which failed Sokoban games get blame profiles, and at which
decisions.

- Run order is the order of the jobs in stage 3.2's manifest, fixed before the
  run; it does not depend on which worker finished first
- A game is eligible if it completed, was not solved, had no truncated reply
  (a harness limit, not an agent decision), started winnable, and has at least
  `MIN_WINNABLE` winnable decisions
- A decision is a command the board accepted, numbered from 1 as the referee
  numbers them. The winnable decisions are commands 1 to the pivot: those sent
  while the referee's solver still found a win in the moves left, including
  the pivot, the command after which it found none
- The first `N_GAMES` eligible games are profiled. In each, every winnable
  decision if there are at most `MAX_DECISIONS`; otherwise the last
  `MAX_DECISIONS` up to and including the pivot, so the referee's pivot is
  always profiled
- Each selected decision gets `CONTINUATIONS_PER_ARM` continuations in each arm
  of `ARMS`
- With fewer than `MIN_GAMES` eligible games, stage 3.3 does not run unless
  the approver decides otherwise

Import as:

import sokoban_lite.blame_selection as sokbls
"""

import logging
from typing import Dict, List, Optional

_LOG = logging.getLogger(__name__)

N_GAMES = 6
MAX_DECISIONS = 5
MIN_WINNABLE = 2
MIN_GAMES = 4
CONTINUATIONS_PER_ARM = 10
# The fork arms of `m4_runtime.generic.ARMS`.
ARMS = ("keep_original_reply", "redecide_reply")


def winnable_decisions(row: Dict) -> int:
    """
    Return the number of commands sent while the referee still found a win.

    :param row: game row (`pivot_command`, `commands`)
    :return: commands 1 to the pivot; all commands if there is no pivot
    """
    pivot: Optional[int] = row["pivot_command"]
    n = row["commands"] if pivot is None else min(pivot, row["commands"])
    return n


def skip_reason(row: Dict) -> Optional[str]:
    """
    Return why a game is not eligible, or None if it is.

    :param row: game row (`status`, `solved`, `truncated_replies`,
        `started_winning`, `pivot_command`, `commands`)
    :return: reason, or None
    """
    if row["status"] != "completed":
        reason: Optional[str] = "not completed"
    elif row["solved"]:
        reason = "solved"
    elif row["truncated_replies"] > 0:
        reason = "a truncated reply"
    elif not row["started_winning"]:
        reason = "not winnable at the start"
    elif winnable_decisions(row) < MIN_WINNABLE:
        reason = f"fewer than {MIN_WINNABLE} winnable decisions"
    else:
        reason = None
    return reason


def decisions(row: Dict) -> List[int]:
    """
    Return the decisions profiled in an eligible game.

    :param row: eligible game row
    :return: command numbers (1-based), at most `MAX_DECISIONS`, ending at the
        pivot
    """
    last = winnable_decisions(row)
    first = max(1, last - MAX_DECISIONS + 1)
    return list(range(first, last + 1))


def game_rows(results: List[Dict], truncated: Dict[str, int]) -> List[Dict]:
    """
    Build the game rows from a stage's results.

    :param results: `results_live.json`
    :param truncated: job id -> replies at the token limit with no command
    :return: one row per game
    """
    rows = []
    for r in results:
        out = r.get("outcome") or {}
        rows.append(
            {
                "job_id": r["job_id"],
                "branch_id": r.get("branch_id"),
                "status": r["status"],
                "solved": bool(out.get("won")),
                "truncated_replies": truncated.get(r["job_id"], 0),
                "started_winning": bool(out.get("started_winning")),
                "pivot_command": out.get("pivot_command"),
                "commands": len(out.get("commands", [])),
            }
        )
    return rows


def select(rows: List[Dict], order: List[str]) -> Dict:
    """
    Apply the rule.

    :param rows: game rows (`game_rows()`)
    :param order: job ids in the stage manifest's order
    :return: the selected games and decisions, the skipped games and why, the
        number of continuations, and whether stage 3.3 may run
    """
    by_id = {row["job_id"]: row for row in rows}
    selected, skipped = [], []
    eligible = 0
    for job_id in order:
        row = by_id.get(job_id)
        reason = "not recorded" if row is None else skip_reason(row)
        if reason is not None:
            skipped.append({"job_id": job_id, "reason": reason})
            continue
        eligible += 1
        if len(selected) < N_GAMES:
            selected.append(
                {
                    "job_id": job_id,
                    "branch_id": row["branch_id"],
                    "pivot_command": row["pivot_command"],
                    "winnable_decisions": winnable_decisions(row),
                    "decisions": decisions(row),
                }
            )
    n_decisions = sum(len(g["decisions"]) for g in selected)
    out = {
        "eligible_games": eligible,
        "selected": selected,
        "decisions": n_decisions,
        "continuations": n_decisions * len(ARMS) * CONTINUATIONS_PER_ARM,
        "runs": eligible >= MIN_GAMES,
        "skipped": [s for s in skipped if s["reason"] != "solved"],
    }
    return out
