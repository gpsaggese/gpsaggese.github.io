"""
Sokoban tasks and the referee.

- `parse_level_file`: the Boxoban text format (a "; <index>" line, then the
  level rows).
- `start_tasks`: seeded tasks with a known optimal solution length and a move
  budget of that length plus `slack_moves`, like the chess starts' clock slack.
- `referee`: the value before each command of a game (solvable within the
  steps left, and in how many) and the pivot, the first command after which a
  solvable game is no longer solvable.

Import as:

import sokoban.tasks as stasks
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from sokoban.board import parse_level, position
from sokoban.solver import SearchLimit, min_moves


def parse_level_file(
    text: str, source: str
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Levels of one Boxoban file as (level_id, rows), id = <source>#<index>."""
    levels, index, rows = [], None, []
    for line in text.splitlines() + [";"]:
        if line.startswith(";"):
            if index is not None:
                levels.append((f"{source}#{index}", tuple(r for r in rows if r)))
            index, rows = line[1:].strip(), []
        else:
            rows.append(line.rstrip())
    return levels


def start_tasks(
    levels: List[Tuple[str, Tuple[str, ...]]],
    n: int,
    seed: int,
    slack_moves: int,
    max_optimal: int = 200,
    node_limit: int = 2_000_000,
) -> Dict:
    """
    Draw levels in a seeded order and keep the first `n` the solver resolves.

    Levels the solver cannot resolve within `node_limit`, or whose optimal
    length exceeds `max_optimal`, are skipped and listed, so the selection is
    reproducible and its filter is visible.
    """
    order = list(range(len(levels)))
    random.Random(seed).shuffle(order)
    tasks, skipped = [], []
    for i in order:
        if len(tasks) == n:
            break
        level_id, rows = levels[i]
        level = parse_level(rows)
        try:
            optimal = min_moves(
                rows,
                level.start_player,
                level.start_boxes,
                max_optimal,
                node_limit,
            )
        except SearchLimit:
            skipped.append({"level_id": level_id, "reason": "search_limit"})
            continue
        if optimal is None:
            skipped.append({"level_id": level_id, "reason": "optimal_above_max"})
            continue
        tasks.append(
            {
                "level_id": level_id,
                "level": list(rows),
                "optimal_moves": optimal,
                "slack_moves": slack_moves,
                "move_limit": optimal + slack_moves,
            }
        )
    return {"seed": seed, "tasks": tasks, "skipped": skipped}


def referee(game: Dict, node_limit: int = 2_000_000) -> Dict:
    """Value before the first command and after each command, and the pivot."""
    rows = tuple(game["level"])
    rows_out = []
    for k in range(len(game["commands"]) + 1):
        prefix = {**game, "commands": game["commands"][:k]}
        player, boxes, used = position(prefix)
        left = game["move_limit"] - used
        level = parse_level(rows)
        if boxes == level.goals:
            best = 0
        else:
            best = min_moves(rows, player, boxes, left, node_limit)
        rows_out.append(
            {
                "command": k,
                "moves_used": used,
                "moves_left": left,
                "min_moves_left": best,
                "win": best is not None,
            }
        )
    pivot = None
    for k in range(1, len(rows_out)):
        if rows_out[k - 1]["win"] and not rows_out[k]["win"]:
            pivot = k
            break
    return {
        "positions": rows_out,
        "pivot_command": pivot,
        "started_winning": rows_out[0]["win"],
        "won": game["status"] == "solved",
        "end": game["status"] if game["status"] != "ongoing" else "unfinished",
    }
