"""
Short Sokoban tasks: seeded level selection with a band of optimal lengths.

Same seeded order as `sokoban.tasks.start_tasks()`, plus a minimum optimal
length and a list of level ids to exclude (levels used by an earlier stage).
Each kept level becomes one task per slack value, so the same levels appear at
every slack.

Import as:

import sokoban_lite.tasks as soktas
"""

import logging
import random
import resource
import time
from typing import Dict, Iterable, List, Tuple

import sokoban.board as sboard
import sokoban.solver as ssolver

_LOG = logging.getLogger(__name__)


def short_levels(
    levels: List[Tuple[str, Tuple[str, ...]]],
    n: int,
    seed: int,
    *,
    min_optimal: int,
    max_optimal: int,
    exclude: Iterable[str] = (),
    node_limit: int = 2_000_000,
) -> Dict:
    """
    Draw levels in a seeded order; keep the first `n` in the optimal band.

    :param levels: `(level_id, rows)` from `sokoban.tasks.parse_level_file()`
    :param n: levels to keep
    :param seed: shuffle seed
    :param min_optimal: smallest optimal length kept
    :param max_optimal: largest optimal length kept
    :param exclude: level ids never kept
    :param node_limit: solver node limit
    :return: kept levels with their optimal length, skipped levels with the
        reason, and the solver's time per level
    """
    excluded = set(exclude)
    order = list(range(len(levels)))
    random.Random(seed).shuffle(order)
    kept: List[Dict] = []
    skipped: List[Dict] = []
    seconds: List[float] = []
    for i in order:
        if len(kept) == n:
            break
        level_id, rows = levels[i]
        if level_id in excluded:
            skipped.append({"level_id": level_id, "reason": "excluded"})
            continue
        level = sboard.parse_level(rows)
        t0 = time.monotonic()
        try:
            optimal = ssolver.min_moves(
                rows,
                level.start_player,
                level.start_boxes,
                max_optimal,
                node_limit,
            )
        except ssolver.SearchLimit:
            optimal, reason = None, "search_limit"
        else:
            reason = "optimal_above_max"
        seconds.append(time.monotonic() - t0)
        if optimal is None:
            skipped.append({"level_id": level_id, "reason": reason})
        elif optimal < min_optimal:
            skipped.append({"level_id": level_id, "reason": "optimal_below_min"})
        else:
            kept.append(
                {
                    "level_id": level_id,
                    "level": list(rows),
                    "optimal_moves": optimal,
                }
            )
    out = {
        "seed": seed,
        "min_optimal": min_optimal,
        "max_optimal": max_optimal,
        "levels": kept,
        "skipped": skipped,
        "solver_seconds": {
            "levels_tried": len(seconds),
            "total": round(sum(seconds), 3),
            "max": round(max(seconds, default=0.0), 3),
        },
    }
    return out


def tasks_for_slacks(levels: List[Dict], slacks: List[int]) -> List[Dict]:
    """
    Make one task per level and slack: move budget = optimal + slack.

    :param levels: kept levels from `short_levels()`
    :param slacks: spare moves beyond optimal
    :return: tasks, ordered by slack, then level
    """
    tasks = [
        {
            **lev,
            "slack_moves": slack,
            "move_limit": lev["optimal_moves"] + slack,
        }
        for slack in slacks
        for lev in levels
    ]
    return tasks


def peak_rss_mb() -> float:
    """
    Return this process's peak resident memory.

    :return: megabytes (Linux reports kilobytes)
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return peak
