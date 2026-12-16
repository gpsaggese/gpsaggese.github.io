"""
An optimal step string from any Sokoban position, built on the M3 solver.

Used by the mocked model in tests and dry runs only, never by the referee. At
each position it takes the first direction (U, D, L, R) whose successor is
solvable in one move fewer, so every step stays optimal.

Import as:

import sokoban_lite.plan as sokpla
"""

import logging
from typing import Dict, Optional

import sokoban.board as sboard
import sokoban.solver as ssolver

_LOG = logging.getLogger(__name__)


def optimal_plan(game: Dict) -> Optional[str]:
    """
    Return an optimal step string from the game's current position.

    :param game: `SokobanEnv.game`
    :return: steps in U, D, L, R, "" if solved, None if not solvable within the
        moves left
    """
    rows = tuple(game["level"])
    level = sboard.parse_level(rows)
    player, boxes, used = sboard.position(game)
    left = game["move_limit"] - used
    best = ssolver.min_moves(rows, player, boxes, left)
    if best is None:
        return None
    steps = []
    while best > 0:
        for d in "UDLR":
            moved = sboard.step(level, player, boxes, d)
            if moved is None:
                continue
            nxt = ssolver.min_moves(rows, moved[0], moved[1], best - 1)
            if nxt == best - 1:
                player, boxes, best = moved[0], moved[1], nxt
                steps.append(d)
                break
        else:
            raise RuntimeError("No optimal step found: the solver disagrees")
    plan = "".join(steps)
    return plan
