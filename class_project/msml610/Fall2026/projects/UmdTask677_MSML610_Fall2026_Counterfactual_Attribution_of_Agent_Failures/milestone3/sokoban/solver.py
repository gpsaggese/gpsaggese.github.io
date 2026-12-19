"""
Exact Sokoban solver: the fewest steps that solve a position, within a budget.

It plays the tablebase's role in chess: the referee asks whether a position is
still solvable within the steps left. The search is A* over (player, boxes)
with unit step cost. The heuristic is the sum, over boxes, of the fewest
pushes to the nearest goal ignoring other boxes; every push is a step and a
step moves at most one box one cell, so it is admissible and consistent, and
the first solved state popped is optimal.

Pruning removes only states that cannot be solved, so the answer stays exact:
- a box off the goals on a dead square (no push sequence reaches a goal)
- a 2x2 block of boxes and walls holding a box off the goals (it never moves)

If the search would expand more than `node_limit` states it raises
`SearchLimit` instead of guessing.

Import as:

import sokoban.solver as ssolver
"""

from __future__ import annotations

import heapq
import itertools
from typing import FrozenSet, Optional, Tuple

from sokoban.board import DIRS, parse_level, push_distances, step

Cell = Tuple[int, int]


class SearchLimit(RuntimeError):
    """The search hit its node limit: no exact answer, so none is given."""


def heuristic(dist, boxes: FrozenSet[Cell]) -> Optional[int]:
    total = 0
    for b in boxes:
        if b not in dist:
            return None
        total += dist[b]
    return total


def frozen_square(walls, goals, boxes: FrozenSet[Cell], box: Cell) -> bool:
    """True if `box` is in a 2x2 block of walls and boxes holding a box off the goals."""
    r, c = box
    for dr, dc in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
        cells = [(r + dr + i, c + dc + j) for i in (0, 1) for j in (0, 1)]
        if all(x in walls or x in boxes for x in cells) and any(
            x in boxes and x not in goals for x in cells
        ):
            return True
    return False


def min_moves(
    rows: Tuple[str, ...],
    player: Cell,
    boxes: FrozenSet[Cell],
    budget: int,
    node_limit: int = 2_000_000,
) -> Optional[int]:
    """Fewest steps to put every box on a goal, or None if more than `budget`."""
    rows = tuple(rows)
    level = parse_level(rows)
    dist = push_distances(rows)
    boxes = frozenset(boxes)
    h0 = heuristic(dist, boxes)
    if h0 is None or h0 > budget:
        return None
    tie = itertools.count()
    best = {(player, boxes): 0}
    heap = [(h0, 0, next(tie), player, boxes)]
    expanded = 0
    while heap:
        _, g, _, p, bx = heapq.heappop(heap)
        if bx == level.goals:
            return g
        if best[(p, bx)] < g:
            continue
        expanded += 1
        if expanded > node_limit:
            raise SearchLimit(f"more than {node_limit} states expanded")
        for d in DIRS:
            moved = step(level, p, bx, d)
            if moved is None:
                continue
            p2, bx2, letter = moved
            if letter.isupper():
                pushed = (p2[0] + DIRS[d][0], p2[1] + DIRS[d][1])
                if pushed not in level.goals and frozen_square(
                    level.walls, level.goals, bx2, pushed
                ):
                    continue
                h2 = heuristic(dist, bx2)
                if h2 is None:
                    continue
            else:
                h2 = heuristic(dist, bx2)
            g2 = g + 1
            if g2 + h2 > budget:
                continue
            key = (p2, bx2)
            if best.get(key, budget + 1) <= g2:
                continue
            best[key] = g2
            heapq.heappush(heap, (g2 + h2, g2, next(tie), p2, bx2))
    return None
