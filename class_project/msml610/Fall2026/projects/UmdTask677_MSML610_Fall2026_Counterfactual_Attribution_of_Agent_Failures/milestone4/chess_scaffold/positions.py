"""
Unseen KRvK start positions for the Phase 4 A/B test.

The same rule as the Milestone 1 tasks (`caaf_m1.py cmd_tasks`): White to move,
`dtz` plies from mate, 8 spare half-moves before the fifty-move rule, drawn by
`caaf_chess.start_positions` per difficulty bin, but with new seeds. Every
position M1's generator drew (5 per bin, seeds 677-681), every FEN in
`data/tasks.json` and every position of the files given as exclusions is
skipped, compared by piece placement.

Import as:

import chess_scaffold.positions as chpos
"""

import json
import logging
import pathlib
from typing import Dict, Iterable, List, Set

import m4_runtime.chess_family as m4chfa
import m4_runtime.offline as m4offl

import caaf_chess as cchess

_LOG = logging.getLogger(__name__)

# The Milestone 1 bins (mate in 2, 3, 4, 6, 8) and slack.
DTZ_BINS = (3, 5, 7, 11, 15)
SLACK_PLIES = 8
M1_SEED_BASE = 677
M1_PER_BIN = 5
M1_TASKS = m4offl.PROJECT / "data" / "tasks.json"


def placement(fen: str) -> str:
    """
    Return the piece placement and side to move of a FEN.

    :param fen: FEN
    :return: first two FEN fields
    """
    return " ".join(fen.split()[:2])


def m1_placements() -> Set[str]:
    """
    Return every placement the Milestone 1 generator drew or stored.

    :return: placements of all M1 positions
    """
    m4chfa.use_tablebase()
    out = set()
    for i, dtz in enumerate(DTZ_BINS):
        for p in cchess.start_positions(
            M1_PER_BIN, seed=M1_SEED_BASE + i, dtz=dtz, slack_plies=SLACK_PLIES
        ):
            out.add(placement(p["fen"]))
    doc = json.loads(M1_TASKS.read_text())
    for row in doc["tasks"] + doc["reserves"]:
        out.add(placement(row["fen"]))
    return out


def file_placements(paths: Iterable[pathlib.Path]) -> Set[str]:
    """
    Return the placements of earlier position files.

    :param paths: files written by `draw()`
    :return: placements
    """
    out = set()
    for path in paths:
        for row in json.loads(pathlib.Path(path).read_text())["positions"]:
            out.add(placement(row["fen"]))
    return out


def draw(
    n_per_bin: int, seed_base: int, prefix: str, exclude: Set[str]
) -> List[Dict]:
    """
    Draw `n_per_bin` unseen positions per bin, seed `seed_base + bin index`.

    `start_positions(n)` is a prefix of `start_positions(n + 1)` for a seed, so
    asking for more and skipping excluded ones keeps the draw deterministic.

    :param n_per_bin: positions to keep per bin
    :param seed_base: seed of the first bin
    :param prefix: id prefix, e.g. `m4a`
    :param exclude: placements never kept
    :return: positions with id, fen, dtz, slack_plies, moves_left
    """
    if seed_base in range(M1_SEED_BASE, M1_SEED_BASE + len(DTZ_BINS)):
        raise ValueError("Seed base collides with Milestone 1's seeds")
    m4chfa.use_tablebase()
    out = []
    for i, dtz in enumerate(DTZ_BINS):
        kept: List[Dict] = []
        ask = n_per_bin
        while len(kept) < n_per_bin:
            ask += len(exclude) + 1
            drawn = cchess.start_positions(
                ask, seed=seed_base + i, dtz=dtz, slack_plies=SLACK_PLIES
            )
            kept = [p for p in drawn if placement(p["fen"]) not in exclude]
        for j, p in enumerate(kept[:n_per_bin]):
            clock = int(p["fen"].split()[4])
            out.append(
                {
                    "id": f"{prefix}-m{(dtz + 1) // 2}-{j + 1}",
                    **p,
                    "seed": seed_base + i,
                    "moves_left": (100 - clock + 1) // 2,
                }
            )
    return out
