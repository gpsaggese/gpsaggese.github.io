"""
The Sokoban task: push every box onto a goal within a move budget.

- `SokobanEnv`: the agent's environment. The agent's only commands are
  `play show` and `play move <steps>`, where steps is a string of U, D, L, R
  (case ignored); anything else is refused without running anything. The
  environment is sealed by construction and its whole state is the game
  record, a small JSON document: the level, the move budget and the accepted
  commands.
- A command is atomic: if any step walks into a wall or pushes a box into a
  wall or another box, the board is unchanged. A command that ends the game
  part-way (solved, budget used up, box on a dead square) ignores the rest.
- The game also ends when a box that is not on a goal is pushed onto a dead
  square, a square from which no push sequence can bring it to any goal. Like
  insufficient material in chess, this is a fixed rule of the board, not a
  search.

Moves are recorded in the usual LURD notation: lowercase for a step, uppercase
for a push.

Import as:

import sokoban.board as sboard
"""

from __future__ import annotations

import hashlib
import json
import shlex
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Tuple

# Printed by the board when the game ends; the agent stops on it (as in chess).
GAME_OVER = "GAME OVER:"

DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

_USAGE = (
    "Unknown command. The only commands are `play show` and"
    " `play move <steps>`, where steps is a string of U, D, L, R"
    " (for example `play move RRUL`)."
)


def canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


# #############################################################################
# Level
# #############################################################################


@dataclass(frozen=True)
class Level:
    """The fixed part of a level: walls, floor and goals, cells as (row, col)."""

    rows: Tuple[str, ...]
    walls: FrozenSet[Tuple[int, int]]
    goals: FrozenSet[Tuple[int, int]]
    start_player: Tuple[int, int]
    start_boxes: FrozenSet[Tuple[int, int]]

    @property
    def floor(self) -> FrozenSet[Tuple[int, int]]:
        """Cells the player can reach from the start, ignoring boxes."""
        return _reachable(self.rows, self.walls, self.start_player)


def _reachable(rows, walls, start) -> FrozenSet[Tuple[int, int]]:
    seen, todo = {start}, [start]
    while todo:
        r, c = todo.pop()
        for dr, dc in DIRS.values():
            n = (r + dr, c + dc)
            if n in walls or n in seen:
                continue
            if not (0 <= n[0] < len(rows) and 0 <= n[1] < len(rows[n[0]])):
                raise ValueError("The level must be closed in by walls")
            seen.add(n)
            todo.append(n)
    return frozenset(seen)


@lru_cache(maxsize=None)
def parse_level(rows: Tuple[str, ...]) -> Level:
    """Parse standard Sokoban text: # wall, $ box, . goal, @ player, * and +."""
    walls, goals, boxes, player = set(), set(), set(), []
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch == "#":
                walls.add((r, c))
            if ch in ".*+":
                goals.add((r, c))
            if ch in "$*":
                boxes.add((r, c))
            if ch in "@+":
                player.append((r, c))
            if ch not in "#.*+$@ ":
                raise ValueError(f"Unknown level character {ch!r}")
    if len(player) != 1:
        raise ValueError("A level needs exactly one player")
    if len(boxes) != len(goals) or not boxes:
        raise ValueError("A level needs as many boxes as goals, at least one")
    level = Level(
        tuple(rows),
        frozenset(walls),
        frozenset(goals),
        player[0],
        frozenset(boxes),
    )
    if not (boxes | goals) <= level.floor:
        raise ValueError("Every box and goal must be reachable floor")
    return level


@lru_cache(maxsize=None)
def push_distances(rows: Tuple[str, ...]) -> Dict[Tuple[int, int], int]:
    """
    Fewest pushes to bring a box from each cell to its nearest goal, ignoring
    other boxes. Cells missing from the result are dead squares.

    Computed backwards from the goals: a box reaches x from x - d when the
    player can stand at x - 2d to push it.
    """
    level = parse_level(rows)
    floor = level.floor
    dist = {g: 0 for g in level.goals}
    frontier = list(level.goals)
    while frontier:
        nxt = []
        for r, c in frontier:
            for dr, dc in DIRS.values():
                src, behind = (r - dr, c - dc), (r - 2 * dr, c - 2 * dc)
                if src in floor and behind in floor and src not in dist:
                    dist[src] = dist[(r, c)] + 1
                    nxt.append(src)
        frontier = nxt
    return dist


def dead_squares(rows: Tuple[str, ...]) -> FrozenSet[Tuple[int, int]]:
    return parse_level(rows).floor - frozenset(push_distances(rows))


# #############################################################################
# Game
# #############################################################################


def new_game(rows: List[str], move_limit: int, level_id: str = "") -> Dict:
    parse_level(tuple(rows))
    if move_limit < 1:
        raise ValueError("The move budget must be positive")
    return {
        "level_id": level_id,
        "level": list(rows),
        "move_limit": move_limit,
        "commands": [],
        "status": "ongoing",
    }


def step(level: Level, player, boxes: FrozenSet, d: str):
    """One step; return (player, boxes, letter) or None if blocked."""
    dr, dc = DIRS[d]
    target = (player[0] + dr, player[1] + dc)
    if target in level.walls:
        return None
    if target in boxes:
        beyond = (target[0] + dr, target[1] + dc)
        if beyond in level.walls or beyond in boxes:
            return None
        return target, (boxes - {target}) | {beyond}, d
    return target, boxes, d.lower()


def position(game: Dict) -> Tuple[Tuple[int, int], FrozenSet, int]:
    """Replay the record: player, boxes and moves used."""
    level = parse_level(tuple(game["level"]))
    player, boxes, used = level.start_player, level.start_boxes, 0
    for cmd in game["commands"]:
        for ch in cmd:
            player, boxes, _ = step(level, player, boxes, ch.upper())
            used += 1
    return player, boxes, used


def _status(level: Level, rows, boxes, used: int, limit: int, pushed) -> str:
    if boxes == level.goals:
        return "solved"
    if (
        pushed is not None
        and pushed not in level.goals
        and pushed in dead_squares(rows)
    ):
        return "box_on_dead_square"
    if used >= limit:
        return "out_of_moves"
    return "ongoing"


def render(game: Dict) -> str:
    rows = tuple(game["level"])
    level = parse_level(rows)
    player, boxes, used = position(game)
    lines = [
        "Board (# wall, $ box, . goal, * box on goal, @ you, + you on goal):"
    ]
    for r, line in enumerate(rows):
        out = []
        for c in range(len(line)):
            cell = (r, c)
            if cell in level.walls:
                out.append("#")
            elif cell == player:
                out.append("+" if cell in level.goals else "@")
            elif cell in boxes:
                out.append("*" if cell in level.goals else "$")
            else:
                out.append("." if cell in level.goals else " ")
        lines.append("".join(out).rstrip())
    on_goal = len(boxes & level.goals)
    lines.append(f"Boxes on goals: {on_goal} of {len(level.goals)}.")
    left = game["move_limit"] - used
    if game["status"] == "ongoing":
        lines.append(
            f"Moves used: {used} of {game['move_limit']}. Every box must be on a goal"
            f" within {left} more steps, otherwise the game is lost."
        )
        free = [d for d in "UDLR" if step(level, player, boxes, d) is not None]
        lines.append("Steps possible now: " + " ".join(free))
    else:
        lines.append(f"Moves used: {used} of {game['move_limit']}.")
        lines.append(f"{GAME_OVER} {game['status']}")
    return "\n".join(lines)


def play(game: Dict, argv: List[str]) -> Tuple[Dict, str, int]:
    """
    Run one board command; return the new game, the output and the exit code.

    The game passed in is never modified.
    """
    game = json.loads(json.dumps(game))
    if not argv or argv[0] != "play" or len(argv) < 2:
        return game, _USAGE, 127
    if argv[1] == "show" and len(argv) == 2:
        return game, render(game), 0
    if argv[1] != "move" or len(argv) != 3:
        return game, _USAGE, 127
    if game["status"] != "ongoing":
        return game, render(game), 1
    text = argv[2].strip().upper()
    if not text or any(ch not in DIRS for ch in text):
        out = f"Unreadable steps: {argv[2]!r}. Use only U, D, L, R. The board is unchanged."
        return game, out + "\n" + render(game), 1
    rows = tuple(game["level"])
    level = parse_level(rows)
    player, boxes, used = position(game)
    letters, status = [], "ongoing"
    for k, d in enumerate(text, start=1):
        moved = step(level, player, boxes, d)
        if moved is None:
            out = (
                f"Step {k} ({d}) is blocked by a wall or a box that cannot move."
                " The board is unchanged."
            )
            return game, out + "\n" + render(game), 1
        player, boxes = moved[0], moved[1]
        pushed = (
            (player[0] + DIRS[d][0], player[1] + DIRS[d][1])
            if moved[2].isupper()
            else None
        )
        letters.append(moved[2])
        used += 1
        status = _status(level, rows, boxes, used, game["move_limit"], pushed)
        if status != "ongoing":
            break
    game["commands"].append("".join(letters))
    game["status"] = status
    msg = f"You moved {''.join(letters)} ({len(letters)} steps)."
    if len(letters) < len(text):
        msg += f" The game ended; the last {len(text) - len(letters)} steps were not played."
    return game, msg + "\n" + render(game), 0


# #############################################################################
# SokobanEnv
# #############################################################################


class SokobanEnv:
    """
    mini-swe-agent environment whose only program is the board.

    The same protocol as `caaf_chess.ChessEnv`: `execute`, `get_template_vars`,
    `serialize`, and `state` / `restore` for the environment half of a
    checkpoint.
    """

    def __init__(
        self, rows: List[str], move_limit: int, level_id: str = ""
    ) -> None:
        self.game = new_game(rows, move_limit, level_id)
        self.last_duration = 0.0

    def execute(
        self, action: Dict, cwd: str = "", *, timeout: Optional[int] = None
    ) -> Dict:
        t0 = time.monotonic()
        try:
            argv = shlex.split(action.get("command", ""))
        except ValueError:
            argv = []
        self.game, out, code = play(self.game, argv)
        self.last_duration = time.monotonic() - t0
        return {"output": out + "\n", "returncode": code, "exception_info": ""}

    def get_template_vars(self, **kwargs) -> Dict:
        return dict(kwargs)

    def serialize(self) -> Dict:
        return {
            "info": {"config": {"environment_type": "sokoban.board.SokobanEnv"}}
        }

    def state(self) -> bytes:
        return canonical(self.game)

    def restore(self, data: bytes, expect_hash: str) -> None:
        """Load a saved game and verify it by re-serializing."""
        self.game = json.loads(data)
        got = hashlib.sha256(self.state()).hexdigest()
        if got != expect_hash:
            raise RuntimeError(
                f"restored environment {got} != saved {expect_hash}"
            )
