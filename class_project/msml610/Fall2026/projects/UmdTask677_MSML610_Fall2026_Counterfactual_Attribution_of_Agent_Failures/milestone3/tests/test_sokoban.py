"""Sokoban environment, solver and referee; no network, no model calls."""

from collections import deque
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sokoban.board as sboard  # noqa: E402
import sokoban.solver as ssolver  # noqa: E402
import sokoban.tasks as stasks  # noqa: E402

ONE = ("#####", "#@$.#", "#####")
TWO = (
    "#######",
    "#     #",
    "# $ $ #",
    "#  @  #",
    "# . . #",
    "#######",
)
AROUND = (
    "######",
    "#.   #",
    "# ## #",
    "# $  #",
    "#  @ #",
    "######",
)
SMALL = [ONE, TWO, AROUND]


def brute_force(rows, budget):
    """Plain breadth-first search over (player, boxes): no heuristic, no pruning."""
    level = sboard.parse_level(rows)
    start = (level.start_player, level.start_boxes)
    seen, todo = {start}, deque([(start, 0)])
    while todo:
        (p, bx), g = todo.popleft()
        if bx == level.goals:
            return g
        if g == budget:
            continue
        for d in sboard.DIRS:
            moved = sboard.step(level, p, bx, d)
            if moved and (moved[0], moved[1]) not in seen:
                seen.add((moved[0], moved[1]))
                todo.append(((moved[0], moved[1]), g + 1))
    return None


def solve(rows, budget):
    level = sboard.parse_level(rows)
    return ssolver.min_moves(rows, level.start_player, level.start_boxes, budget)


@pytest.mark.parametrize("rows", SMALL)
def test_solver_is_optimal_and_respects_the_budget(rows):
    optimal = brute_force(rows, 60)
    assert optimal is not None
    assert solve(rows, 60) == optimal
    assert solve(rows, optimal) == optimal
    assert solve(rows, optimal - 1) is None


def test_dead_squares_are_the_cells_no_push_can_rescue():
    dead = sboard.dead_squares(TWO)
    assert {(1, 1), (1, 5), (3, 1), (3, 5), (4, 1), (4, 5)} <= dead
    assert not dead & {(2, 2), (2, 4), (4, 2), (4, 4), (3, 3)}


def test_a_frozen_square_is_detected():
    walls = sboard.parse_level(TWO).walls
    goals = sboard.parse_level(TWO).goals
    assert ssolver.frozen_square(walls, goals, frozenset({(1, 1)}), (1, 1))
    assert not ssolver.frozen_square(walls, goals, frozenset({(2, 2)}), (2, 2))


def test_a_push_is_recorded_in_uppercase_and_solves():
    game = sboard.new_game(list(ONE), 5)
    game, out, code = sboard.play(game, ["play", "move", "r"])
    assert code == 0
    assert game["commands"] == ["R"]
    assert game["status"] == "solved"
    assert sboard.GAME_OVER + " solved" in out


def test_a_blocked_command_leaves_the_board_unchanged():
    game = sboard.new_game(list(TWO), 40)
    after, out, code = sboard.play(game, ["play", "move", "UUU"])
    assert code == 1
    assert after == game
    assert "Step 3 (U) is blocked" in out


def test_unknown_commands_and_steps_are_refused():
    game = sboard.new_game(list(TWO), 40)
    for argv in (["ls"], ["play"], ["play", "move"], ["play", "jump", "U"]):
        assert sboard.play(game, argv)[2] == 127
    after, out, code = sboard.play(game, ["play", "move", "UX"])
    assert (after, code) == (game, 1)
    assert "Unreadable steps" in out


def test_the_game_ends_when_a_box_reaches_a_dead_square():
    game = sboard.new_game(list(TWO), 40)
    # Step between the boxes, then push the left one onto the wall side.
    game, out, _ = sboard.play(game, ["play", "move", "ULRR"])
    assert game["status"] == "box_on_dead_square"
    assert game["commands"] == ["uL"]
    assert "the last 2 steps were not played" in out


def test_the_budget_ends_the_game():
    game = sboard.new_game(list(TWO), 2)
    game, out, _ = sboard.play(game, ["play", "move", "RLR"])
    assert game["status"] == "out_of_moves"
    assert game["commands"] == ["rl"]


def test_show_reports_budget_and_possible_steps():
    out = sboard.play(sboard.new_game(list(TWO), 40), ["play", "show"])[1]
    assert "Moves used: 0 of 40" in out
    assert "Steps possible now: U D L R" in out
    assert "Boxes on goals: 0 of 2" in out


def test_env_state_restores_exactly_and_rejects_a_wrong_hash():
    env = sboard.SokobanEnv(list(TWO), 40, "test#0")
    env.execute({"command": "play move RU"})
    data = env.state()
    other = sboard.SokobanEnv(list(TWO), 40, "test#0")
    other.restore(data, hashlib.sha256(data).hexdigest())
    assert other.game == env.game
    with pytest.raises(RuntimeError):
        other.restore(data, "0" * 64)


def test_referee_finds_the_pivot():
    game = sboard.new_game(list(TWO), 40)
    for cmd in ("D", "U", "UL"):
        game = sboard.play(game, ["play", "move", cmd])[0]
    ref = stasks.referee(game)
    assert ref["started_winning"]
    assert [p["win"] for p in ref["positions"]] == [True, True, True, False]
    assert ref["pivot_command"] == 3
    assert ref["end"] == "box_on_dead_square"
    assert ref["positions"][0]["min_moves_left"] == brute_force(TWO, 60)


def test_boxoban_file_parsing():
    text = "; 0\n" + "\n".join(ONE) + "\n\n; 1\n" + "\n".join(TWO) + "\n"
    levels = stasks.parse_level_file(text, "medium/train/000.txt")
    assert [lid for lid, _ in levels] == [
        "medium/train/000.txt#0",
        "medium/train/000.txt#1",
    ]
    assert levels[1][1] == TWO


def test_start_tasks_are_seeded_and_budgeted():
    levels = [(f"t#{i}", rows) for i, rows in enumerate(SMALL)]
    a = stasks.start_tasks(levels, 2, seed=7, slack_moves=5)
    assert a == stasks.start_tasks(levels, 2, seed=7, slack_moves=5)
    for t in a["tasks"]:
        assert t["optimal_moves"] == brute_force(tuple(t["level"]), 60)
        assert t["move_limit"] == t["optimal_moves"] + 5
