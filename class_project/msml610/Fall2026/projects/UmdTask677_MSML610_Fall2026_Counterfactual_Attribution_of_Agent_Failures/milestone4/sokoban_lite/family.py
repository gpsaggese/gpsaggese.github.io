"""
The Sokoban family for the generic runner.

- Environment: `sokoban.board.SokobanEnv`, rebuilt from the saved `level`,
  `move_limit` and `level_id`
- Step limit: `step_multiplier` (default 1) x the move budget + `extra_steps`;
  every `play move` uses at least one move, so with the default the move budget
  is the only real clock, as White's moves left are in chess
- Referee: `sokoban.tasks.referee()`, exact A* for the position before each
  command; the outcome adds `won`, the pivot command and the solver values
- Harness: commit, dirty flag, configuration name and the sha256 of the M3
  board, solver and task modules

Import as:

import sokoban_lite.family as sokfam
"""

import json
import logging
import subprocess
from typing import Dict

import m4_runtime.offline as m4offl
import m4_runtime.generic as m4gene

import caaf_store as cstore
import sokoban.board as sboard
import sokoban.tasks as stasks

_LOG = logging.getLogger(__name__)

NAME = "sokoban"
# The M3 modules the board and the referee run on.
SOURCES = ("board.py", "solver.py", "tasks.py")


def step_limit(task: Dict, config: Dict) -> int:
    """
    Return the step limit of a new game.

    :param task: task with `move_limit`
    :param config: agent configuration with `extra_steps` and optionally
        `step_multiplier` (default 1)
    :return: absolute step limit
    """
    limit = int(config.get("step_multiplier", 1)) * int(task["move_limit"])
    limit += int(config["extra_steps"])
    return limit


def referee(game: Dict) -> Dict:
    """
    Referee a Sokoban game record.

    :param game: `SokobanEnv.game`
    :return: `won`, `end`, `pivot_command`, `started_winning`, the commands
        and, per position, the moves used and the fewest moves left to solve
        (None if not solvable within the budget left)
    """
    ref = stasks.referee(game)
    out = {
        "won": game["status"] == "solved",
        "end": ref["end"],
        "pivot_command": ref["pivot_command"],
        "started_winning": ref["started_winning"],
        "commands": list(game["commands"]),
        "moves_used": ref["positions"][-1]["moves_used"],
        "min_moves_left": [p["min_moves_left"] for p in ref["positions"]],
    }
    return out


def source_sha256() -> Dict[str, str]:
    """
    Hash the M3 Sokoban modules.

    :return: file name -> sha256
    """
    folder = m4offl.M3_DIR / "sokoban"
    hashes = {n: cstore.sha256((folder / n).read_bytes()) for n in SOURCES}
    return hashes


def harness(config: Dict) -> Dict:
    """
    Return the harness record kept in every checkpoint.

    :param config: agent configuration
    :return: commit, dirty flag, configuration name, family and module hashes
    """

    def git(*args: str) -> str:
        r = subprocess.run(
            ["git", "-C", str(m4offl.PROJECT), *args],
            capture_output=True,
            text=True,
        )
        return r.stdout.strip()

    info = {
        "harness_commit": git("rev-parse", "HEAD") or None,
        "harness_dirty": bool(git("status", "--porcelain", "--", ".")),
        "config_name": config.get("name", ""),
        "family": NAME,
        "sokoban_source_sha256": source_sha256(),
    }
    return info


def new_env(task: Dict) -> sboard.SokobanEnv:
    """
    Build a fresh environment for a task.

    :param task: task with `level`, `move_limit` and `level_id`
    :return: environment
    """
    env = sboard.SokobanEnv(task["level"], task["move_limit"], task["level_id"])
    return env


def env_from_state(state: bytes) -> sboard.SokobanEnv:
    """
    Build the environment a saved state belongs to; `restore()` loads it.

    :param state: saved environment state
    :return: environment at the start of the saved level
    """
    game = json.loads(state)
    env = sboard.SokobanEnv(game["level"], game["move_limit"], game["level_id"])
    return env


def run_info(task: Dict) -> Dict:
    """
    Return the task fields recorded on the run.

    :param task: task record
    :return: level id, optimal length, slack and move budget
    """
    keys = ("level_id", "optimal_moves", "slack_moves", "move_limit")
    info = {k: task.get(k) for k in keys}
    return info


def family() -> m4gene.Family:
    """
    Build the Sokoban family.

    :return: family
    """
    fam = m4gene.Family(
        name=NAME,
        new_env=new_env,
        env_from_state=env_from_state,
        step_limit=step_limit,
        referee=referee,
        harness=harness,
        run_info=run_info,
    )
    return fam
