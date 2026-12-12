"""
The chess family for the generic runner: the M1 board, unchanged.

- Environment: `caaf_chess.ChessEnv`, rebuilt from the saved `start_fen`
- Step limit: `step_multiplier` x White's moves left before the fifty-move rule
  + `extra_steps`; with the default multiplier 1 it is
  `caaf_agent.step_limit_for()`
- Referee: `caaf_chess.referee()`; the outcome has the same fields as M1's
- Harness: `caaf_agent.harness_info()`, so checkpoints match M1's byte for
  byte; the tablebase actually used is hashed into the run record

Import as:

import m4_runtime.chess_family as m4chfa
"""

import json
import logging
import pathlib
from typing import Any, Dict

import m4_runtime.offline as m4offl
import m4_runtime.generic as m4gene

import caaf_agent as cagent
import caaf_chess as cchess
import caaf_store as cstore

_LOG = logging.getLogger(__name__)

# Read-only KRvK tablebase (M3 copy of the M1 files).
TABLEBASE_DIR = m4offl.M3_DIR / "inputs" / "tablebases"


def use_tablebase(path: pathlib.Path = TABLEBASE_DIR) -> None:
    """
    Point `caaf_chess` at a tablebase folder (a module setting, not an edit).

    :param path: folder with `KRvK.rtbw` and `KRvK.rtbz`
    """
    path = pathlib.Path(path)
    if pathlib.Path(cchess._TB_DIR) != path:
        cchess._TB_DIR = path
        cchess.tablebase.cache_clear()


def tablebase_sha256() -> Dict[str, str]:
    """
    Hash the tablebase files in use.

    :return: file name -> sha256
    """
    files = sorted(pathlib.Path(cchess._TB_DIR).glob("KRvK.rtb?"))
    hashes = {p.name: cstore.sha256(p.read_bytes()) for p in files}
    return hashes


def step_limit(task: Dict, config: Dict) -> int:
    """
    Return the step limit of a new game.

    :param task: `{"start_fen": ...}`
    :param config: agent configuration with `extra_steps` and optionally
        `step_multiplier` (default 1)
    :return: absolute step limit
    """
    clock = int(task["start_fen"].split()[4])
    moves_left = (100 - clock + 1) // 2
    limit = int(config.get("step_multiplier", 1)) * moves_left
    limit += int(config["extra_steps"])
    return limit


def referee(game: Dict) -> Dict:
    """
    Referee a chess game record.

    :param game: `ChessEnv.game`
    :return: `won`, `moves_san`, `pivot_white_move`, `end`
    """
    ref = cchess.referee(game["start_fen"], game["moves_uci"])
    out = {
        "won": game["status"] == "checkmate",
        "moves_san": list(game["moves_san"]),
        "pivot_white_move": ref["pivot_white_move"],
        "end": ref["end"],
    }
    return out


def family(
    env_class: type = cchess.ChessEnv, name: str = "chess"
) -> m4gene.Family:
    """
    Build the chess family.

    :param env_class: `ChessEnv` or a subclass with the same constructor
    :param name: family name recorded on runs and branches
    :return: family
    """
    use_tablebase()

    def new_env(task: Dict) -> Any:
        return env_class(task["start_fen"])

    def env_from_state(state: bytes) -> Any:
        return env_class(json.loads(state)["start_fen"])

    def run_info(task: Dict) -> Dict:
        return {
            "start_fen": task["start_fen"],
            "tablebase_sha256": tablebase_sha256(),
        }

    fam = m4gene.Family(
        name=name,
        new_env=new_env,
        env_from_state=env_from_state,
        step_limit=step_limit,
        referee=referee,
        harness=cagent.harness_info,
        run_info=run_info,
    )
    return fam
