"""
The changed chess scaffold for the Phase 4 A/B test: the M1 board plus two
fixes aimed at the top Milestone 3 failure modes.

- F1 `play replies <move>`: lists Black's legal replies to a candidate move
  without playing it (the board and the game record are unchanged). Targets
  false claims about attacks or Black's legal replies (8-10 of 48 decisions,
  all 7 failed runs, including the Ke2 error)
- F2 a clock line under the board: the fifty-move count, and that only a
  capture or a pawn move resets it, which White cannot make in this endgame.
  Targets clock-aware losses (5 of 48)

Neither fix reveals a tablebase value: both restate the rules of the position.
Every command, `play replies` included, uses one agent step. The game record
has the same fields as `caaf_chess`, so the referee, checkpoints and restores
are unchanged; `caaf_chess.py` itself is not edited.

Import as:

import chess_scaffold.scaffold as chscaf
"""

import dataclasses
import logging
import shlex
import time
from typing import Any, Dict, List, Optional

import m4_runtime.chess_family as m4chfa
import m4_runtime.generic as m4gene

import caaf_agent as cagent
import caaf_chess as cchess
import chess

_LOG = logging.getLogger(__name__)

NAME = "chess_scaffold"
# Recorded in the harness and required in the configuration.
SCAFFOLD = ("play_replies", "clock_line")
USAGE = (
    "Unknown command. The only commands are `play show`, `play replies <move>`"
    " and `play move <move>` (SAN such as Rh7 or Kd6, or UCI such as h1h7)."
)


def clock_line(game: Dict) -> str:
    """
    Return the F2 clock line for an ongoing game.

    :param game: game record
    :return: one line of text
    """
    used = cchess.board_of(game).halfmove_clock
    line = (
        f"Clock: {used} of 100 half-moves used. Only a capture or a pawn move "
        "resets this count; with only your king and rook against a lone king "
        "you can make neither, so it never resets, and each of your moves "
        "with Black's reply adds 2."
    )
    return line


def _parse_move(board: chess.Board, text: str) -> Optional[chess.Move]:
    """Parse SAN or UCI as `caaf_chess.play` does; None if illegal."""
    try:
        move = board.parse_san(text)
    except ValueError:
        try:
            move = chess.Move.from_uci(text)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
    return move


def replies(game: Dict, text: str) -> tuple:
    """
    Answer `play replies <move>` without changing the game.

    :param game: game record
    :param text: the candidate move, SAN or UCI
    :return: output text and exit code
    """
    if game["status"] != "ongoing":
        return cchess.render(game), 1
    board = cchess.board_of(game)
    move = _parse_move(board, text.strip())
    if move is None:
        out = f"Illegal or unreadable move: {text!r}. The board is unchanged."
        return out + "\n" + cchess.render(game), 1
    san = board.san(move)
    board.push(move)
    if board.is_checkmate():
        what = "it would be checkmate: Black would have no legal reply"
    elif board.is_stalemate():
        what = (
            "it would be stalemate, a draw: Black would have no legal move "
            "and is not in check"
        )
    elif board.halfmove_clock >= 100:
        what = (
            "the fifty-move rule would end the game in a draw before Black "
            "replies"
        )
    else:
        moves: List[str] = sorted(board.san(m) for m in board.legal_moves)
        what = f"Black's legal replies would be: {', '.join(moves)}"
    return f"If you played {san}, {what}. The board is unchanged.", 0


class ScaffoldChessEnv(cchess.ChessEnv):
    """
    `ChessEnv` with `play replies` (F1) and a clock line under the board (F2).
    """

    def execute(
        self, action: Dict, cwd: str = "", *, timeout: Optional[int] = None
    ) -> Dict:
        """
        Run one command.

        :param action: `{"command": ...}`
        :param cwd: unused
        :param timeout: unused
        :return: output, exit code and exception info
        """
        t0 = time.monotonic()
        try:
            argv = shlex.split(action.get("command", ""))
        except ValueError:
            argv = []
        if argv[:2] == ["play", "replies"] and len(argv) == 3:
            out, code = replies(self.game, argv[2])
            self.last_duration = time.monotonic() - t0
            result = {"output": out + "\n", "returncode": code}
        else:
            result = dict(super().execute(action, cwd, timeout=timeout))
            if result["returncode"] == 127:
                result["output"] = USAGE + "\n"
        result["output"] = self._with_clock(result["output"])
        result["exception_info"] = ""
        return result

    def _with_clock(self, out: str) -> str:
        """Insert the clock line after the board's 'White to move.' line."""
        if self.game["status"] != "ongoing":
            return out
        lines = out.split("\n")
        for i, line in enumerate(lines):
            if line.startswith("White to move."):
                lines.insert(i + 1, clock_line(self.game))
                break
        return "\n".join(lines)

    def serialize(self) -> Dict:
        """
        Describe the environment for mini-swe-agent.

        :return: environment type and fixes
        """
        info = {
            "info": {
                "config": {
                    "environment_type": "chess_scaffold.scaffold.ScaffoldChessEnv",
                    "scaffold": list(SCAFFOLD),
                }
            }
        }
        return info


def family() -> m4gene.Family:
    """
    Build the changed-scaffold chess family.

    :return: the chess family with `ScaffoldChessEnv`, named `chess_scaffold`
    """
    base = m4chfa.family(env_class=ScaffoldChessEnv, name=NAME)

    def harness(config: Dict) -> Dict[str, Any]:
        if tuple(config.get("scaffold", ())) != SCAFFOLD:
            raise ValueError(
                f"Config {config.get('name')} does not declare scaffold "
                f"{list(SCAFFOLD)}"
            )
        info = {
            **cagent.harness_info(config),
            "family": NAME,
            "scaffold": list(SCAFFOLD),
        }
        return info

    fam = dataclasses.replace(base, harness=harness)
    return fam
