"""
Sokoban with at most N steps per `play move` command.

A longer command is refused like a blocked one: the board is unchanged, the
exit code is 1, and the agent's step is used. The cap gives each game more
decisions, closer to chess's one move per command. The game record has the
same fields as `sokoban.board`, so the referee and the solver are unchanged;
the cap lives in the family (its name and harness record), not in the record.

Import as:

import sokoban_lite.capped as sokcap
"""

import json
import logging
import shlex
import time
from typing import Any, Dict, Optional

import m4_runtime.generic as m4gene
import sokoban.board as sboard
import sokoban_lite.family as sokfam

_LOG = logging.getLogger(__name__)


class CappedSokobanEnv(sboard.SokobanEnv):
    """
    `SokobanEnv` that refuses a `play move` with more than `max_steps` steps.
    """

    def __init__(
        self,
        rows: list,
        move_limit: int,
        level_id: str = "",
        *,
        max_steps: int,
    ) -> None:
        """
        Build the environment.

        :param rows: level rows
        :param move_limit: move budget
        :param level_id: level identity
        :param max_steps: most steps one command may contain
        """
        if max_steps < 1:
            raise ValueError("The cap must be at least one step")
        super().__init__(rows, move_limit, level_id)
        self.max_steps = max_steps

    def execute(
        self, action: Dict, cwd: str = "", *, timeout: Optional[int] = None
    ) -> Dict:
        """
        Run one command; refuse an over-long move without touching the board.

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
        over = (
            len(argv) == 3
            and argv[:2] == ["play", "move"]
            and self.game["status"] == "ongoing"
            and len(argv[2].strip()) > self.max_steps
        )
        if not over:
            return super().execute(action, cwd, timeout=timeout)
        steps = argv[2].strip()
        out = (
            f"At most {self.max_steps} steps per command; {steps!r} has "
            f"{len(steps)}. The board is unchanged.\n" + sboard.render(self.game)
        )
        self.last_duration = time.monotonic() - t0
        result = {"output": out + "\n", "returncode": 1, "exception_info": ""}
        return result

    def serialize(self) -> Dict:
        """
        Describe the environment for mini-swe-agent.

        :return: environment type and cap
        """
        info = {
            "info": {
                "config": {
                    "environment_type": "sokoban_lite.capped.CappedSokobanEnv",
                    "max_steps": self.max_steps,
                }
            }
        }
        return info


def family(max_steps: int) -> m4gene.Family:
    """
    Build the capped Sokoban family; its name records the cap.

    :param max_steps: most steps per command
    :return: family named `sokoban_cap<max_steps>`
    """
    name = f"{sokfam.NAME}_cap{max_steps}"

    def new_env(task: Dict) -> CappedSokobanEnv:
        return CappedSokobanEnv(
            task["level"],
            task["move_limit"],
            task["level_id"],
            max_steps=max_steps,
        )

    def env_from_state(state: bytes) -> CappedSokobanEnv:
        game = json.loads(state)
        return CappedSokobanEnv(
            game["level"],
            game["move_limit"],
            game["level_id"],
            max_steps=max_steps,
        )

    def harness(config: Dict) -> Dict[str, Any]:
        if config.get("max_steps_per_command") != max_steps:
            raise ValueError(
                f"Config {config.get('name')} does not declare a cap of {max_steps}"
            )
        info = {
            **sokfam.harness(config),
            "family": name,
            "max_steps_per_command": max_steps,
        }
        return info

    fam = m4gene.Family(
        name=name,
        new_env=new_env,
        env_from_state=env_from_state,
        step_limit=sokfam.step_limit,
        referee=sokfam.referee,
        harness=harness,
        run_info=sokfam.run_info,
    )
    return fam
