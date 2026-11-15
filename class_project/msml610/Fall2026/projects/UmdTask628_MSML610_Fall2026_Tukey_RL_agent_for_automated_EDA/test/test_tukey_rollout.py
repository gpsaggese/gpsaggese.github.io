"""
Test the lockstep episode runner of `tukey_rollout.py`.

Import as:

import test.test_tukey_rollout as ttetutro
"""

import logging
from typing import List

import torch

import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_policy as tpolic
import tukey_rollout as troll
import tukey_scripted as tscrip
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)


def _tasks(n_tasks: int, *, budget: int = 12) -> List[troll.Task]:
    """
    Build tasks of mixed sizes.

    :param n_tasks: number of tasks
    :param budget: tool budget
    :return: tasks
    """
    tasks = []
    for k in range(n_tasks):
        n_nodes = (4, 5)[k % 2]
        cfg = tenv.GraphConfig(family="mixed", n_nodes=n_nodes, n_edges=n_nodes)
        tasks.append(troll.Task(cfg=cfg, seed=100 + k, budget=budget))
    return tasks


class Test_rollouts(hunitest.TestCase):
    """
    Check the lockstep episode runner.
    """

    def test1(self) -> None:
        """
        Expert episodes in lockstep equal sequential expert play.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        expert = tscrip.ScriptedExpert()
        tasks = _tasks(4, budget=15)
        # Run test.
        episodes = troll.run_expert_episodes(expert, policy, tasks)
        # Check outputs.
        for task, episode in zip(tasks, episodes):
            env = tenv.TukeyEnv(task.cfg, budget=task.budget)
            _, history = tscrip.run_episode(env, expert, seed=task.seed)
            actions, _ = policy.candidates(task.cfg.n_nodes)
            played = [actions[d.action_index] for d in episode.decisions]
            tool_calls = [a for a in played if a.kind != ttools.STOP]
            self.assertEqual(tool_calls, history)

    def test2(self) -> None:
        """
        Policy episodes respect budgets; greedy play is deterministic.
        """
        # Prepare inputs.
        torch.manual_seed(1)
        policy = tpolic.TukeyPolicy(hidden=16)
        tasks = _tasks(6, budget=5)
        generator = torch.Generator().manual_seed(0)
        # Run test.
        greedy1 = troll.run_policy_episodes(
            policy, tasks, greedy=True, generator=generator
        )
        greedy2 = troll.run_policy_episodes(
            policy, tasks, greedy=True, generator=generator
        )
        # Check outputs.
        for episode1, episode2 in zip(greedy1, greedy2):
            self.assertLessEqual(episode1.n_calls, 5)
            self.assertEqual(
                [d.action_index for d in episode1.decisions],
                [d.action_index for d in episode2.decisions],
            )
