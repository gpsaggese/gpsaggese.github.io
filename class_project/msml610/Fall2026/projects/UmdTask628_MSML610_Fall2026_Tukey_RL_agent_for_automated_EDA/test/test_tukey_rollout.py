"""
Test the lockstep episode runner of `tukey_rollout.py`.

Import as:

import test.test_tukey_rollout as ttetutro
"""

import logging
import unittest.mock as umock
from typing import List

import numpy as np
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

    def test3(self) -> None:
        """
        Each decision records the value head's output at its state.
        """
        # Prepare inputs.
        torch.manual_seed(1)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        tasks = _tasks(2, budget=5)
        # Run test.
        episodes = troll.run_policy_episodes(
            policy, tasks, greedy=True, generator=torch.Generator()
        )
        # Check outputs.
        for episode in episodes:
            for decision in episode.decisions:
                batch = tpolic.stack_observations(
                    [decision.obs], dtype=policy.dtype
                )
                with torch.no_grad():
                    _, values = policy.tool_log_probs_batch(
                        batch, decision.legal[None]
                    )
                # One state per pass here, several during play (float64).
                self.assertAlmostEqual(
                    decision.value, float(values[0]), places=10
                )

    def test4(self) -> None:
        """
        A task with budget 0 has no decision.
        """
        # Prepare inputs.
        policy = tpolic.TukeyPolicy(hidden=16)
        tasks = _tasks(1, budget=0)
        # Run test.
        episodes = troll.run_policy_episodes(
            policy, tasks, greedy=True, generator=torch.Generator()
        )
        # Check outputs.
        self.assertEqual(episodes[0].decisions, [])

    def test5(self) -> None:
        """
        An episode that spends its budget ends at its last call, without STOP.
        """
        # Prepare inputs.
        policy = tpolic.TukeyPolicy(hidden=16)
        tasks = _tasks(1, budget=2)
        # Run test.
        episodes = troll.run_policy_episodes(
            policy,
            tasks,
            greedy=False,
            generator=torch.Generator().manual_seed(0),
            random_tools=True,
        )
        # Check outputs.
        is_stop = [d.is_stop for d in episodes[0].decisions]
        self.assertEqual(is_stop, [False, False])

    def test6(self) -> None:
        """
        An episode scores graphs with the structural weight `lam` it is given.
        """
        # Prepare inputs.
        policy = tpolic.TukeyPolicy(hidden=16)
        task = _tasks(1, budget=3)[0]
        # The chain 0 -> 1 -> 2 on 4 variables.
        B = np.zeros((4, 4), dtype=int)
        B[0, 1] = B[1, 2] = 1
        env = tenv.TukeyEnv(task.cfg, budget=task.budget)
        env.reset(seed=task.seed)
        # Run test.
        episode_0 = troll.run_policy_episodes(
            policy, [task], greedy=True, generator=torch.Generator(), lam=0.0
        )[0]
        episode_1 = troll.run_policy_episodes(
            policy, [task], greedy=True, generator=torch.Generator(), lam=1.0
        )[0]
        # Check outputs.
        self.assertEqual(episode_0.score_fn(B), env.reward_oracle(lam=0.0)(B))
        self.assertEqual(episode_1.score_fn(B), env.reward_oracle(lam=1.0)(B))
        self.assertNotEqual(episode_0.score_fn(B), episode_1.score_fn(B))


class Test_choose(hunitest.TestCase):
    """
    Test the exploration options of `tukey_rollout._choose()`.
    """

    def test1(self) -> None:
        """
        With `eps_random=1` every legal candidate is drawn, not only the likely.

        The policy puts all its mass on candidate 0; candidate 3 is illegal.
        """
        # Prepare inputs.
        log_probs = torch.log(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 200))
        legal = np.array([[True, True, True, False]] * 200)
        generator = torch.Generator().manual_seed(0)
        # Run test.
        choices = troll._choose(
            log_probs, legal, greedy=False, eps_random=1.0, generator=generator
        )
        # Check outputs.
        self.assertEqual(sorted(set(choices.tolist())), [0, 1, 2])

    def test2(self) -> None:
        """
        Random tools never take STOP (the last candidate) while a call is legal.
        """
        # Prepare inputs.
        log_probs = torch.zeros((200, 4))
        legal = np.ones((200, 4), dtype=bool)
        generator = torch.Generator().manual_seed(0)
        # Run test.
        choices = troll._choose(
            log_probs,
            legal,
            greedy=False,
            eps_random=0.0,
            generator=generator,
            random_tools=True,
        )
        # Check outputs.
        self.assertEqual(sorted(set(choices.tolist())), [0, 1, 2])

    def test3(self) -> None:
        """
        An interior `eps_random` mixes the policy with uniform legal choices.

        With probabilities [0.9, 0.1, 0], candidates 0 and 1 legal and
        `eps_random=0.2`, the sampler gets 0.8 x policy + 0.2 x [0.5, 0.5, 0]
        = [0.82, 0.18, 0].
        """
        # Prepare inputs.
        probs = torch.tensor([[0.9, 0.1, 0.0]], dtype=torch.float64)
        log_probs = torch.log(probs)
        legal = np.array([[True, True, False]])
        seen = []

        def _multinomial(probs: torch.Tensor, n: int, **kwargs) -> torch.Tensor:
            seen.append(probs.clone())
            return torch.zeros((probs.shape[0], n), dtype=torch.long)

        # Run test.
        with umock.patch.object(torch, "multinomial", _multinomial):
            troll._choose(
                log_probs,
                legal,
                greedy=False,
                eps_random=0.2,
                generator=torch.Generator(),
            )
        # Check outputs.
        expected = torch.tensor([[0.82, 0.18, 0.0]], dtype=torch.float64)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.allclose(seen[0], expected, atol=1e-12))


class TestEpisode(hunitest.TestCase):
    """
    Test the call counts of `tukey_rollout.Episode`.
    """

    def test1(self) -> None:
        """
        Decisions call, call, STOP: 2, 1, 0 calls from each; 2 calls in all.
        """
        # Prepare inputs.
        # Decision(obs, legal, action index, value, is STOP).
        decisions = [
            troll.Decision(None, None, 0, 0.0, False),
            troll.Decision(None, None, 1, 0.0, False),
            troll.Decision(None, None, 2, 0.0, True),
        ]
        episode = troll.Episode(
            task=None,
            decisions=decisions,
            env=None,
            final_evidence=None,
            final_obs=None,
            score_fn=None,
        )
        # Run test and check outputs.
        self.assertEqual(episode.calls_from, [2, 1, 0])
        self.assertEqual(episode.n_calls, 2)


class Test_evaluate_policy(hunitest.TestCase):
    """
    Test `tukey_rollout.evaluate_policy()`.
    """

    def test1(self) -> None:
        """
        Lockstep evaluation scores each task as a greedy agent playing it alone.

        The tasks have 4, 5 and 4 variables, so the two 4-variable tasks share
        one batch; with this seed, the first one's greedy graph scores 0.25
        higher than the third one's on the third task.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        tasks = _tasks(3, budget=6)
        # Prepare outputs.
        keys = ("score", "shd_target", "calls_used")
        expected = []
        for task in tasks:
            env = tenv.TukeyEnv(task.cfg, budget=task.budget)
            agent = tpolic.PolicyAgent(policy, greedy=True)
            scores, _ = tscrip.run_episode(env, agent, seed=task.seed)
            expected.append([scores[key] for key in keys])
        # Run test.
        results = troll.evaluate_policy(
            policy, tasks, generator=torch.Generator()
        )
        # Check outputs.
        actual = [[r[key] for key in keys] for r in results]
        self.assertEqual(actual, expected)
