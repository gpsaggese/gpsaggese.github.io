"""
Nothing hidden reaches an agent: the policy's part of this check.

- Rescaling columns leaves the policy's input unchanged unless the agent calls
  `variance` (the only scale channel, kept for the variance-shortcut study)
- Test rows set to NaN change no observation, action or emitted graph
- An instance with another true graph and NaN test rows around the same
  training rows gives the same observation, actions and emitted graph, from
  `reset()` on
- The batched rollout, which training and evaluation use, gives the same
  observations, legal masks and actions for such a pair of instances, and
  never reads the reward while it plays
- (In `test_tukey_env.py`: `info` is whitelisted and the evidence holds only
  the training rows)

Data dependence of a trained policy (shuffled or foreign evidence must change
the emitted graph) is measured on checkpoints by the evaluation code.

Import as:

import test.test_tukey_leaks as ttetulea
"""

import dataclasses
import logging
import unittest.mock as umock

import numpy as np
import torch

import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_rollout as troll
import tukey_scoring as tscore
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)


def _play_greedy(policy: tpolic.TukeyPolicy, env: tenv.TukeyEnv) -> tuple:
    """
    Play a reset environment greedily and decode the greedy graph.

    :param policy: policy
    :param env: environment after `reset()`
    :return: actions taken and emitted adjacency
    """
    agent = tpolic.PolicyAgent(policy, greedy=True)
    evidence = env._evidence
    actions = []
    while evidence.budget_left > 0:
        action = agent.next_action(evidence)
        if action.kind == ttools.STOP:
            break
        actions.append(action)
        evidence, _, _, _, _ = env.step(action)
    edges = agent.emit_graph(evidence)
    B, _ = tscore.edges_to_adjacency(edges, env.cfg.n_nodes)
    return actions, B


class Test_leaks(hunitest.TestCase):
    """
    Check what can reach a policy.
    """

    def test1(self) -> None:
        """
        Rescaled columns give the same features when `variance` is not called.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(family="linear_exp")
        x = tenv.sample_instance(cfg, 31).d_train.to_numpy()
        rng = np.random.default_rng(31)
        scales = np.exp(rng.uniform(np.log(0.1), np.log(10.0), size=6))
        actions = [
            a
            for a in ttools.enumerate_tool_actions(6)
            if a.kind != ttools.VARIANCE
        ]
        picked = [
            actions[k] for k in rng.choice(len(actions), 50, replace=False)
        ]
        # Run test.
        features = []
        for data in (x, x * scales + 3.0):
            evidence = ttools.Evidence(ttools.ToolCache(data), budget=60)
            for action in picked:
                evidence.record(action)
            features.append(tfeat.featurize(evidence))
        # Check outputs.
        for name in ("node", "pair", "glob"):
            np.testing.assert_allclose(
                getattr(features[0], name), getattr(features[1], name), atol=1e-6
            )

    def test2(self) -> None:
        """
        NaN test rows change no action and no emitted graph.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(family="mixed")
        env = tenv.TukeyEnv(cfg, budget=8)
        env.reset(seed=32)
        # Run test.
        actions_1, B_1 = _play_greedy(policy, env)
        env = tenv.TukeyEnv(cfg, budget=8)
        env.reset(seed=32)
        inst = env._instance
        nan_test = inst.d_test * np.nan
        truth = dataclasses.replace(
            inst.truth,
            x_test=inst.truth.x_test * np.nan,
            moments_test=inst.truth.moments_test * np.nan,
        )
        env._instance = dataclasses.replace(inst, d_test=nan_test, truth=truth)
        actions_2, B_2 = _play_greedy(policy, env)
        # Check outputs.
        self.assertEqual(actions_1, actions_2)
        self.assertTrue(np.array_equal(B_1, B_2))

    def test3(self) -> None:
        """
        Another true graph and NaN test rows change nothing, from reset on.

        The second environment gets an instance whose hidden parts (true graph,
        weights, noise, test rows) come from another seed or are NaN; only its
        training rows are those of the first.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(family="mixed")
        inst = tenv.sample_instance(cfg, 32)
        other = tenv.sample_instance(cfg, 33)
        self.assertFalse(np.array_equal(inst.truth.B, other.truth.B))
        hidden_swapped = dataclasses.replace(
            other, d_train=inst.d_train, d_test=other.d_test * np.nan
        )
        # Run test.
        played = []
        for instance in (inst, hidden_swapped):
            env = tenv.TukeyEnv(cfg, budget=8)
            with umock.patch.object(
                tenv, "sample_instance", return_value=instance
            ):
                evidence, _ = env.reset(seed=32)
            obs = tfeat.featurize(evidence)
            played.append((obs, *_play_greedy(policy, env)))
        # Check outputs.
        for name in ("node", "pair", "glob"):
            np.testing.assert_array_equal(
                getattr(played[0][0], name), getattr(played[1][0], name)
            )
        self.assertEqual(played[0][1], played[1][1])
        self.assertTrue(np.array_equal(played[0][2], played[1][2]))

    def test4(self) -> None:
        """
        The batched rollout sees nothing hidden and reads no reward.

        `run_policy_episodes()` is the path training and evaluation use. An
        instance and a second one with the same training rows, another true
        graph and NaN test rows give the same observation, legal mask and
        sampled action at every decision, and the score function the
        episode hands to the trainer is never called while it is played. One
        episode is played here; that episodes played together do not change
        each other is tested in `test_tukey_rollout.py`.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(family="mixed")
        inst = tenv.sample_instance(cfg, 32)
        other = tenv.sample_instance(cfg, 33)
        hidden_swapped = dataclasses.replace(
            other, d_train=inst.d_train, d_test=other.d_test * np.nan
        )

        def _forbidden(B: np.ndarray) -> float:
            _ = B
            raise AssertionError("The reward was read during the rollout")

        # Run test.
        played = []
        for instance in (inst, hidden_swapped):
            with umock.patch.object(
                tenv, "sample_instance", return_value=instance
            ), umock.patch.object(
                tenv.TukeyEnv, "reward_oracle", return_value=_forbidden
            ):
                (episode,) = troll.run_policy_episodes(
                    policy,
                    [troll.Task(cfg, 32, 8)],
                    greedy=False,
                    generator=torch.Generator().manual_seed(5),
                )
            played.append(episode)
        # Check outputs.
        first, second = played
        self.assertGreater(len(first.decisions), 0)
        self.assertEqual(
            [d.action_index for d in first.decisions],
            [d.action_index for d in second.decisions],
        )
        for d_1, d_2 in zip(first.decisions, second.decisions):
            np.testing.assert_array_equal(d_1.legal, d_2.legal)
            for name in ("node", "pair", "glob"):
                np.testing.assert_array_equal(
                    getattr(d_1.obs, name), getattr(d_2.obs, name)
                )
        for name in ("node", "pair", "glob"):
            np.testing.assert_array_equal(
                getattr(first.final_obs, name), getattr(second.final_obs, name)
            )
