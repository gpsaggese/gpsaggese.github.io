"""
Test the training losses: batched steps and the terms of the tool-RL loss.

The single-state losses are the ones the gradient checks verify. The batched
steps used for training give their values (behaviour cloning) and their
gradients (behaviour cloning, decoder RLOO, tool REINFORCE). The other parts
of the tool-RL step are checked one by one: the terminal Phi, the value
regression, the entropy bonus and the KL term.

Import as:

import test.test_tukey_rl as ttetutrl
"""

import copy
import dataclasses
import logging
from typing import List

import numpy as np
import torch

import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_policy as tpolic
import tukey_rl as trl
import tukey_rollout as troll
import tukey_scripted as tscrip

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


def _expert_dag(
    expert: tscrip.ScriptedExpert, episode: troll.Episode
) -> np.ndarray:
    """
    Return the expert's emitted DAG at the end of an episode.

    :param expert: scripted expert
    :param episode: expert episode
    :return: DAG adjacency
    """
    n_nodes = episode.task.cfg.n_nodes
    B = np.zeros((n_nodes, n_nodes), dtype=int)
    for parent, child in expert.emit_graph(episode.final_evidence):
        B[parent, child] = 1
    return B


def _grads(policy: tpolic.TukeyPolicy) -> torch.Tensor:
    """
    Flatten the current gradients of the tool tower.

    :param policy: policy
    :return: concatenated gradients
    """
    params = list(policy.tool_encoder.parameters())
    params += list(policy.tool_head.parameters())
    return torch.cat([p.grad.flatten() for p in params])


class Test_batched_losses(hunitest.TestCase):
    """
    Batched training steps equal the single-state losses.
    """

    def test1(self) -> None:
        """
        Batched behaviour cloning equals the per-state losses.
        """
        # Prepare inputs.
        torch.manual_seed(2)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        expert = tscrip.ScriptedExpert()
        episodes = troll.run_expert_episodes(expert, policy, _tasks(4))
        decisions = [d for e in episodes for d in e.decisions]
        # Run test and check outputs.
        loss_batch, _ = trl.accumulate_bc_tool(policy, decisions)
        steps = [
            trl.ExpertStep(d.obs, d.legal, d.action_index) for d in decisions
        ]
        loss_single = float(trl.bc_tool_loss(policy, steps))
        self.assertAlmostEqual(loss_batch, loss_single, places=10)
        finals = [(e.final_obs, _expert_dag(expert, e)) for e in episodes]
        dec_batch = trl.accumulate_bc_decoder(policy, finals)
        dec_single = np.mean(
            [float(trl.bc_decoder_loss(policy, obs, B)) for obs, B in finals]
        )
        self.assertAlmostEqual(dec_batch, dec_single, places=10)

    def test2(self) -> None:
        """
        The batched tool gradient equals `tool_reinforce_loss`'s gradient.
        """
        # Run test and check outputs.
        for shaping in (False, True):
            torch.manual_seed(3)
            policy = tpolic.TukeyPolicy(hidden=16).double()
            generator = torch.Generator().manual_seed(4)
            tasks = _tasks(2, budget=6)
            groups = [
                troll.run_policy_episodes(
                    policy, [task] * 3, greedy=False, generator=generator
                )
                for task in tasks
            ]
            policy.zero_grad()
            trl.accumulate_tool_rl(
                policy,
                policy,
                groups,
                cost=0.01,
                shaping=shaping,
                n_phi_samples=4,
                generator=torch.Generator().manual_seed(5),
                entropy_coef=0.0,
                value_coef=0.0,
            )
            grad_batch = _grads(policy).clone()
            # Reference: per-state log-probabilities and `tool_reinforce_loss`.
            policy.zero_grad()
            episodes = [e for group in groups for e in group]
            phi_final, first = trl.terminal_phi(
                policy,
                episodes,
                n_samples=4,
                generator=torch.Generator().manual_seed(5),
            )
            losses = []
            position = 0
            for group in groups:
                rollouts = []
                for episode in group:
                    log_probs = [
                        policy.tool_log_probs(d.obs, d.legal)[d.action_index]
                        for d in episode.decisions
                    ]
                    rollouts.append(
                        trl.Rollout(
                            log_probs=log_probs,
                            phi=[d.value for d in episode.decisions],
                            phi_final=float(phi_final[position]),
                            sampled_reward=float(first[position]),
                            calls_from=episode.calls_from,
                            n_calls=episode.n_calls,
                        )
                    )
                    position += 1
                losses.append(
                    trl.tool_reinforce_loss(rollouts, cost=0.01, shaping=shaping)
                )
            (sum(losses) / len(losses)).backward()
            grad_single = _grads(policy)
            np.testing.assert_allclose(
                grad_batch.numpy(), grad_single.numpy(), atol=1e-10
            )

    def test3(self) -> None:
        """
        The batched decoder RLOO gradient is the mean of `rloo_loss`'s.

        Both sides draw the same graphs: the same generator seed on the same
        utilities and logits (one batch of three 4-node states).
        """
        # Prepare inputs.
        torch.manual_seed(6)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        cfg = tenv.GraphConfig(family="mixed", n_nodes=4, n_edges=4)
        tasks = [troll.Task(cfg, seed, 6) for seed in (100, 101, 102)]
        episodes = troll.run_policy_episodes(
            policy, tasks, greedy=True, generator=torch.Generator()
        )
        states = [(e.final_obs, e.score_fn) for e in episodes]
        decoder = [policy.decoder_encoder, policy.node_score, policy.edge_score]
        # Run test.
        policy.zero_grad()
        trl.accumulate_decoder_rloo(
            policy,
            states,
            n_samples=4,
            generator=torch.Generator().manual_seed(7),
        )
        grad_batch = torch.cat(
            [p.grad.flatten() for m in decoder for p in m.parameters()]
        )
        # Reference: `rloo_loss` per state on the same samples.
        policy.zero_grad()
        batch = tpolic.stack_observations(
            [obs for obs, _ in states], dtype=policy.dtype
        )
        u, logits = policy.decoder_params_batch(batch)
        orders, B = tpolic.sample_graphs(
            u, logits, 4, torch.Generator().manual_seed(7)
        )
        losses = []
        for k, (_, score_fn) in enumerate(states):
            rewards = torch.as_tensor(
                [score_fn(B[k, m].numpy()) for m in range(4)], dtype=u.dtype
            )
            log_probs = tpolic.order_edge_log_prob(
                u[k], logits[k], orders[k], B[k]
            )
            losses.append(trl.rloo_loss(log_probs, rewards))
        (sum(losses) / len(losses)).backward()
        grad_single = torch.cat(
            [p.grad.flatten() for m in decoder for p in m.parameters()]
        )
        # Check outputs.
        # The two sides add the same float64 terms in another order.
        np.testing.assert_allclose(
            grad_batch.numpy(), grad_single.numpy(), atol=1e-12
        )

    def test4(self) -> None:
        """
        Batched behaviour cloning has the gradient of the per-state loss.

        The decisions have 4 and 5 variables, so the batch has two chunks.
        """
        # Prepare inputs.
        torch.manual_seed(2)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        expert = tscrip.ScriptedExpert()
        episodes = troll.run_expert_episodes(expert, policy, _tasks(4))
        decisions = [d for e in episodes for d in e.decisions]
        steps = [
            trl.ExpertStep(d.obs, d.legal, d.action_index) for d in decisions
        ]
        # Run test.
        policy.zero_grad()
        trl.accumulate_bc_tool(policy, decisions)
        grad_batch = _grads(policy).clone()
        policy.zero_grad()
        trl.bc_tool_loss(policy, steps).backward()
        grad_single = _grads(policy)
        # Check outputs.
        # The two sides add the same float64 terms in another order.
        np.testing.assert_allclose(
            grad_batch.numpy(), grad_single.numpy(), atol=1e-12
        )


class Test_terminal_phi(hunitest.TestCase):
    """
    Test `tukey_rl.terminal_phi()`.
    """

    def test1(self) -> None:
        """
        Phi is the mean score of the M decoder samples; the first is kept too.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16)
        task = _tasks(1, budget=3)[0]
        episode = troll.run_policy_episodes(
            policy, [task], greedy=True, generator=torch.Generator()
        )[0]
        # The four samples score 1, 2, 3 and 6, in sampling order.
        scores = iter([1.0, 2.0, 3.0, 6.0])
        episode = dataclasses.replace(episode, score_fn=lambda B: next(scores))
        # Run test.
        phi, first = trl.terminal_phi(
            policy, [episode], n_samples=4, generator=torch.Generator()
        )
        # Check outputs.
        self.assertEqual((phi.tolist(), first.tolist()), ([3.0], [1.0]))


class Test_accumulate_tool_rl(hunitest.TestCase):
    """
    Test the terms of `tukey_rl.accumulate_tool_rl()` besides REINFORCE.
    """

    def test1(self) -> None:
        """
        The value regression trains the value head, never the tool tower.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        generator = torch.Generator().manual_seed(4)
        groups = [
            troll.run_policy_episodes(
                policy, [task] * 2, greedy=False, generator=generator
            )
            for task in _tasks(2, budget=6)
        ]
        # Run test.
        tool_grads = []
        for value_coef in (0.0, 1.0):
            policy.zero_grad()
            trl.accumulate_tool_rl(
                policy,
                policy,
                groups,
                cost=0.01,
                shaping=True,
                n_phi_samples=2,
                generator=torch.Generator().manual_seed(5),
                value_coef=value_coef,
            )
            tool_grads.append(_grads(policy).clone())
        # Check outputs.
        np.testing.assert_array_equal(
            tool_grads[0].numpy(), tool_grads[1].numpy()
        )
        value_grad = policy.value_head[0].weight.grad
        self.assertGreater(float(value_grad.abs().sum()), 0.0)

    def test2(self) -> None:
        """
        The value target is Phi minus the cost of the calls still to come.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        episodes = troll.run_policy_episodes(
            policy,
            _tasks(2, budget=4),
            greedy=False,
            generator=torch.Generator().manual_seed(4),
        )
        # Every decoder sample scores -0.3, so Phi is -0.3: a target without
        # Phi, or with its sign flipped, gives another loss.
        phi = -0.3
        groups = [
            [dataclasses.replace(e, score_fn=lambda B: phi)] for e in episodes
        ]
        cost = 1.0
        # Prepare outputs.
        squared_errors = [
            (d.value - (phi - cost * calls)) ** 2
            for e in episodes
            for d, calls in zip(e.decisions, e.calls_from)
        ]
        expected = float(np.mean(squared_errors))
        # Run test.
        stats = trl.accumulate_tool_rl(
            policy,
            policy,
            groups,
            cost=cost,
            shaping=True,
            n_phi_samples=2,
            generator=torch.Generator(),
        )
        # Check outputs.
        # `d.value` was computed during play, in batches of other sizes, so
        # the two sides differ by float64 rounding only.
        self.assertAlmostEqual(stats["value_loss"], expected, places=10)

    def test3(self) -> None:
        """
        A gradient step on the entropy bonus alone raises the entropy.

        Random tools spend the whole budget in both rollouts and every graph
        scores 0, so the two returns are equal and the REINFORCE term is 0.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        tasks = _tasks(1, budget=4) * 2
        generator = torch.Generator().manual_seed(4)
        episodes = troll.run_policy_episodes(
            policy, tasks, greedy=False, generator=generator, random_tools=True
        )
        groups = [
            [dataclasses.replace(e, score_fn=lambda B: 0.0) for e in episodes]
        ]
        # The value regression is off: only the entropy bonus has a gradient.
        settings = {"cost": 0.01, "shaping": False, "value_coef": 0.0}
        settings.update({"n_phi_samples": 2, "generator": torch.Generator()})
        # Run test.
        policy.zero_grad()
        before = trl.accumulate_tool_rl(
            policy, policy, groups, entropy_coef=1.0, **settings
        )
        with torch.no_grad():
            for param in policy.parameters():
                if param.grad is not None:
                    param -= 0.1 * param.grad
        after = trl.accumulate_tool_rl(
            policy, policy, groups, entropy_coef=0.0, **settings
        )
        # Check outputs.
        self.assertGreater(after["entropy"], before["entropy"])

    def test4(self) -> None:
        """
        The KL term is 0 against a copy of the policy, positive against another.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        generator = torch.Generator().manual_seed(4)
        groups = [
            troll.run_policy_episodes(
                policy, [task] * 2, greedy=False, generator=generator
            )
            for task in _tasks(2, budget=6)
        ]
        same = copy.deepcopy(policy)
        # Another policy: the tool head's output weights times 3.
        other = copy.deepcopy(policy)
        with torch.no_grad():
            other.tool_head.out.weight.mul_(3.0)
        settings = {"cost": 0.01, "shaping": True, "kl_coef": 1.0}
        settings.update({"n_phi_samples": 2, "generator": torch.Generator()})
        # Run test.
        stats_same = trl.accumulate_tool_rl(
            policy, policy, groups, reference_policy=same, **settings
        )
        stats_other = trl.accumulate_tool_rl(
            policy, policy, groups, reference_policy=other, **settings
        )
        # Check outputs.
        self.assertEqual(stats_same["kl"], 0.0)
        self.assertGreater(stats_other["kl"], 0.0)

    def test5(self) -> None:
        """
        A gradient step on the KL term alone moves the policy toward the
        reference.

        As in `test3`, the REINFORCE term is 0; the entropy bonus and the
        value regression are off, so only the KL term has a gradient. With
        its sign reversed the step would move away from the reference.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        tasks = _tasks(1, budget=4) * 2
        generator = torch.Generator().manual_seed(4)
        episodes = troll.run_policy_episodes(
            policy, tasks, greedy=False, generator=generator, random_tools=True
        )
        groups = [
            [dataclasses.replace(e, score_fn=lambda B: 0.0) for e in episodes]
        ]
        other = copy.deepcopy(policy)
        with torch.no_grad():
            other.tool_head.out.weight.mul_(3.0)
        settings = {"cost": 0.01, "shaping": False, "value_coef": 0.0}
        settings.update({"n_phi_samples": 2, "generator": torch.Generator()})
        settings.update({"reference_policy": other, "kl_coef": 1.0})
        # Run test.
        policy.zero_grad()
        before = trl.accumulate_tool_rl(policy, policy, groups, **settings)
        with torch.no_grad():
            for param in policy.parameters():
                if param.grad is not None:
                    param -= 0.1 * param.grad
        after = trl.accumulate_tool_rl(policy, policy, groups, **settings)
        # Check outputs.
        self.assertGreater(before["kl"], 0.0)
        self.assertLess(after["kl"], before["kl"])


class Test_tool_gradient(hunitest.TestCase):
    """
    The gradient-variance helper returns the training loss's gradient.
    """

    def test1(self) -> None:
        """
        Equal to the REINFORCE part of `accumulate_tool_rl`, per estimator.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        generator = torch.Generator().manual_seed(4)
        groups = [
            troll.run_policy_episodes(
                policy, [task] * 3, greedy=False, generator=generator
            )
            for task in _tasks(2, budget=6)
        ]
        # Run test and check outputs.
        grads = {}
        for shaping in (True, False):
            grads[shaping] = trl.tool_gradient(
                policy,
                groups,
                cost=0.01,
                shaping=shaping,
                n_phi_samples=4,
                generator=torch.Generator().manual_seed(5),
            )
            # The helper leaves no gradient behind.
            self.assertTrue(all(p.grad is None for p in policy.parameters()))
            trl.accumulate_tool_rl(
                policy,
                policy,
                groups,
                cost=0.01,
                shaping=shaping,
                n_phi_samples=4,
                generator=torch.Generator().manual_seed(5),
                entropy_coef=0.0,
                value_coef=0.0,
            )
            np.testing.assert_allclose(
                grads[shaping], _grads(policy).numpy(), atol=1e-12
            )
            policy.zero_grad()
        # Same rollouts, different estimators.
        self.assertGreater(np.abs(grads[True] - grads[False]).max(), 0.0)


class Test_tool_chunk(hunitest.TestCase):
    """
    Check the chunk sizes of tool-head passes.
    """

    def test1(self) -> None:
        """
        Milestone 3 lists keep 256 states; d = 10 with mutual information, 100.
        """
        # Prepare inputs.
        m3 = tpolic.TukeyPolicy(hidden=16)
        m4 = tpolic.TukeyPolicy(hidden=16, toolset="m4")
        # Run test and check outputs.
        self.assertEqual(len(m3.candidates(8)[0]), 857)
        self.assertEqual(tpolic.tool_chunk(m3, 8), 256)
        self.assertEqual(len(m4.candidates(10)[0]), 2181)
        self.assertEqual(tpolic.tool_chunk(m4, 10), 100)
