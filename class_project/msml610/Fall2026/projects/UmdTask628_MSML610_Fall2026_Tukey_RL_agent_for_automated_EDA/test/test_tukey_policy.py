"""
Test the policy: acyclic samples, exact probabilities, equivariance, masks.

Also greedy decoding, the greedy agent, the refusal of a checkpoint with
another feature layout and the download of the demo checkpoint.

Import as:

import test.test_tukey_policy as ttetupol
"""

import hashlib
import http.client
import itertools
import logging
import os
import pathlib
import stat
import unittest.mock as umock
from typing import List, Tuple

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


def _observation(
    n_nodes: int, *, seed: int, n_calls: int = 30
) -> Tuple[tfeat.Observation, ttools.Evidence]:
    """
    Build an observation after random tool calls on a sampled instance.

    :param n_nodes: number of variables
    :param seed: instance and call seed
    :param n_calls: number of random tool calls
    :return: observation and its evidence
    """
    cfg = tenv.GraphConfig(family="mixed", n_nodes=n_nodes, n_edges=n_nodes)
    x = tenv.sample_instance(cfg, seed).d_train.to_numpy()
    evidence = ttools.Evidence(ttools.ToolCache(x), budget=n_calls + 10)
    actions = ttools.enumerate_tool_actions(n_nodes)
    rng = np.random.default_rng(seed)
    for k in rng.choice(
        len(actions), size=min(n_calls, len(actions)), replace=False
    ):
        evidence.record(actions[k])
    return tfeat.featurize(evidence), evidence


def _all_outcomes(n_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    List every (order, edges-along-the-order) outcome of the decoder.

    :param n_nodes: number of variables
    :return: orders (N, d) and graphs (N, d, d)
    """
    orders: List[List[int]] = []
    graphs: List[np.ndarray] = []
    n_pairs = n_nodes * (n_nodes - 1) // 2
    for order in itertools.permutations(range(n_nodes)):
        pairs = [
            (order[a], order[b])
            for a, b in itertools.combinations(range(n_nodes), 2)
        ]
        for bits in itertools.product([0, 1], repeat=n_pairs):
            B = np.zeros((n_nodes, n_nodes), dtype=int)
            for (i, j), bit in zip(pairs, bits):
                B[i, j] = bit
            orders.append(list(order))
            graphs.append(B)
    return torch.as_tensor(orders), torch.as_tensor(np.array(graphs))


class Test_decoder(hunitest.TestCase):
    """
    Check the order-then-edges decoder.
    """

    def test1(self) -> None:
        """
        Every sampled graph and the greedy graph are acyclic.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        obs, _ = _observation(8, seed=1)
        u, logits = policy.decoder_params(obs)
        generator = torch.Generator().manual_seed(0)
        # Run test and check outputs.
        _, B = tpolic.sample_graphs(u, logits, 1000, generator)
        n_cyclic = sum(not tscore.is_dag(B[m].numpy()) for m in range(1000))
        self.assertEqual(n_cyclic, 0)
        self.assertTrue(tscore.is_dag(tpolic.greedy_graph(u, logits)))

    def test2(self) -> None:
        """
        Probabilities of all 48 outcomes for 3 variables sum to 1.
        """
        # Prepare inputs.
        torch.manual_seed(1)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        obs, _ = _observation(3, seed=2, n_calls=5)
        u, logits = policy.decoder_params(obs)
        orders, B = _all_outcomes(3)
        self.assertEqual(orders.shape[0], 48)
        # Run test.
        log_probs = tpolic.order_edge_log_prob(u, logits, orders, B)
        # Check outputs.
        total = float(torch.logsumexp(log_probs, dim=0).exp())
        self.assertAlmostEqual(total, 1.0, places=12)

    def test3(self) -> None:
        """
        Sampling frequencies match the exact probabilities (20,000 draws).

        Utilities and logits are set by hand, far from the near-zero values of
        an untrained policy, so that the 48 outcomes have very different
        probabilities.
        """
        # Prepare inputs.
        u = torch.tensor([2.0, 0.0, -1.5], dtype=torch.float64)
        # Edge i -> j has logit +2 when i < j and -2 when i > j.
        logits = torch.tensor(
            [[0.0, 2.0, 2.0], [-2.0, 0.0, 2.0], [-2.0, -2.0, 0.0]],
            dtype=torch.float64,
        )
        orders, B = _all_outcomes(3)
        exact = tpolic.order_edge_log_prob(u, logits, orders, B).exp()
        generator = torch.Generator().manual_seed(3)
        n_draws = 20_000
        # Run test.
        orders_s, B_s = tpolic.sample_graphs(u, logits, n_draws, generator)
        # Check outputs.
        keys = {
            (tuple(o.tolist()), b.numpy().tobytes()): k
            for k, (o, b) in enumerate(zip(orders, B))
        }
        counts = np.zeros(len(keys))
        for o, b in zip(orders_s, B_s):
            counts[keys[(tuple(o.tolist()), b.numpy().tobytes())]] += 1
        max_error = float(np.abs(counts / n_draws - exact.numpy()).max())
        # The likeliest outcome has probability 0.479, so its frequency has a
        # standard error of sqrt(0.479 * 0.521 / 20,000) = 0.0035, and 0.02 is
        # 5.7 of them. An order term over the wrong nodes, swapped edge terms
        # or a reversed coin in the sampler moves some outcome by about 0.48.
        self.assertLess(max_error, 0.02)

    def test4(self) -> None:
        """
        Relabelling the variables relabels utilities and logits.
        """
        # Prepare inputs.
        torch.manual_seed(3)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        obs, _ = _observation(6, seed=4)
        perm = [2, 5, 0, 1, 4, 3]
        # Run test.
        u, logits = policy.decoder_params(obs)
        u_p, logits_p = policy.decoder_params(
            tfeat.permute_observation(obs, perm)
        )
        # Check outputs.
        np.testing.assert_allclose(u_p.detach(), u.detach()[perm], atol=1e-10)
        np.testing.assert_allclose(
            logits_p.detach(), logits.detach()[perm][:, perm], atol=1e-10
        )

    def test5(self) -> None:
        """
        The topological order respects the edges and prefers larger utilities.
        """
        # Prepare inputs.
        B = np.zeros((4, 4), dtype=int)
        B[2, 0] = 1
        B[2, 1] = 1
        u = np.array([0.0, 5.0, -1.0, 3.0])
        # Run test and check outputs.
        self.assertEqual(tpolic.topological_order(B, u), [3, 2, 1, 0])


class Test_greedy_graph(hunitest.TestCase):
    """
    Test `tukey_policy.greedy_graph()`.
    """

    def test1(self) -> None:
        """
        Order by decreasing utility; keep the edges along it with logit > 0.
        """
        # Prepare inputs.
        # The order is 1 (u = 2), then 0 (u = 0.5), then 2 (u = -1).
        u = torch.tensor([0.5, 2.0, -1.0])
        logits = torch.tensor(
            [[0.0, -1.0, 3.0], [2.0, 0.0, -2.0], [1.0, 1.0, 0.0]]
        )
        # Prepare outputs.
        # Along the order: 1 -> 0 (logit 2), not 1 -> 2 (-2), 0 -> 2 (3).
        expected = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 0]])
        # Run test.
        B = tpolic.greedy_graph(u, logits)
        # Check outputs.
        np.testing.assert_array_equal(B, expected)


class TestPolicyAgent(hunitest.TestCase):
    """
    Test `tukey_policy.PolicyAgent`.
    """

    def test1(self) -> None:
        """
        A greedy agent takes the most likely call and emits the greedy graph.

        With this seed the most likely action is a call, not STOP, and the
        greedy graph has 3 of its 10 possible edges.
        """
        # Prepare inputs.
        torch.manual_seed(25)
        policy = tpolic.TukeyPolicy(hidden=16)
        obs, evidence = _observation(5, seed=7, n_calls=4)
        actions, _ = policy.candidates(5)
        agent = tpolic.PolicyAgent(policy, greedy=True)
        # Prepare outputs.
        legal = tpolic.legal_mask(actions, evidence)
        with torch.no_grad():
            log_probs = policy.tool_log_probs(obs, legal)
            u, logits = policy.decoder_params(obs)
        expected_action = actions[int(torch.argmax(log_probs))]
        B = tpolic.greedy_graph(u, logits)
        expected_edges = [(int(i), int(j)) for i, j in np.argwhere(B == 1)]
        # Run test.
        action = agent.next_action(evidence)
        edges = agent.emit_graph(evidence)
        # Check outputs.
        self.assertEqual(action, expected_action)
        self.assertEqual(edges, expected_edges)


class Test_load_checkpoint(hunitest.TestCase):
    """
    Test `tukey_policy.load_checkpoint()`.
    """

    def test1(self) -> None:
        """
        A checkpoint saved with another feature layout is refused.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8)
        path = os.path.join(self.get_scratch_space(), "other_layout.pt")
        torch.save(
            {
                "state_dict": policy.state_dict(),
                "config": {"hidden": 8},
                "feature_schema": "000000000000",
            },
            path,
        )
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            tpolic.load_checkpoint(path)
        self.assertIn("another feature layout", str(context.exception))

    def test2(self) -> None:
        """
        A half-precision checkpoint loads as float32 with the rounded weights.

        Without a `toolset` entry (a checkpoint from before tool sets existed)
        it loads as a Milestone 3 policy, in evaluation mode.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8)
        half = {
            key: value.half() if value.is_floating_point() else value
            for key, value in policy.state_dict().items()
        }
        path = os.path.join(self.get_scratch_space(), "half.pt")
        torch.save(
            {
                "state_dict": half,
                "config": {"hidden": 8},
                "feature_schema": tfeat.schema_hash("m3"),
            },
            path,
        )
        # Run test.
        loaded, config = tpolic.load_checkpoint(path)
        # Check outputs.
        self.assertEqual(config, {"hidden": 8})
        self.assertEqual(loaded.toolset, "m3")
        self.assertFalse(loaded.training)
        for key, value in loaded.state_dict().items():
            self.assertEqual(value.dtype, torch.float32, key)
            np.testing.assert_array_equal(
                value.numpy(), half[key].float().numpy()
            )


class Test_fetch_checkpoint(hunitest.TestCase):
    """
    Test `tukey_policy.fetch_checkpoint()`.
    """

    _CONTENT = b"tukey demo checkpoint"

    def _source(self) -> Tuple[str, str, str]:
        """
        Write a small source file to download from, and an empty cache.

        :return: destination path, `file://` address of the source and the
            SHA-256 of the source
        """
        scratch = self.get_scratch_space()
        src = os.path.join(scratch, "source.bin")
        with open(src, "wb") as f:
            f.write(self._CONTENT)
        os.makedirs(os.path.join(scratch, "cache"))
        dst = os.path.join(scratch, "cache", "copy.bin")
        sha256 = hashlib.sha256(self._CONTENT).hexdigest()
        return dst, pathlib.Path(src).as_uri(), sha256

    def test1(self) -> None:
        """
        A missing file is downloaded and kept when its SHA-256 matches.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        # Run test.
        act = tpolic.fetch_checkpoint(dst, url, sha256)
        # Check outputs.
        self.assertEqual(act, dst)
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), self._CONTENT)
        self.assertEqual(os.listdir(os.path.dirname(dst)), ["copy.bin"])

    def test2(self) -> None:
        """
        A download with another SHA-256 is refused and leaves no file.
        """
        # Prepare inputs.
        dst, url, _ = self._source()
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            tpolic.fetch_checkpoint(dst, url, "0" * 64)
        self.assertIn("not the expected one", str(context.exception))
        self.assertIn("by hand", str(context.exception))
        self.assertEqual(os.listdir(os.path.dirname(dst)), [])

    def test3(self) -> None:
        """
        A file already there with the right SHA-256 is not downloaded again.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        tpolic.fetch_checkpoint(dst, url, sha256)
        # Run test: an address that cannot be opened would fail a download.
        act = tpolic.fetch_checkpoint(dst, "file:///nonexistent/file", sha256)
        # Check outputs.
        self.assertEqual(act, dst)

    def test4(self) -> None:
        """
        A file already there with another SHA-256 is replaced.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        with open(dst, "wb") as f:
            f.write(b"something else")
        # Run test.
        tpolic.fetch_checkpoint(dst, url, sha256)
        # Check outputs.
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), self._CONTENT)
        self.assertEqual(os.listdir(os.path.dirname(dst)), ["copy.bin"])

    def test5(self) -> None:
        """
        A failed download says what to do and leaves the directory as it was.

        The message also says that the file already there was not accepted.
        """
        # Prepare inputs.
        dst, _, sha256 = self._source()
        with open(dst, "wb") as f:
            f.write(b"something else")
        # Run test and check outputs.
        with self.assertRaises(OSError) as context:
            tpolic.fetch_checkpoint(dst, "file:///nonexistent/file", sha256)
        self.assertIn("by hand", str(context.exception))
        self.assertIn("is not used", str(context.exception))
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), b"something else")
        self.assertEqual(os.listdir(os.path.dirname(dst)), ["copy.bin"])

    def test6(self) -> None:
        """
        The downloaded file has the permissions of any newly written file.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        src = os.path.join(os.path.dirname(os.path.dirname(dst)), "source.bin")
        # Run test.
        tpolic.fetch_checkpoint(dst, url, sha256)
        # Check outputs.
        self.assertEqual(
            stat.S_IMODE(os.stat(dst).st_mode),
            stat.S_IMODE(os.stat(src).st_mode),
        )

    def test7(self) -> None:
        """
        A connection that drops before the end of the file gives the same hint.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        error = http.client.IncompleteRead(b"tukey")
        # Run test and check outputs.
        with umock.patch.object(
            tpolic.urllib.request, "urlopen", side_effect=error
        ):
            with self.assertRaises(OSError) as context:
                tpolic.fetch_checkpoint(dst, url, sha256)
        self.assertIn("by hand", str(context.exception))
        self.assertIn(url, str(context.exception))
        self.assertEqual(os.listdir(os.path.dirname(dst)), [])

    def test8(self) -> None:
        """
        A rename that fails leaves no temporary file behind.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        # Run test and check outputs.
        with umock.patch.object(
            tpolic.os, "replace", side_effect=OSError("refused")
        ):
            with self.assertRaises(OSError):
                tpolic.fetch_checkpoint(dst, url, sha256)
        self.assertEqual(os.listdir(os.path.dirname(dst)), [])

    def test9(self) -> None:
        """
        A destination whose directory is missing is refused, not created.
        """
        # Prepare inputs.
        dst, url, sha256 = self._source()
        missing = os.path.join(os.path.dirname(dst), "missing", "copy.bin")
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            tpolic.fetch_checkpoint(missing, url, sha256)
        self.assertIn("is not a directory", str(context.exception))
        self.assertEqual(os.listdir(os.path.dirname(dst)), [])


class Test_tool_head(hunitest.TestCase):
    """
    Check the masked tool distribution.
    """

    def test1(self) -> None:
        """
        Illegal calls get probability 0; STOP stays legal; budget 0 forces STOP.
        """
        # Prepare inputs.
        torch.manual_seed(4)
        policy = tpolic.TukeyPolicy(hidden=16)
        obs, evidence = _observation(5, seed=5, n_calls=7)
        actions, _ = policy.candidates(5)
        # Run test and check outputs.
        legal = tpolic.legal_mask(actions, evidence)
        log_probs = policy.tool_log_probs(obs, legal)
        self.assertEqual(int(legal.sum()), len(actions) - 7)
        self.assertTrue(
            torch.all(torch.isinf(log_probs[~torch.as_tensor(legal)]))
        )
        self.assertAlmostEqual(float(log_probs.exp().sum()), 1.0, places=5)
        self.assertEqual(actions[-1].kind, ttools.STOP)
        evidence.budget = evidence.calls_used
        legal = tpolic.legal_mask(actions, evidence)
        self.assertEqual(np.flatnonzero(legal).tolist(), [len(actions) - 1])

    def test3(self) -> None:
        """
        The indexed mask equals a full scan, for a list it has not seen before.
        """
        # Prepare inputs.
        _, evidence = _observation(5, seed=5, n_calls=7)
        actions = ttools.enumerate_tool_actions(5) + [ttools.Action(ttools.STOP)]
        # Prepare outputs.
        expected = [
            a.kind == ttools.STOP or a not in evidence.results for a in actions
        ]
        # Run test and check outputs.
        for _ in range(2):
            legal = tpolic.legal_mask(actions, evidence)
            self.assertEqual(legal.tolist(), expected)

    def test2(self) -> None:
        """
        Relabelling the variables relabels the action probabilities.
        """
        # Prepare inputs.
        torch.manual_seed(5)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        obs, _ = _observation(5, seed=6, n_calls=0)
        actions, _ = policy.candidates(5)
        legal = np.ones(len(actions), dtype=bool)
        perm = [3, 0, 4, 1, 2]
        new_index = list(np.argsort(perm))
        # Run test.
        log_probs = policy.tool_log_probs(obs, legal).detach()
        log_probs_p = policy.tool_log_probs(
            tfeat.permute_observation(obs, perm), legal
        ).detach()
        # Check outputs.
        position = {a: k for k, a in enumerate(actions)}
        max_error = 0.0
        for k, action in enumerate(actions):
            args = [new_index[v] for v in action.args]
            if action.kind == ttools.CI_TEST:
                moved = ttools.ci_test_action(args[0], args[1], tuple(args[2:]))
            elif action.kind == ttools.REGRESS:
                moved = ttools.regress_action(args[0], tuple(args[1:]))
            elif action.kind == ttools.LINGAM_DIR:
                moved = ttools.Action(ttools.LINGAM_DIR, tuple(sorted(args)))
            else:
                moved = ttools.Action(action.kind, tuple(args))
            error = abs(float(log_probs[k] - log_probs_p[position[moved]]))
            max_error = max(max_error, error)
        self.assertLess(max_error, 1e-10)


class Test_toolset(hunitest.TestCase):
    """
    Check Milestone 4 policies against the Milestone 3 layout.
    """

    def test1(self) -> None:
        """
        Only the pair-input layers and the type table change shape.
        """
        # Run test.
        m3 = tpolic.TukeyPolicy(hidden=16)
        m4 = tpolic.TukeyPolicy(hidden=16, toolset="m4")
        # Check outputs.
        actions, _ = m4.candidates(5)
        n_mi = sum(a.kind == ttools.MUTUAL_INFO for a in actions)
        self.assertEqual(n_mi, 10)
        m3_shapes = {k: v.shape for k, v in m3.state_dict().items()}
        m4_shapes = {k: v.shape for k, v in m4.state_dict().items()}
        self.assertEqual(set(m3_shapes), set(m4_shapes))
        changed = sorted(k for k in m3_shapes if m3_shapes[k] != m4_shapes[k])
        self.assertEqual(
            changed,
            [
                "decoder_encoder.pair_in.0.weight",
                "tool_encoder.pair_in.0.weight",
                "tool_head.type_embedding.weight",
            ],
        )

    def test2(self) -> None:
        """
        An M4 policy plays M4 episodes, mutual-information calls included.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16, toolset="m4")
        cfg = tenv.GraphConfig(n_nodes=4, n_edges=4, family="linear_exp")
        tasks = [troll.Task(cfg, seed, 40) for seed in range(2)]
        # Run test.
        episodes = troll.run_policy_episodes(
            policy,
            tasks,
            greedy=False,
            generator=torch.Generator().manual_seed(0),
            random_tools=True,
        )
        # Check outputs.
        kinds = {
            action.kind
            for episode in episodes
            for action in episode.final_evidence.history
        }
        self.assertIn(ttools.MUTUAL_INFO, kinds)
        n_pair = len(tfeat.pair_features("m4"))
        self.assertEqual(episodes[0].final_obs.pair.shape[-1], n_pair)


class Test_masked_kinds(hunitest.TestCase):
    """
    Check that a masked tool is never called.
    """

    def test1(self) -> None:
        """
        Random tools with `variance` masked never call it; others still run.
        """
        # Prepare inputs.
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(n_nodes=4, n_edges=4, family="linear_exp")
        tasks = [troll.Task(cfg, seed, 40) for seed in range(2)]
        # Run test.
        episodes = troll.run_policy_episodes(
            policy,
            tasks,
            greedy=False,
            generator=torch.Generator().manual_seed(0),
            random_tools=True,
            masked_kinds=(ttools.VARIANCE,),
        )
        # Check outputs.
        kinds = [
            action.kind
            for episode in episodes
            for action in episode.final_evidence.history
        ]
        self.assertNotIn(ttools.VARIANCE, kinds)
        self.assertIn(ttools.NONGAUSS, kinds)


class Test_chunked_rollout(hunitest.TestCase):
    """
    Check that splitting the tool-head pass into chunks changes no decision.
    """

    def test1(self) -> None:
        """
        Greedy episodes are identical with chunks of 3 states and of 256.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16).double()
        cfg = tenv.GraphConfig(n_nodes=5, n_edges=5, family="linear_exp")
        tasks = [troll.Task(cfg, seed, 15) for seed in range(8)]

        def _play() -> List[List[Tuple[str, Tuple[int, ...]]]]:
            episodes = troll.run_policy_episodes(
                policy,
                tasks,
                greedy=True,
                generator=torch.Generator().manual_seed(0),
            )
            return [
                [(a.kind, a.args) for a in e.final_evidence.history]
                for e in episodes
            ]

        # Run test.
        full = _play()
        original = tpolic._TOOL_CHUNK
        tpolic._TOOL_CHUNK = 3
        try:
            chunked = _play()
        finally:
            tpolic._TOOL_CHUNK = original
        # Check outputs.
        self.assertEqual(chunked, full)
        self.assertGreater(sum(len(h) for h in full), 0)


class Test_keep_states(hunitest.TestCase):
    """
    Check that evaluation episodes drop states but keep identical choices.
    """

    def test1(self) -> None:
        """
        The same greedy choices, with and without stored states.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(n_nodes=5, n_edges=5, family="linear_exp")
        tasks = [troll.Task(cfg, seed, 10) for seed in range(3)]
        # Run test.
        runs = []
        for keep_states in (True, False):
            runs.append(
                troll.run_policy_episodes(
                    policy,
                    tasks,
                    greedy=True,
                    generator=torch.Generator().manual_seed(0),
                    keep_states=keep_states,
                )
            )
        # Check outputs.
        for kept, dropped in zip(*runs):
            self.assertEqual(
                [d.action_index for d in kept.decisions],
                [d.action_index for d in dropped.decisions],
            )
            self.assertIsNotNone(kept.decisions[0].obs)
            self.assertIsNone(dropped.decisions[0].obs)

    def test2(self) -> None:
        """
        Call counts survive dropped states and match the evidence history.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=16)
        cfg = tenv.GraphConfig(n_nodes=5, n_edges=5, family="linear_exp")
        tasks = [troll.Task(cfg, 0, 10), troll.Task(cfg, 1, 3)]
        # Run test.
        runs = []
        for keep_states in (True, False):
            runs.append(
                troll.run_policy_episodes(
                    policy,
                    tasks,
                    greedy=False,
                    generator=torch.Generator().manual_seed(0),
                    keep_states=keep_states,
                )
            )
        # Check outputs.
        for kept, dropped in zip(*runs):
            self.assertEqual(dropped.n_calls, kept.n_calls)
            self.assertEqual(dropped.calls_from, kept.calls_from)
            self.assertEqual(
                dropped.n_calls, len(dropped.final_evidence.history)
            )
