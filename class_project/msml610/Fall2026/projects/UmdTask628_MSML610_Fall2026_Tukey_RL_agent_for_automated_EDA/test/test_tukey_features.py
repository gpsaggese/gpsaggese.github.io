"""
Test the feature encoder: equivariance, masks, antisymmetry and values.

The values are checked on tool results set by hand.

Import as:

import test.test_tukey_features as ttetufea
"""

import logging
import math
from typing import Dict, List

import numpy as np

import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_features as tfeat
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)


def _relabel(action: ttools.Action, new_index: List[int]) -> ttools.Action:
    """
    Rewrite an action for relabelled variables.

    :param action: action on the original labels
    :param new_index: `new_index[v]` is the new label of variable v
    :return: the same call on the new labels, canonicalized
    """
    args = [new_index[v] for v in action.args]
    if action.kind == ttools.CI_TEST:
        relabelled = ttools.ci_test_action(args[0], args[1], tuple(args[2:]))
    elif action.kind == ttools.REGRESS:
        relabelled = ttools.regress_action(args[0], tuple(args[1:]))
    elif action.kind == ttools.LINGAM_DIR:
        relabelled = ttools.Action(ttools.LINGAM_DIR, tuple(sorted(args)))
    else:
        relabelled = ttools.Action(action.kind, tuple(args))
    return relabelled


def _evidence(x: np.ndarray, actions: List[ttools.Action]) -> ttools.Evidence:
    """
    Record tool calls on a dataset.

    :param x: training rows
    :param actions: calls to make
    :return: evidence after the calls
    """
    evidence = ttools.Evidence(ttools.ToolCache(x), budget=len(actions) + 5)
    for action in actions:
        evidence.record(action)
    return evidence


def _hand_evidence(
    results: Dict[ttools.Action, Dict[str, float]],
) -> ttools.Evidence:
    """
    Build an evidence on 4 variables whose tool results are set by hand.

    :param results: result of each tool call, with the keys the features read
    :return: evidence holding exactly these results
    """
    x = np.random.default_rng(0).normal(size=(200, 4))
    evidence = ttools.Evidence(ttools.ToolCache(x), budget=10)
    evidence.results.update(results)
    return evidence


class Test_featurize(hunitest.TestCase):
    """
    Check the observation built from evidence.
    """

    def test1(self) -> None:
        """
        Relabelling the variables permutes the features and changes nothing else.
        """
        # Prepare inputs.
        inst = tenv.sample_instance(tenv.GraphConfig(family="linear_exp"), 21)
        x = inst.d_train.to_numpy()
        rng = np.random.default_rng(0)
        all_actions = ttools.enumerate_tool_actions(6)
        picked = rng.choice(len(all_actions), size=60, replace=False)
        actions = [all_actions[k] for k in picked]
        # Run test.
        obs = tfeat.featurize(_evidence(x, actions))
        perm = [3, 0, 5, 1, 4, 2]
        new_index = list(np.argsort(perm))
        x_perm = x[:, perm]
        actions_perm = [_relabel(a, new_index) for a in actions]
        obs_perm = tfeat.featurize(_evidence(x_perm, actions_perm))
        # Check outputs.
        expected = tfeat.permute_observation(obs, perm)
        np.testing.assert_allclose(obs_perm.node, expected.node, atol=1e-6)
        np.testing.assert_allclose(obs_perm.pair, expected.pair, atol=1e-6)
        np.testing.assert_allclose(obs_perm.glob, expected.glob, atol=1e-6)

    def test2(self) -> None:
        """
        Directional pair features are antisymmetric; symmetric ones symmetric.
        """
        # Prepare inputs.
        inst = tenv.sample_instance(tenv.GraphConfig(family="linear_exp"), 22)
        x = inst.d_train.to_numpy()
        actions = [a for a in ttools.enumerate_tool_actions(6)]
        # Run test.
        obs = tfeat.featurize(_evidence(x, actions))
        # Check outputs.
        pair = obs.pair
        for name in ("lingam_dir", "proto_dir"):
            k = tfeat.PAIR_FEATURES.index(name)
            np.testing.assert_allclose(
                pair[:, :, k], -pair[:, :, k].T, atol=1e-6
            )
        for name in ("abs_r", "r", "fisher_z", "ci_mask", "min_abs_pcorr"):
            k = tfeat.PAIR_FEATURES.index(name)
            np.testing.assert_allclose(pair[:, :, k], pair[:, :, k].T, atol=1e-6)
        # With every call made, all coverage fractions are 1 off the diagonal.
        off_diag = ~np.eye(6, dtype=bool)
        for name in (
            "ci_cover_1",
            "ci_cover_2",
            "regress_fwd_mask",
            "lingam_mask",
        ):
            k = tfeat.PAIR_FEATURES.index(name)
            self.assertTrue(np.all(pair[:, :, k][off_diag] == 1.0))

    def test3(self) -> None:
        """
        Unmeasured tools are zero with a zero mask; measured ones set the mask.
        """
        # Prepare inputs.
        inst = tenv.sample_instance(tenv.GraphConfig(family="linear_exp"), 23)
        x = inst.d_train.to_numpy()
        # Run test and check outputs.
        empty = tfeat.featurize(_evidence(x, []))
        tool_columns = [
            k
            for k, name in enumerate(tfeat.PAIR_FEATURES)
            if name not in ("abs_r", "r", "fisher_z", "triad_abs_r")
        ]
        self.assertEqual(
            float(np.abs(empty.pair[:, :, tool_columns]).sum()), 0.0
        )
        action = ttools.Action(ttools.LINGAM_DIR, (1, 4))
        obs = tfeat.featurize(_evidence(x, [action]))
        k_mask = tfeat.PAIR_FEATURES.index("lingam_mask")
        self.assertEqual(
            (
                obs.pair[1, 4, k_mask],
                obs.pair[4, 1, k_mask],
                obs.pair[0, 1, k_mask],
            ),
            (1.0, 1.0, 0.0),
        )

    def test4(self) -> None:
        """
        Feature widths do not depend on the number of variables.
        """
        # Run test.
        lines = []
        for n_nodes in (4, 8, 12):
            cfg = tenv.GraphConfig(
                family="mixed", n_nodes=n_nodes, n_edges=n_nodes
            )
            x = tenv.sample_instance(cfg, 24).d_train.to_numpy()
            obs = tfeat.featurize(_evidence(x, []))
            lines.append(f"{obs.node.shape} {obs.pair.shape} {obs.glob.shape}")
        # Check outputs.
        actual = "\n".join(lines)
        expected = """
        (4, 12) (4, 4, 20) (10,)
        (8, 12) (8, 8, 20) (10,)
        (12, 12) (12, 12, 20) (10,)
        """
        self.assert_equal(actual, expected, dedent=True)

    def test5(self) -> None:
        """
        CI tests of a pair with |pcorr| 0.4 and 0.1 give `min_abs_pcorr` 0.1.

        In either order of the two calls: keeping the last result would give
        0.4 for one of them.
        """
        # Prepare inputs.
        results = {
            ttools.ci_test_action(0, 1, (2,)): {"pcorr": 0.4, "p": 0.5},
            ttools.ci_test_action(0, 1, (2, 3)): {"pcorr": -0.1, "p": 0.5},
        }
        k = tfeat.PAIR_FEATURES.index("min_abs_pcorr")
        for items in (list(results.items()), list(results.items())[::-1]):
            # Run test.
            obs = tfeat.featurize(_hand_evidence(dict(items)))
            # Check outputs.
            # Features are stored as float32.
            self.assertAlmostEqual(float(obs.pair[0, 1, k]), 0.1, places=6)

    def test6(self) -> None:
        """
        P-values 0.02 and 0.2 of a pair: the larger p and its set size count.

        The test given two variables has p = 0.02 and the one given one
        variable p = 0.2; `best_sep_size` is the set size over 2. In either
        order of the two calls.
        """
        # Prepare inputs.
        results = {
            ttools.ci_test_action(0, 1, (2, 3)): {"pcorr": 0.3, "p": 0.02},
            ttools.ci_test_action(0, 1, (2,)): {"pcorr": 0.1, "p": 0.2},
        }
        names = ("indep_p01", "indep_p05", "best_sep_size")
        columns = [tfeat.PAIR_FEATURES.index(name) for name in names]
        for items in (list(results.items()), list(results.items())[::-1]):
            # Run test.
            obs = tfeat.featurize(_hand_evidence(dict(items)))
            # Check outputs.
            actual = [float(obs.pair[0, 1, k]) for k in columns]
            self.assertEqual(actual, [1.0, 1.0, 0.5])

    def test7(self) -> None:
        """
        A CI test given two variables, with none given one, sets `ci_mask`.
        """
        # Prepare inputs.
        evidence = _hand_evidence(
            {ttools.ci_test_action(0, 1, (2, 3)): {"pcorr": 0.1, "p": 0.2}}
        )
        k = tfeat.PAIR_FEATURES.index("ci_mask")
        # Run test.
        obs = tfeat.featurize(evidence)
        # Check outputs.
        self.assertEqual((obs.pair[0, 1, k], obs.pair[1, 0, k]), (1.0, 1.0))

    def test8(self) -> None:
        """
        Residual dependences 0.1 and 0.5 give `proto_dir` 0.4 and -0.4.

        Regressing 1 on 0 leaves a dependence of 0.1 and regressing 0 on 1
        leaves 0.5; the smaller one favours 0 -> 1.
        """
        # Prepare inputs.
        evidence = _hand_evidence(
            {
                ttools.regress_action(1, (0,)): {
                    "r2": 0.3,
                    "t_0": 2.0,
                    "resid_dep": 0.1,
                    "resid_ad": 0.5,
                },
                ttools.regress_action(0, (1,)): {
                    "r2": 0.3,
                    "t_1": 2.0,
                    "resid_dep": 0.5,
                    "resid_ad": 0.5,
                },
            }
        )
        k = tfeat.PAIR_FEATURES.index("proto_dir")
        # Run test.
        obs = tfeat.featurize(evidence)
        # Check outputs.
        # Features are stored as float32.
        self.assertAlmostEqual(float(obs.pair[0, 1, k]), 0.4, places=6)
        self.assertAlmostEqual(float(obs.pair[1, 0, k]), -0.4, places=6)

    def test9(self) -> None:
        """
        Two regressions of variable 2 with R2 0.3 and 0.6: its best R2 is 0.6.

        In either order of the two calls.
        """
        # Prepare inputs.
        result = {"t_0": 2.0, "t_1": 2.0, "resid_dep": 0.1, "resid_ad": 0.5}
        results = {
            ttools.regress_action(2, (0,)): {**result, "r2": 0.3},
            ttools.regress_action(2, (1,)): {**result, "r2": 0.6},
        }
        k = tfeat.NODE_FEATURES.index("best_r2_as_target")
        for items in (list(results.items()), list(results.items())[::-1]):
            # Run test.
            obs = tfeat.featurize(_hand_evidence(dict(items)))
            # Check outputs.
            # Features are stored as float32.
            self.assertAlmostEqual(float(obs.node[2, k]), 0.6, places=6)

    def test10(self) -> None:
        """
        A node tool that measured 0 differs from a node tool that was not run.

        Variable 0 has unit variance (`log_var` 0), no skew or excess kurtosis
        and an R2 of 0 as a target; variable 1 was not measured. Both store
        the value 0, and only the masks tell them apart.
        """
        # Prepare inputs.
        evidence = _hand_evidence(
            {
                ttools.Action(ttools.VARIANCE, (0,)): {"log_var": 0.0},
                ttools.Action(ttools.NONGAUSS, (0,)): {
                    "skew": 0.0,
                    "kurt": 0.0,
                    "jb_p": 1.0,
                },
                ttools.regress_action(0, (1,)): {
                    "r2": 0.0,
                    "t_1": 0.0,
                    "resid_dep": 0.0,
                    "resid_ad": 0.0,
                },
            }
        )
        names = (
            "variance_mask",
            "log_var",
            "nongauss_mask",
            "skew",
            "kurt",
            "regress_target_mask",
            "best_r2_as_target",
        )
        columns = [tfeat.NODE_FEATURES.index(name) for name in names]
        # Run test.
        obs = tfeat.featurize(evidence)
        # Check outputs.
        measured = [float(obs.node[0, k]) for k in columns]
        not_measured = [float(obs.node[1, k]) for k in columns]
        self.assertEqual(measured, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
        self.assertEqual(not_measured, [0.0] * 7)


class Test_signed_log1p(hunitest.TestCase):
    """
    Test `tukey_features._signed_log1p()`.
    """

    def test1(self) -> None:
        """
        A negative statistic keeps its sign: -3 maps to -log(4).
        """
        # Prepare inputs.
        value = -3.0
        # Run test.
        actual = tfeat._signed_log1p(value)
        # Check outputs.
        # `log1p(3)` and `log(4)` may differ in the last bit.
        self.assertAlmostEqual(actual, -math.log(4.0), places=12)


class Test_schema(hunitest.TestCase):
    """
    Check the feature layouts of the two tool sets.
    """

    def test1(self) -> None:
        """
        The Milestone 3 layout is pinned: its checkpoints depend on it.
        """
        # Run test and check outputs.
        self.assertEqual(tfeat.schema_hash("m3"), "f5392fd443cb")
        self.assertNotEqual(tfeat.schema_hash("m4"), tfeat.schema_hash("m3"))

    def test2(self) -> None:
        """
        A mutual-information call fills symmetric pair features (M4 only).
        """
        # Prepare inputs.
        rng = np.random.default_rng(0)
        evidence = ttools.Evidence(
            ttools.ToolCache(rng.normal(size=(500, 4))), budget=3, toolset="m4"
        )
        evidence.record(ttools.Action(ttools.MUTUAL_INFO, (1, 3)))
        # Run test.
        obs = tfeat.featurize(evidence)
        # Check outputs.
        first = len(tfeat.PAIR_FEATURES)
        self.assertEqual(obs.pair.shape, (4, 4, first + 3))
        self.assertEqual(obs.pair[1, 3, first], 1.0)
        self.assertEqual(int(obs.pair[:, :, first].sum()), 2)
        np.testing.assert_array_equal(
            obs.pair[1, 3, first:], obs.pair[3, 1, first:]
        )
