"""
Test the Milestone 3 criteria and the confirmatory evaluation's safeguards.

Also the statistics the criteria use, the evaluation of a policy on a set
and the inputs the actions refuse.

Import as:

import test.test_tukey_eval as ttetueva
"""

import dataclasses
import hashlib
import json
import logging
import os
import unittest.mock as umock
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import helpers.hunit_test as hunitest
import tukey_eval as teval
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_results as tresul
import tukey_rollout as troll
import tukey_sets as tsets
import tukey_train as ttrain

_LOG = logging.getLogger(__name__)


def _write_runs(
    root: str, score_shift: List[float], shd_shift: List[float]
) -> List[str]:
    """
    Write one `final_eval.json` and `config.json` per seed, shifted from a
    reference; the run of entry k has training seed k.

    :param root: scratch directory
    :param score_shift: per-seed score improvement over the reference
    :param shd_shift: per-seed SHD change against the reference
    :return: run directories
    """
    seeds = list(range(100, 120))
    reference = {
        "method": "proto_scripted",
        "seeds": seeds,
        "score": [-0.5] * 20,
        "shd_target": [6] * 20,
        "calls": [50] * 20,
    }
    with open(os.path.join(root, "reference.json"), "w") as file:
        json.dump(reference, file)
    run_dirs = []
    for k, (d_score, d_shd) in enumerate(zip(score_shift, shd_shift)):
        run_dir = os.path.join(root, f"s{k}")
        os.makedirs(run_dir, exist_ok=True)
        final = {
            "seeds": seeds,
            "score": [-0.5 + d_score] * 20,
            "shd_target": [6 + d_shd] * 20,
            "calls": [50] * 20,
        }
        with open(os.path.join(run_dir, "final_eval.json"), "w") as file:
            json.dump(final, file)
        with open(os.path.join(run_dir, "config.json"), "w") as file:
            json.dump({"seed": k}, file)
        run_dirs.append(run_dir)
    return run_dirs


class Test_m3_dev(hunitest.TestCase):
    """
    Check the criterion's decision on clear cases.
    """

    def _assert_refused(
        self, root: str, run_dirs: List[str], reason: str
    ) -> None:
        """
        Apply the criterion to `run_dirs` and expect a refusal.

        :param root: scratch directory holding `reference.json`
        :param run_dirs: run directories
        :param reason: text the refusal message must contain
        """
        with self.assertRaises(AssertionError) as context:
            teval._m3_dev(
                run_dirs,
                os.path.join(root, "reference.json"),
                os.path.join(root, "out.json"),
            )
        self.assertIn(reason, str(context.exception))

    def test1(self) -> None:
        """
        Every seed better on both metrics: criterion met.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 5, [-1] * 5)
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertTrue(report["criterion_met"])
        self.assertEqual(report["seeds_favourable_on_both"], 5)
        self.assertAlmostEqual(report["score_diff"], 0.1, places=12)

    def test2(self) -> None:
        """
        Two seeds worse: criterion not met even with a positive mean.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(
            root, [0.3, 0.3, 0.3, -0.05, -0.05], [-2, -2, -2, 1, 1]
        )
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertGreater(report["score_diff"], 0)
        self.assertEqual(report["seeds_favourable_on_both"], 3)
        self.assertFalse(report["criterion_met"])

    def test3(self) -> None:
        """
        The seeds-then-graphs bootstrap of a constant matrix is degenerate.
        """
        # Prepare inputs.
        diff = np.full((5, 20), 0.2)
        # Run test.
        low, high = teval._seed_graph_bootstrap(diff, n_boot=200)
        # Check outputs.
        self.assertAlmostEqual(low, 0.2, places=12)
        self.assertAlmostEqual(high, 0.2, places=12)

    def test4(self) -> None:
        """
        An empty list of run directories is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        _write_runs(root, [0.1], [-1])
        # Run test and check outputs.
        self._assert_refused(root, [], "at least one run directory")

    def test5(self) -> None:
        """
        A run directory listed twice is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 4, [-1] * 4)
        # The first directory again, written with a trailing slash.
        run_dirs.append(run_dirs[0] + "/")
        # Run test and check outputs.
        self._assert_refused(root, run_dirs, "run directory is listed twice")

    def test6(self) -> None:
        """
        A run directory without `final_eval.json` is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 5, [-1] * 5)
        os.remove(os.path.join(run_dirs[2], "final_eval.json"))
        # Run test and check outputs.
        self._assert_refused(root, run_dirs, "no final evaluation")

    def test7(self) -> None:
        """
        Both intervals exclude 0 but only 3 seeds are favourable: not met.

        Seed 3 is better on the score but worse on SHD, and seed 4 the other
        way round.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(
            root, [0.3, 0.3, 0.3, 0.3, -0.01], [-2, -2, -2, 0.5, -2]
        )
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertGreater(report["score_diff_ci"][0], 0)
        self.assertLess(report["shd_diff_ci"][1], 0)
        self.assertEqual(report["seeds_favourable_on_both"], 3)
        self.assertFalse(report["criterion_met"])

    def test8(self) -> None:
        """
        An SHD interval from below 0 to above 0 fails the criterion.

        Four seeds lower the SHD by 1 and one raises it by 4; the score and
        the four favourable seeds pass, so only the interval's upper bound
        decides.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 5, [-1, -1, -1, -1, 4])
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertGreater(report["score_diff_ci"][0], 0)
        self.assertEqual(report["seeds_favourable_on_both"], 4)
        self.assertLess(report["shd_diff_ci"][0], 0)
        self.assertGreater(report["shd_diff_ci"][1], 0)
        self.assertFalse(report["criterion_met"])

    def test9(self) -> None:
        """
        A run evaluated on other graphs than the reference is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 5, [-1] * 5)
        final_path = os.path.join(run_dirs[1], "final_eval.json")
        with open(final_path) as file:
            final = json.load(file)
        final["seeds"] = list(range(200, 220))
        with open(final_path, "w") as file:
            json.dump(final, file)
        # Run test and check outputs.
        self._assert_refused(
            root, run_dirs, "must be evaluated on the reference's graphs"
        )

    def test10(self) -> None:
        """
        A symbolic link to a listed run directory is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.1] * 4, [-1] * 4)
        alias = os.path.join(root, "link_to_s0")
        os.symlink(run_dirs[0], alias)
        run_dirs.append(alias)
        # Run test and check outputs.
        self._assert_refused(root, run_dirs, "run directory is listed twice")

    def test11(self) -> None:
        """
        Two run directories of the same training seed are refused.

        Four copies of one favourable seed would otherwise meet the criterion.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.3] * 4, [-1] * 4)
        for run_dir in run_dirs:
            with open(os.path.join(run_dir, "config.json"), "w") as file:
                json.dump({"seed": 0}, file)
        # Run test and check outputs.
        self._assert_refused(root, run_dirs, "training seed is listed twice")

    def test12(self) -> None:
        """
        An evaluation of a saved policy is identified by its checkpoint's run.

        `policy_on_set` writes `final_eval.json` with the checkpoint, relative
        to its source snapshot; the training config is next to the checkpoint.
        Seeds 0-3 plus an evaluation of seed 4 pass; an evaluation of seed 0
        repeats a seed.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.3] * 5, [-1] * 5)
        os.remove(os.path.join(run_dirs[4], "config.json"))
        for k in (0, 4):
            eval_dir = os.path.join(root, f"eval_s{k}", "src", "out")
            os.makedirs(eval_dir)
            with open(os.path.join(run_dirs[k], "final_eval.json")) as file:
                final = json.load(file)
            final["checkpoint"] = f"../../train_s{k}/src/out/policy_after_D.pt"
            with open(os.path.join(eval_dir, "final_eval.json"), "w") as file:
                json.dump(final, file)
            train_dir = os.path.join(root, f"train_s{k}", "src", "out")
            os.makedirs(train_dir)
            with open(os.path.join(train_dir, "config.json"), "w") as file:
                json.dump({"seed": k}, file)
        eval_s0 = os.path.join(root, "eval_s0", "src", "out")
        eval_s4 = os.path.join(root, "eval_s4", "src", "out")
        # Run test.
        report = teval._m3_dev(
            run_dirs[:4] + [eval_s4],
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertEqual(report["n_seeds"], 5)
        self._assert_refused(
            root, run_dirs[:4] + [eval_s0], "training seed is listed twice"
        )

    def test13(self) -> None:
        """
        A score interval from below 0 to above 0 fails the criterion.

        Four seeds raise the score by 0.3 and one lowers it by 0.9, so the
        mean gain is positive; the SHD and the four favourable seeds pass, so
        only the score interval's lower bound decides.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.3, 0.3, 0.3, 0.3, -0.9], [-1] * 5)
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertGreater(report["score_diff"], 0)
        self.assertLess(report["score_diff_ci"][0], 0)
        self.assertGreater(report["score_diff_ci"][1], 0)
        self.assertLess(report["shd_diff_ci"][1], 0)
        self.assertEqual(report["seeds_favourable_on_both"], 4)
        self.assertFalse(report["criterion_met"])

    def test14(self) -> None:
        """
        Exactly 4 favourable seeds with both intervals clear of 0: met.

        The fifth seed lowers the SHD like the others but leaves the score
        unchanged, so it is not favourable on both.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        run_dirs = _write_runs(root, [0.3, 0.3, 0.3, 0.3, 0.0], [-2] * 5)
        # Run test.
        report = teval._m3_dev(
            run_dirs,
            os.path.join(root, "reference.json"),
            os.path.join(root, "out.json"),
        )
        # Check outputs.
        self.assertGreater(report["score_diff_ci"][0], 0)
        self.assertLess(report["shd_diff_ci"][1], 0)
        self.assertEqual(report["seeds_favourable_on_both"], 4)
        self.assertTrue(report["criterion_met"])


class Test_seed_graph_bootstrap(hunitest.TestCase):
    """
    Test `tukey_eval._seed_graph_bootstrap()`.
    """

    def test1(self) -> None:
        """
        A 2-seed, 3-graph matrix gives the interval the code printed.

        The values were printed by the code when this test was written (200
        resamples from seed 0); not resampling the graphs prints (1.0, 4.0),
        and a 90% interval (0.666667, 6.333333).
        """
        # Prepare inputs.
        diff = np.array([[0.0, 1.0, 2.0], [1.0, 3.0, 8.0]])
        # Run test.
        low, high = teval._seed_graph_bootstrap(diff, n_boot=200)
        # Check outputs.
        self.assertEqual((round(low, 6), round(high, 6)), (0.495833, 6.333333))


class Test_mean_over_seeds(hunitest.TestCase):
    """
    Test `tukey_eval._mean_over_seeds()`.
    """

    def test1(self) -> None:
        """
        Two seeds' results on the same two graphs are averaged graph by graph.
        """
        # Prepare inputs.
        results = [
            {
                "seeds": [7, 8],
                "score": [0.0, 1.0],
                "shd_target": [2, 4],
                "calls": [10, 20],
            },
            {
                "seeds": [7, 8],
                "score": [1.0, 3.0],
                "shd_target": [4, 4],
                "calls": [20, 40],
            },
        ]
        # Prepare outputs.
        expected = {
            "seeds": [7, 8],
            "score": [0.5, 2.0],
            "shd_target": [3.0, 4.0],
            "calls": [15.0, 30.0],
        }
        # Run test.
        mean = teval._mean_over_seeds(results)
        # Check outputs.
        self.assertEqual(mean, expected)


class Test_comparator(hunitest.TestCase):
    """
    Test `tukey_eval._comparator()` with `tukey_eval._compare_seeds()`.
    """

    @staticmethod
    def _results(scores: List[float]) -> List[Dict[str, Any]]:
        """
        Build per-seed results with one score per seed on 30 graphs.

        :param scores: score of each seed on every graph
        :return: per-seed results
        """
        results = [
            {
                "seeds": list(range(30)),
                "score": [score] * 30,
                "shd_target": [5] * 30,
                "calls": [10] * 30,
            }
            for score in scores
        ]
        return results

    def test1(self) -> None:
        """
        A trained comparator's seed spread widens the interval.

        The policy scores -0.4 everywhere; the comparator's five seeds score
        -0.8 to 0.0. Paired seed by seed, the interval covers about +-0.24;
        averaged first, it has zero width.
        """
        # Prepare inputs.
        policy = self._results([-0.4] * 5)
        comparator = self._results([-0.8, -0.6, -0.4, -0.2, 0.0])
        averaged = teval._mean_over_seeds(comparator)
        averaged["method"] = "bc_only"
        # Run test.
        paired = teval._compare_seeds(
            policy, teval._comparator("bc_only", comparator)
        )
        fixed = teval._compare_seeds(policy, averaged)
        # Check outputs.
        low, high = paired["score_diff_ci"]
        self.assertLess(low, -0.1)
        self.assertGreater(high, 0.1)
        self.assertAlmostEqual(paired["score_diff"], 0.0, places=12)
        self.assertEqual(
            [round(d, 12) for d in paired["per_seed_score_diff"]],
            [0.4, 0.2, 0.0, -0.2, -0.4],
        )
        low, high = fixed["score_diff_ci"]
        self.assertLess(high - low, 1e-12)

    def test2(self) -> None:
        """
        A method with one result is shared by every seed.
        """
        # Prepare inputs.
        policy = self._results([-0.4, -0.2])
        method = self._results([-0.5])
        # Run test.
        report = teval._compare_seeds(policy, teval._comparator("pc", method))
        # Check outputs.
        self.assertEqual(report["reference"], "pc")
        self.assertEqual(
            [round(d, 12) for d in report["per_seed_score_diff"]], [0.1, 0.3]
        )

    def test3(self) -> None:
        """
        A seed effect shared by both arms cancels only when seeds stay paired.

        The policy's five seeds score -0.8 to 0.0 and the comparator's seed k
        scores 0.1 less than the policy's seed k. Paired seed by seed the
        difference is 0.1 for every seed and the interval has no width; with
        the comparator averaged first it is about 0.48 wide.
        """
        # Prepare inputs.
        scores = [-0.8, -0.6, -0.4, -0.2, 0.0]
        policy = self._results(scores)
        comparator = self._results([score - 0.1 for score in scores])
        averaged = teval._mean_over_seeds(comparator)
        averaged["method"] = "bc_only"
        # Run test.
        paired = teval._compare_seeds(
            policy, teval._comparator("bc_only", comparator)
        )
        fixed = teval._compare_seeds(policy, averaged)
        # Check outputs.
        low, high = paired["score_diff_ci"]
        self.assertAlmostEqual(low, 0.1, places=12)
        self.assertAlmostEqual(high, 0.1, places=12)
        self.assertEqual(
            [round(d, 12) for d in paired["per_seed_score_diff"]], [0.1] * 5
        )
        low, high = fixed["score_diff_ci"]
        self.assertLess(low, -0.1)
        self.assertGreater(high, 0.3)


class Test_evaluate_policy(hunitest.TestCase):
    """
    Test `tukey_eval._evaluate_policy()`.
    """

    def test1(self) -> None:
        """
        On 3 `V_main` graphs at half B_match it scores as the rollout runner.

        The graphs have 7, 7 and 6 variables, so the first two share one
        batch; with this seed their greedy graphs differ.
        """
        # Prepare inputs.
        torch.manual_seed(23)
        policy = tpolic.TukeyPolicy(hidden=8)
        items = tsets.load_set("V_main", "configs/sets")[:3]
        b_match = teval._load_b_match("configs/b_match.json")
        budget_frac = 0.5
        # Prepare outputs.
        # B_match is 73 for 7 variables and 50 for 6; round(36.5) is 36.
        expected_budgets = [36, 36, 25]
        tasks = [
            troll.Task(cfg, seed, budget)
            for (seed, cfg, _), budget in zip(items, expected_budgets)
        ]
        results = troll.evaluate_policy(
            policy, tasks, generator=torch.Generator()
        )
        # Run test.
        report = teval._evaluate_policy(policy, {}, items, b_match, budget_frac)
        # Check outputs.
        self.assertEqual(report["budgets"], expected_budgets)
        self.assertEqual(report["score"], [r["score"] for r in results])
        self.assertEqual(
            report["shd_target"], [int(r["shd_target"]) for r in results]
        )
        self.assertEqual(
            report["calls"], [int(r["calls_used"]) for r in results]
        )


class Test_holm(hunitest.TestCase):
    """
    Check Holm's step-down adjustment on a hand-worked case.
    """

    def test1(self) -> None:
        """
        Sorted p-values 0.01, 0.03, 0.04 adjust to 0.03, 0.06, 0.06.
        """
        # Run test.
        adjusted = tresul.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        # Check outputs.
        self.assertAlmostEqual(adjusted["a"], 0.03, places=12)
        self.assertAlmostEqual(adjusted["c"], 0.06, places=12)
        # 1 x 0.04 is below the running maximum, which keeps the order.
        self.assertAlmostEqual(adjusted["b"], 0.06, places=12)


def _confirmatory_layout(
    root: str,
    confirmatory: str,
    plan: Dict[str, Any],
    *,
    tamper: bool,
    frozen: Tuple[str, ...] = (),
) -> str:
    """
    Lay out a run snapshot with a provenance, a freeze record and a plan.

    :param root: scratch directory standing for the project directory
    :param confirmatory: freeze name recorded in the run's provenance
    :param plan: confirmatory plan to freeze
    :param tamper: record a wrong hash for the plan
    :param frozen: other files to create under `root` and pin in the freeze
        record with their hashes (paths relative to `root`)
    :return: the run's source directory
    """
    src = os.path.join(root, "runs", "conf", "src")
    os.makedirs(os.path.join(src, "results", "m3"))
    provenance = {"run_id": "conf", "confirmatory": confirmatory}
    with open(
        os.path.join(root, "runs", "conf", "provenance.json"), "w"
    ) as file:
        json.dump(provenance, file)
    os.makedirs(os.path.join(root, "configs"))
    plan_path = os.path.join(root, "configs", "m3_confirmatory.json")
    with open(plan_path, "w") as file:
        json.dump(plan, file)
    with open(plan_path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    if tamper:
        digest = "0" * 64
    files = {"configs/m3_confirmatory.json": digest}
    for rel_path in frozen:
        path = os.path.join(root, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            file.write(rel_path)
        files[rel_path] = hashlib.sha256(rel_path.encode()).hexdigest()
    record = {"commit": "abc", "files": files}
    with open(os.path.join(src, "results", "m3", "FREEZE.json"), "w") as file:
        json.dump(record, file)
    return src


class Test_confirmatory(hunitest.TestCase):
    """
    Check that sealed sets stay closed unless every safeguard holds.
    """

    _PLAN = {
        "sets": ["T_main"],
        "arms": {
            "main": {"checkpoints": ["runs/m3_s0/policy.pt"], "budget_frac": 1}
        },
        "methods": {"proto_scripted": {}},
    }

    def _assert_refused(self, src: str, root: str, reason: str) -> None:
        """
        Run the confirmatory evaluation from `src` and expect a refusal.

        :param src: run's source directory
        :param root: project directory
        :param reason: text the refusal message must contain
        """
        cwd = os.getcwd()
        os.chdir(src)
        try:
            with self.assertRaises(AssertionError) as context:
                teval._confirmatory(
                    "m3",
                    root,
                    "configs/sets",
                    "configs/b_match.json",
                    "out.json",
                    1,
                )
        finally:
            os.chdir(cwd)
        self.assertIn(reason, str(context.exception))

    def test1(self) -> None:
        """
        A run not prepared as confirmatory is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        src = _confirmatory_layout(root, "", self._PLAN, tamper=False)
        # Run test and check outputs.
        self._assert_refused(src, root, "run_job.sh --confirmatory m3")

    def test2(self) -> None:
        """
        A frozen file whose hash changed is refused.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        src = _confirmatory_layout(root, "m3", self._PLAN, tamper=True)
        # Run test and check outputs.
        self._assert_refused(src, root, "changed since the freeze")

    def test3(self) -> None:
        """
        A checkpoint missing from the freeze record is refused.

        Every other input is pinned (the manifest, the matched budgets and
        the plan's other checkpoint), so only that checkpoint can be the
        reason.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoints = ["runs/m3_s0/policy.pt", "runs/m3_s1/policy.pt"]
        plan = {
            **self._PLAN,
            "arms": {"main": {"checkpoints": checkpoints, "budget_frac": 1}},
        }
        frozen = (
            "configs/sets/T_main.json",
            "configs/b_match.json",
            checkpoints[0],
        )
        src = _confirmatory_layout(
            root, "m3", plan, tamper=False, frozen=frozen
        )
        # Run test and check outputs.
        self._assert_refused(src, root, "must be frozen")

    def test4(self) -> None:
        """
        A summary path that does not end in `.json` is refused.
        """
        # Prepare inputs.
        out = os.path.join(self.get_scratch_space(), "summary.txt")
        # Run test.
        with self.assertRaises(AssertionError) as context:
            teval._confirmatory(
                "m3", ".", "configs/sets", "configs/b_match.json", out, 1
            )
        # Check outputs.
        self.assertIn("must end in '.json'", str(context.exception))


def _rounded(value: Any) -> Any:
    """
    Round every float in a JSON-like value to 12 decimals.

    :param value: number, string, list or dict
    :return: the same structure with rounded floats
    """
    if isinstance(value, float):
        rounded = round(value, 12)
    elif isinstance(value, list):
        rounded = [_rounded(v) for v in value]
    elif isinstance(value, dict):
        rounded = {k: _rounded(v) for k, v in value.items()}
    else:
        rounded = value
    return rounded


class Test_stored_primary(hunitest.TestCase):
    """
    The stored primary comparison follows from the committed per-seed values.
    """

    def test1(self) -> None:
        """
        `_compare_seeds()` on `confirmatory.primary_per_seed.json` gives the
        `primary` block of `confirmatory.json`, interval and seed count
        included.
        """
        # Prepare inputs.
        with open("results/m3/confirmatory.primary_per_seed.json") as file:
            inputs = json.load(file)
        with open("results/m3/confirmatory.json") as file:
            stored = json.load(file)["primary"]
        reference = dict(inputs["reference"], seeds=inputs["seeds"])
        # Run test.
        report = teval._compare_seeds(inputs["policy"], reference)
        # Check outputs.
        # Rounded: sums may differ in the last bit on another CPU.
        self.assertEqual(
            _rounded(json.loads(json.dumps(report))), _rounded(stored)
        )
        self.assertEqual(
            [p["checkpoint"] for p in inputs["policy"]],
            [f"runs/m3_main_s{k}/src/out/policy_after_D.pt" for k in range(5)],
        )


class Test_validation_twin(hunitest.TestCase):
    """
    Check the validation sets that stand in for sealed sets in a rehearsal.
    """

    def test1(self) -> None:
        """
        Every sealed set maps to the unsealed set of the same task.
        """
        # Run test and check outputs.
        self.assertEqual(teval._validation_twin("T_main"), "V_main")
        self.assertEqual(teval._validation_twin("T_proto"), "V_proto")
        self.assertEqual(teval._validation_twin("T_m4_size_10"), "V_m4_size_10")
        with self.assertRaises(AssertionError):
            teval._validation_twin("V_main")


def _save_untrained_policy(path: str, toolset: str) -> None:
    """
    Save an untrained policy in the trainer's checkpoint format.

    :param path: checkpoint file
    :param toolset: tool set
    """
    torch.manual_seed(0)
    policy = tpolic.TukeyPolicy(hidden=8, toolset=toolset)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": {"hidden": 8, "toolset": toolset},
            "feature_schema": tfeat.schema_hash(toolset),
        },
        path,
    )


class Test_arm_of_run(hunitest.TestCase):
    """
    Name a run's training arm from its output directory.
    """

    def test1(self) -> None:
        """
        A directory that is not `<run id>/src/out` is refused.
        """
        # Prepare inputs.
        run_dir = "m3_main_s0/out"
        # Run test.
        with self.assertRaises(AssertionError) as context:
            teval._arm_of_run(run_dir)
        # Check outputs.
        self.assertIn("<run id>/src/out", str(context.exception))


class Test_m3_curves(hunitest.TestCase):
    """
    Collect learning curves by arm from training logs.
    """

    def test1(self) -> None:
        """
        Seeds and reruns of one arm are pooled; other events are ignored.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        logs = {
            "m3_main_s0": [(-0.5, 6), (-0.3, 5)],
            "m3_main_s1_r2": [(-0.4, 7), (-0.2, 4)],
            "m3_lam1_s0": [(-0.6, 8), (-0.5, 6)],
        }
        run_dirs = []
        for run_id, evals in logs.items():
            out_dir = os.path.join(root, run_id, "src", "out")
            os.makedirs(out_dir)
            with open(os.path.join(out_dir, "train_log.jsonl"), "w") as file:
                file.write(json.dumps({"event": "train", "iter": 0}) + "\n")
                for tag, (score, shd) in zip(("start", "after_B"), evals):
                    record = {
                        "event": "eval",
                        "tag": tag,
                        "score": score,
                        "shd_target": shd,
                    }
                    file.write(json.dumps(record) + "\n")
            run_dirs.append(out_dir)
        # Run test.
        report = teval._m3_curves(run_dirs, os.path.join(root, "c.json"))
        # Check outputs.
        self.assertEqual(sorted(report), ["m3_lam1", "m3_main"])
        after_b = report["m3_main"]["after_B"]
        self.assertEqual(after_b["n_seeds"], 2)
        self.assertAlmostEqual(after_b["score"], -0.25)
        self.assertAlmostEqual(after_b["shd_target"], 4.5)
        self.assertEqual(report["m3_lam1"]["start"]["per_seed_score"], [-0.6])


class Test_grad_variance(hunitest.TestCase):
    """
    Compare the two tool-gradient estimators at a fixed policy.
    """

    def test1(self) -> None:
        """
        Variances, signal-to-noise ratios and the mean check are reported.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        # Run test.
        report = teval._grad_variance(
            [checkpoint],
            "configs/b_match.json",
            2,
            3,
            os.path.join(root, "g.json"),
        )
        # Check outputs.
        self.assertEqual((report["n_graphs"], report["n_reps"]), (2, 3))
        entry = report["checkpoints"][checkpoint]
        self.assertGreater(entry["variance_shaped"], 0.0)
        self.assertGreater(entry["variance_unshaped"], 0.0)
        self.assertLessEqual(abs(entry["cosine_of_means"]), 1.0 + 1e-9)
        self.assertTrue(np.isfinite(entry["mean_gap_ratio"]))

    def test2(self) -> None:
        """
        Zero gradients give undefined ratios as None, not a division by zero.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        # Run test.
        with umock.patch.object(
            teval.trl, "tool_gradient", lambda *args, **kwargs: np.zeros(4)
        ):
            report = teval._grad_variance(
                [checkpoint],
                "configs/b_match.json",
                2,
                3,
                os.path.join(root, "g.json"),
            )
        # Check outputs.
        entry = report["checkpoints"][checkpoint]
        self.assertEqual(entry["variance_shaped"], 0.0)
        for key in (
            "variance_ratio_unshaped_to_shaped",
            "snr_shaped",
            "snr_unshaped",
            "cosine_of_means",
            "mean_gap_ratio",
        ):
            self.assertIsNone(entry[key], msg=key)

    def test3(self) -> None:
        """
        A single repetition is refused: it has no variance.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            teval._grad_variance(
                ["unused.pt"],
                "configs/b_match.json",
                2,
                1,
                os.path.join(root, "g.json"),
            )
        self.assertIn("at least 2 repetitions", str(context.exception))


class Test_demo_checkpoint(hunitest.TestCase):
    """
    Write the half-precision copy of a policy that the notebooks load.
    """

    def test1(self) -> None:
        """
        A copy path that does not end in `.pt` is refused before any write.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        out = os.path.join(root, "copy.bin")
        # Run test.
        with self.assertRaises(AssertionError) as context:
            teval._demo_checkpoint(
                checkpoint, out, "configs/sets", "configs/b_match.json", 1
            )
        # Check outputs.
        self.assertIn("must end in '.pt'", str(context.exception))
        self.assertFalse(os.path.exists(out))

    def test2(self) -> None:
        """
        A copy path that is the checkpoint itself is refused; the file is kept.

        The path is a symbolic link to the checkpoint, so the strings differ.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        with open(checkpoint, "rb") as file:
            before = file.read()
        alias = os.path.join(root, "alias.pt")
        os.symlink(checkpoint, alias)
        # Run test.
        with self.assertRaises(AssertionError) as context:
            teval._demo_checkpoint(
                checkpoint, alias, "configs/sets", "configs/b_match.json", 1
            )
        # Check outputs.
        self.assertIn(
            "must not be the checkpoint itself", str(context.exception)
        )
        with open(checkpoint, "rb") as file:
            self.assertEqual(file.read(), before)

    def test3(self) -> None:
        """
        A copy path that already exists is refused before any write.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        out = os.path.join(root, "copy.pt")
        with open(out, "w") as file:
            file.write("an earlier copy")
        # Run test.
        with self.assertRaises(AssertionError) as context:
            teval._demo_checkpoint(
                checkpoint, out, "configs/sets", "configs/b_match.json", 1
            )
        # Check outputs.
        self.assertIn("already exists", str(context.exception))
        with open(out) as file:
            self.assertEqual(file.read(), "an earlier copy")


class Test_data_dependence(hunitest.TestCase):
    """
    Test `tukey_eval._data_dependence()`.
    """

    def test1(self) -> None:
        """
        A graph that no other graph matches in size is refused.

        The set is cut to its third and fourth graphs, with 6 and 7
        variables, so the first one has no other graph to swap evidence with.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        checkpoint = os.path.join(root, "ckpt.pt")
        _save_untrained_policy(checkpoint, "m3")
        out = os.path.join(root, "g8.json")
        load_set = tsets.load_set

        def _two_graphs(
            name: str, manifest_dir: str
        ) -> List[Tuple[int, Any, str]]:
            return load_set(name, manifest_dir)[2:4]

        # Run test.
        with umock.patch.object(tsets, "load_set", _two_graphs):
            with self.assertRaises(AssertionError) as context:
                teval._data_dependence(
                    checkpoint, "configs/sets", "configs/b_match.json", out
                )
        # Check outputs.
        self.assertIn("the only graph with 6 variables", str(context.exception))
        self.assertFalse(os.path.exists(out))


def _write_g7_run(
    root: str,
    name: str,
    config: Dict[str, Any],
    tags: List[str],
    *,
    init: str = "",
    budget: float = 50.0,
) -> str:
    """
    Write a fake training run with evaluations of three graphs.

    :param root: directory of the runs
    :param name: run id
    :param config: configuration
    :param tags: evaluation tags to log
    :param init: start checkpoint (logged with its hash)
    :param budget: matched budget of every graph size in the run's snapshot
    :return: the run's output directory
    """
    out = os.path.join(root, name, "src", "out")
    os.makedirs(out)
    with open(os.path.join(out, "config.json"), "w") as file:
        json.dump(config, file)
    records = []
    if init:
        with open(init, "rb") as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        records.append({"event": "init", "checkpoint": init, "sha256": digest})
    for k, tag in enumerate(tags):
        records.append(
            {
                "event": "eval",
                "tag": tag,
                "per_graph_score": [-0.5 + 0.1 * k, -0.4 + 0.1 * k, -0.3],
                "per_graph_shd": [2, 2, 1],
            }
        )
    records.append({"event": "eval_bc", "tag": "after_A", "accuracy": 0.95})
    with open(os.path.join(out, "train_log.jsonl"), "w") as file:
        file.write("\n".join(json.dumps(r) for r in records) + "\n")
    with open(os.path.join(root, name, "provenance.json"), "w") as file:
        json.dump({"command": "python tukey_train.py", "exit_code": 0}, file)
    # The run's own snapshot of its validation manifest and budgets.
    manifest_dir = os.path.join(root, name, "src", "configs", "sets")
    os.makedirs(manifest_dir)
    with open(
        os.path.join(manifest_dir, config["eval_set"] + ".json"), "w"
    ) as file:
        json.dump({"name": config["eval_set"]}, file)
    b_match = os.path.join(root, name, "src", config["b_match_path"])
    with open(b_match, "w") as file:
        json.dump({"6": budget, "7": budget, "8": budget}, file)
    return out


def _g7_runs(
    root: str,
    *,
    null_changes: Dict[str, Any],
    other_init: bool = False,
    null_budget: float = 50.0,
) -> Tuple[str, str, str]:
    """
    Write the BC, decoder-RL and null-control runs of gate G7.

    :param root: directory of the runs
    :param null_changes: configuration changes of the null run
    :param other_init: start the null run from another checkpoint
    :param null_budget: matched budget in the null run's snapshot
    :return: output directories of the three runs
    """
    base = dataclasses.asdict(ttrain.TrainConfig(eval_graphs=3))
    bc = _write_g7_run(
        root,
        "bc",
        {**base, "phases": "A"},
        ["after_A", "expert_strength_matched_budget"],
    )
    checkpoint = os.path.join(bc, "policy_after_A.pt")
    with open(checkpoint, "wb") as file:
        file.write(b"weights after A")
    other = os.path.join(root, "other.pt")
    with open(other, "wb") as file:
        file.write(b"other weights")
    rl = _write_g7_run(
        root,
        "rl",
        {**base, "phases": "BC"},
        ["start", "after_B", "after_C"],
        init=checkpoint,
    )
    null = _write_g7_run(
        root,
        "null",
        {**base, "phases": "B", "null_reward": True, **null_changes},
        ["start", "after_B"],
        init=other if other_init else checkpoint,
        budget=null_budget,
    )
    return bc, rl, null


class Test_g7_contract(hunitest.TestCase):
    """
    The G7 report compares only runs that are comparable.
    """

    def test1(self) -> None:
        """
        Matched runs pass; legacy streams are reported as not matched.
        """
        # Prepare inputs.
        bc, rl, null = _g7_runs(self.get_scratch_space(), null_changes={})
        # Run test and check outputs.
        contract = teval._g7_contract(bc, rl, null)
        self.assertTrue(contract["valid"])
        self.assertFalse(contract["same_task_stream"])
        report = teval._g7_report(
            bc, rl, null, os.path.join(self.get_scratch_space(), "g7.json")
        )
        self.assertTrue(report["contract"]["valid"])

    def test2(self) -> None:
        """
        A null control from another checkpoint is refused.
        """
        # Prepare inputs.
        bc, rl, null = _g7_runs(
            self.get_scratch_space(), null_changes={}, other_init=True
        )
        # Run test and check outputs.
        contract = teval._g7_contract(bc, rl, null)
        self.assertFalse(contract["same_start"])
        self.assertFalse(contract["valid"])
        with self.assertRaises(AssertionError):
            teval._g7_report(
                bc, rl, null, os.path.join(self.get_scratch_space(), "g7.json")
            )

    def test3(self) -> None:
        """
        Another phase-B setting or other evaluation graphs are refused.
        """
        # Run test and check outputs.
        for changes, check in (
            ({"dec_lr": 0.01}, "same_phase_b_settings"),
            ({"eval_set": "V_proto"}, "same_evaluation_graphs"),
        ):
            root = os.path.join(self.get_scratch_space(), check)
            bc, rl, null = _g7_runs(root, null_changes=changes)
            contract = teval._g7_contract(bc, rl, null)
            self.assertFalse(contract[check], msg=check)
            self.assertFalse(contract["valid"], msg=check)

    def test4(self) -> None:
        """
        A run whose manifest or provenance is missing cannot pass.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        bc, rl, null = _g7_runs(root, null_changes={})
        os.remove(
            os.path.join(root, "null", "src", "configs", "sets", "V_main.json")
        )
        os.remove(os.path.join(root, "rl", "provenance.json"))
        # Run test.
        contract = teval._g7_contract(bc, rl, null)
        # Check outputs.
        self.assertFalse(contract["same_evaluation_graphs"])
        self.assertFalse(contract["exit_ok"])
        self.assertFalse(contract["valid"])

    def test5(self) -> None:
        """
        Budget files with other contents, or a missing one, are refused.

        All three runs name `configs/b_match.json`; only what the files hold
        differs.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        bc, rl, null = _g7_runs(
            os.path.join(root, "other"), null_changes={}, null_budget=0.0
        )
        # Run test.
        contract = teval._g7_contract(bc, rl, null)
        # Check outputs.
        self.assertFalse(contract["same_budgets"])
        self.assertFalse(contract["valid"])
        # A missing budget file cannot pass either.
        bc, rl, null = _g7_runs(os.path.join(root, "missing"), null_changes={})
        os.remove(
            os.path.join(root, "missing", "rl", "src", "configs", "b_match.json")
        )
        contract = teval._g7_contract(bc, rl, null)
        self.assertIsNone(contract["matched_budgets"]["rl"])
        self.assertFalse(contract["same_budgets"])
        self.assertFalse(contract["valid"])


class Test_confirmatory_validation_twins(hunitest.TestCase):
    """
    A rehearsal plays validation twins and never loads a sealed set.
    """

    def test1(self) -> None:
        """
        If a twin were a sealed set, the rehearsal would ask for it unsealed.

        The loader is wrapped so that the test itself can never open a sealed
        manifest: a request to allow sealed sets, or a sealed set's name,
        stops the test before the real loader runs.
        """
        # Prepare inputs.
        load_set = tsets.load_set

        def _load_unsealed(
            name: str, manifest_dir: str, *, allow_sealed: bool = False
        ) -> List[Tuple[int, Any, str]]:
            self.assertFalse(allow_sealed, "Sealed sets were allowed")
            self.assertFalse(name.startswith("T_"), f"Sealed set {name} asked")
            return load_set(name, manifest_dir, allow_sealed=allow_sealed)

        # Run test.
        with (
            umock.patch.object(teval, "_validation_twin", lambda name: name),
            umock.patch.object(tsets, "load_set", _load_unsealed),
        ):
            with self.assertRaises(AssertionError) as context:
                teval._confirmatory(
                    "m3",
                    ".",
                    "configs/sets",
                    "configs/b_match.json",
                    os.path.join(self.get_scratch_space(), "dry.json"),
                    1,
                    validation_twins=True,
                    twin_graphs=1,
                )
        # Check outputs.
        # The first assertion passed (no sealed set allowed); the second
        # stopped the sealed name.
        self.assertIn("Sealed set T_main asked", str(context.exception))

    def test2(self) -> None:
        """
        A rehearsal writes the summary and the primary's per-seed inputs.

        Untrained policies stand in for the plan's checkpoints, which are not
        committed; every set keeps 2 graphs. `_compare_seeds()` on the
        per-seed file gives the summary's `primary` again, and the trained
        comparators are paired seed by seed.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8)
        out = os.path.join(self.get_scratch_space(), "dry.json")
        # Run test.
        with umock.patch.object(
            teval, "_load_policy", lambda path: (policy, {})
        ):
            teval._confirmatory(
                "m3",
                ".",
                "configs/sets",
                "configs/b_match.json",
                out,
                1,
                validation_twins=True,
                twin_graphs=2,
            )
        # Check outputs.
        with open(out) as file:
            summary = json.load(file)
        with open(out.replace(".json", ".primary_per_seed.json")) as file:
            inputs = json.load(file)
        reference = dict(inputs["reference"], seeds=inputs["seeds"])
        report = teval._compare_seeds(inputs["policy"], reference)
        self.assertEqual(json.loads(json.dumps(report)), summary["primary"])
        self.assertEqual(
            summary["secondary"]["V_main/bc_only"]["comparator_seeds"], "paired"
        )
        self.assertEqual(
            summary["secondary"]["V_main/pc"]["comparator_seeds"], "single"
        )


class Test_tukey_eval_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_eval.py` executable.
    """

    def test1(self) -> None:
        """
        Test that `--dry_run` reads and writes nothing.
        """
        # Prepare inputs.
        out = os.path.join(self.get_scratch_space(), "curves.json")
        argv = ["tukey_eval.py", "m3_curves", "--out", out, "--dry_run"]
        parser = teval._parse()
        # Run test.
        with umock.patch("sys.argv", argv):
            teval._main(parser)
        # Check outputs.
        self.assertEqual(os.listdir(self.get_scratch_space()), [])
