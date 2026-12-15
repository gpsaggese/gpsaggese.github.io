"""
Test the Milestone 4 and real-data evaluation (split from `test_tukey_eval.py`).

Import as:

import test.test_tukey_eval_m4 as ttetuevm
"""

import dataclasses
import hashlib
import json
import logging
import os
import types
import unittest.mock as umock
from typing import Dict, List

import numpy as np
import torch

import helpers.hunit_test as hunitest
import tukey_eval_m4 as tevm4
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_sets as tsets

_LOG = logging.getLogger(__name__)


class Test_m4_report_access(hunitest.TestCase):
    """
    Check that the M4 report refuses sealed inputs outside a frozen run.
    """

    def test1(self) -> None:
        """
        Records from `T_m4_*` suites need a freeze name.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        path = os.path.join(root, "out.json")
        with open(path, "w") as file:
            json.dump(
                {"agent": "m3", "suites": {"T_m4_main": [{"score": -0.3}]}}, file
            )
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            tevm4._m4_report(
                [path], "configs/sets", os.path.join(root, "r.json")
            )
        self.assertIn("Sealed sets need --freeze_name", str(context.exception))


def _save_records(
    path: str, agent: str, suites: Dict[str, List[float]]
) -> None:
    """
    Save one seed's records in the format `m4_policy` writes.

    Every graph predicts well (`pred_frac` 0.97) with a DAG-SHD of 3 and the
    call sequence "cc".

    :param path: output file
    :param agent: arm label
    :param suites: the score of each graph, by suite name
    """
    output = {
        "agent": agent,
        "suites": {
            suite: [
                {
                    "seed": k,
                    "score": score,
                    "shd_dag": 3.0,
                    "pred_frac": 0.97,
                    "calls_seq": "cc",
                }
                for k, score in enumerate(scores)
            ]
            for suite, scores in suites.items()
        },
    }
    with open(path, "w") as file:
        json.dump(output, file)


class Test_m4_report(hunitest.TestCase):
    """
    Run the M4 report on small hand-made development records.
    """

    def test1(self) -> None:
        """
        Two seeds per arm, two graphs: the test is curriculum minus none.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        chains = {"V_m4_chain_8": [-0.5, -0.5]}
        runs = [
            ("curriculum", {"V_m4_main": [-0.2, -0.3], **chains}),
            ("curriculum", {"V_m4_main": [-0.4, -0.3], **chains}),
            ("no_curriculum", {"V_m4_main": [-0.5, -0.4]}),
            ("no_curriculum", {"V_m4_main": [-0.5, -0.6]}),
        ]
        paths = []
        for k, (agent, suites) in enumerate(runs):
            paths.append(os.path.join(root, f"records_{k}.json"))
            _save_records(paths[-1], agent, suites)
        out = os.path.join(root, "report.json")
        # Run test.
        report = tevm4._m4_report(paths, "configs/sets", out)
        # Check outputs.
        self.assertEqual(report["sets"], "V_m4_*")
        main = report["tables"]["main"]
        self.assertEqual(main["curriculum"]["n_seeds"], 2)
        self.assertAlmostEqual(main["curriculum"]["score"]["mean"], -0.3)
        self.assertAlmostEqual(main["no_curriculum"]["score"]["mean"], -0.5)
        # On each graph the curriculum's two seeds average -0.3 and the other
        # arm's -0.5, so the difference is +0.2 on both graphs.
        difference = report["curriculum_vs_none"]["main"]["score"]
        self.assertEqual(difference["n_graphs"], 2)
        self.assertAlmostEqual(difference["mean"], 0.2, places=12)
        np.testing.assert_allclose(difference["ci"], [0.2, 0.2], atol=1e-12)
        # Only the curriculum ran on chains: no comparison there, and a
        # transfer drop of -0.5 - (-0.3).
        self.assertEqual(sorted(report["curriculum_vs_none"]), ["main"])
        self.assertEqual(sorted(report["transfer"]), ["curriculum"])
        drop = report["transfer"]["curriculum"]["chain_8"]
        self.assertAlmostEqual(drop, -0.2, places=12)
        # Every graph predicts well with a DAG-SHD of 3, with the same calls.
        wrong = report["right_answer_wrong_graph"]
        self.assertEqual(wrong["curriculum"]["share"], 1.0)
        patterns = report["tool_patterns"]["no_curriculum"]
        self.assertTrue(patterns["fixed_sequence"])
        # The shortcut analyses need suites that are not among the inputs.
        self.assertNotIn("variance_shortcut", report)
        self.assertNotIn("relatives", report)
        self.assertTrue(os.path.exists(out))


class Test_tukey_eval_m4_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_eval_m4.py` executable.
    """

    def test1(self) -> None:
        """
        Test that `--dry_run` runs no action and writes no output.
        """
        # Prepare inputs.
        out = os.path.join(self.get_scratch_space(), "pc.json")
        argv = ["tukey_eval_m4.py", "m4_methods", "--method", "pc"]
        argv += ["--suites", "V_m4_main", "--out", out, "--dry_run"]
        parser = tevm4._parse()
        # Run test.
        with umock.patch("sys.argv", argv):
            tevm4._main(parser)
        # Check outputs.
        self.assertFalse(os.path.exists(out))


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


class Test_m4_instances(hunitest.TestCase):
    """
    M4 suites are sampled one at a time, not all at once.
    """

    def test1(self) -> None:
        """
        Nothing is sampled until a suite is requested, then one whole suite.
        """
        # Run test and check outputs.
        suites = tevm4._m4_instances(
            ["V_m4_conf_hidden_a", "V_m4_conf_observed"], "configs/sets", False
        )
        self.assertIsInstance(suites, types.GeneratorType)
        name, instances = next(suites)
        self.assertEqual(name, "V_m4_conf_hidden_a")
        self.assertEqual(len(instances), 200)


class Test_sim_to_real_gap(hunitest.TestCase):
    """
    Compare an agent's Sachs agreement with its simulated graphs.
    """

    def test1(self) -> None:
        """
        Means skip undefined values; a cyclic reference has no SHD entry.
        """
        # Prepare inputs.
        values = {
            "pc": {
                "skeleton_f1": [0.5, 0.7, 0.9],
                "orientation_accuracy": [None, 1.0, 0.5],
                "shd": [4.0, 6.0, 8.0],
            }
        }
        sachs = {
            "pc": {
                "agreement": {
                    "bnlearn": {
                        "skeleton_f1": 0.6,
                        "orientation_accuracy": 0.25,
                        "shd": 7.0,
                    },
                    "zenodo": {
                        "skeleton_f1": 0.7,
                        "orientation_accuracy": None,
                        "shd": None,
                    },
                }
            }
        }
        # Run test.
        gap = tevm4._sim_to_real_gap(values, sachs)
        # Check outputs.
        bnlearn = gap["pc"]["bnlearn"]
        self.assertAlmostEqual(bnlearn["skeleton_f1"]["sim_mean"], 0.7)
        self.assertAlmostEqual(bnlearn["skeleton_f1"]["difference"], -0.1)
        self.assertAlmostEqual(
            bnlearn["skeleton_f1"]["share_sim_at_or_below"], 1 / 3
        )
        self.assertAlmostEqual(bnlearn["orientation_accuracy"]["sim_mean"], 0.75)
        self.assertAlmostEqual(
            bnlearn["orientation_accuracy"]["share_sim_at_or_below"], 0.0
        )
        self.assertAlmostEqual(bnlearn["shd"]["difference"], 1.0)
        self.assertAlmostEqual(
            gap["pc"]["zenodo"]["skeleton_f1"]["share_sim_at_or_below"], 2 / 3
        )
        self.assertEqual(sorted(gap["pc"]["zenodo"]), ["skeleton_f1"])


def _fake_plan(root: str, src: str) -> str:
    """
    Save one untrained policy per arm and an M4 plan naming them.

    :param root: fake project directory (checkpoints and plan)
    :param src: fake run snapshot (a copy of the plan)
    :return: plan path relative to both
    """
    arms = {}
    for arm, toolset in (
        ("m3", "m3"),
        ("curriculum", "m4"),
        ("no_curriculum", "m4"),
    ):
        rel = f"ckpt_{arm}.pt"
        _save_untrained_policy(os.path.join(root, rel), toolset)
        arms[arm] = {"checkpoints": [rel]}
    plan_rel = os.path.join("configs", "m4_plan.json")
    for base in (root, src):
        os.makedirs(os.path.join(base, "configs", "sets"), exist_ok=True)
        with open(os.path.join(base, plan_rel), "w") as file:
            json.dump({"arms": arms}, file)
    return plan_rel


class Test_real_data_calibration(hunitest.TestCase):
    """
    Run the label-free calibration on one split and one simulated graph.
    """

    def test1(self) -> None:
        """
        Every arm gets a held-out gain, and the best arm is the choice.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        plan_rel = _fake_plan(root, root)
        out = os.path.join(root, "out.json")
        # Run test.
        report = tevm4._real_data(
            "calibration",
            os.path.join(root, plan_rel),
            "",
            root,
            out,
            1,
            n_graphs=1,
        )
        # Check outputs.
        self.assertEqual(
            sorted(report["arm_gain"]), ["curriculum", "m3", "no_curriculum"]
        )
        self.assertEqual(
            report["calibrated_choice"],
            max(report["arm_gain"], key=report["arm_gain"].get),
        )
        sim = report["sim_matched"]
        self.assertEqual((sim["set"], sim["n_graphs"]), ("V_sachs_matched", 1))
        self.assertIn("m3_s0", sim["agents"])
        self.assertGreater(sim["agents"]["pc"]["calls"], 0)
        self.assertNotIn("sachs", report)
        # The calibration file: 43 of its 902 x 11 entries are at the limit.
        self.assertAlmostEqual(
            report["sachs_calibration"]["share_at_detector_limit"],
            43 / 9922,
            places=12,
        )


class Test_real_data_final(hunitest.TestCase):
    """
    Run the final real-data evaluation end to end inside a fake frozen run.
    """

    def test1(self) -> None:
        """
        Both Sachs references, the sim-to-real gap and diabetes violations.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        src = os.path.join(root, "runs", "conf", "src")
        os.makedirs(os.path.join(src, "results", "m4"))
        os.makedirs(os.path.join(root, "results", "m4"))
        # The plan is read from the run's snapshot (a copy of the project's).
        plan_rel = _fake_plan(root, src)
        # A stand-in for the sealed set: the validation graphs, so that no
        # test reads a sealed graph. The set definition is patched to match.
        with open("configs/sets/V_sachs_matched.json") as file:
            manifest = json.load(file)
        manifest.update(name="T_sachs_matched", sealed=True)
        stand_in = dataclasses.replace(
            tsets.EVAL_SETS["V_sachs_matched"],
            name="T_sachs_matched",
            sealed=True,
        )
        manifest_rel = os.path.join("configs", "sets", "T_sachs_matched.json")
        calibration_rel = os.path.join("results", "m4", "real_calibration.json")
        for base in (root, src):
            with open(os.path.join(base, manifest_rel), "w") as file:
                json.dump(manifest, file)
            with open(os.path.join(base, calibration_rel), "w") as file:
                json.dump({"calibrated_choice": "curriculum"}, file)
        frozen = [plan_rel, manifest_rel, calibration_rel] + [
            f"ckpt_{arm}.pt" for arm in ("m3", "curriculum", "no_curriculum")
        ]
        files = {}
        for rel in frozen:
            with open(os.path.join(root, rel), "rb") as file:
                files[rel] = hashlib.sha256(file.read()).hexdigest()
        with open(
            os.path.join(src, "results", "m4", "FREEZE.json"), "w"
        ) as file:
            json.dump({"commit": "abc", "files": files}, file)
        with open(
            os.path.join(root, "runs", "conf", "provenance.json"), "w"
        ) as file:
            json.dump({"run_id": "conf", "confirmatory": "m4"}, file)
        # Run test.
        cwd = os.getcwd()
        os.chdir(src)
        try:
            with umock.patch.dict(
                tsets.EVAL_SETS, {"T_sachs_matched": stand_in}
            ):
                report = tevm4._real_data(
                    "final", plan_rel, "m4", root, "out.json", 1, n_graphs=1
                )
        finally:
            os.chdir(cwd)
        # Check outputs.
        self.assertEqual(report["run_id"], "conf")
        self.assertEqual(report["calibrated_choice"], "curriculum")
        for name in ("m3_s0", "curriculum_s0", "pc", "proto_scripted"):
            agreement = report["sachs"][name]["agreement"]
            self.assertEqual(sorted(agreement), ["bnlearn", "zenodo"])
            self.assertIsNone(agreement["zenodo"]["shd"])
            gap = report["sim_to_real"][name]
            self.assertIn("shd", gap["bnlearn"])
            self.assertNotIn("shd", gap["zenodo"])
        self.assertEqual(
            report["sachs"]["empty"]["agreement"]["bnlearn"]["shd"], 17.0
        )
        # The evaluation file: 39 of its 853 x 11 entries are at the limit.
        self.assertAlmostEqual(
            report["sachs"]["share_at_detector_limit"], 39 / 9383, places=12
        )
        self.assertEqual(report["sim_matched"]["set"], "T_sachs_matched")
        self.assertIn("violations", report["diabetes"]["ges"])
        self.assertIn("possible_total", report["diabetes"]["ges"]["violations"])
        self.assertIn("edge_marks_split0", report["diabetes"]["pc"])

    def test2(self) -> None:
        """
        An unfrozen input stops the final evaluation before any data loads.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        src = os.path.join(root, "runs", "conf", "src")
        os.makedirs(os.path.join(src, "results", "m4"))
        plan_rel = _fake_plan(root, src)
        with open(
            os.path.join(src, "results", "m4", "FREEZE.json"), "w"
        ) as file:
            json.dump({"commit": "abc", "files": {}}, file)
        with open(
            os.path.join(root, "runs", "conf", "provenance.json"), "w"
        ) as file:
            json.dump({"run_id": "conf", "confirmatory": "m4"}, file)
        # Run test and check outputs.
        cwd = os.getcwd()
        os.chdir(src)
        try:
            with self.assertRaises(AssertionError) as context:
                tevm4._real_data(
                    "final", plan_rel, "m4", root, "out.json", 1, n_graphs=1
                )
        finally:
            os.chdir(cwd)
        self.assertIn("must be frozen", str(context.exception))
