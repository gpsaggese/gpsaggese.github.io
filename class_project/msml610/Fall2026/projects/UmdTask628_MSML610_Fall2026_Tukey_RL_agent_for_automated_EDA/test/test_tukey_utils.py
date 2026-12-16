"""
Test the notebook helpers: the Milestone 2 table and the Milestone 3 and 4 cells.

Covered: the Milestone 2 table loader and its PC counts; the Milestone 3
result tables, the policy description, greedy play and the budget curve; the
Milestone 4 curriculum and confounder tables.

Import as:

import test.test_tukey_utils as ttetuuti
"""

import json
import logging
import os
import shutil

import pandas as pd
import torch

import helpers.hsystem as hsystem
import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_policy as tpolic
import tukey_scripted as tscrip
import tukey_utils as utils

_LOG = logging.getLogger(__name__)

# The project directory, found from this file: the loaders read paths relative
# to it, as the notebooks do.
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TABLE = "results/m2/table_summary.json"
_CORRECTIONS = "results/post_audit/pc_ci_counts.json"


# #############################################################################
# Test_example_cell2_1_load_m2_table
# #############################################################################


class Test_example_cell2_1_load_m2_table(hunitest.TestCase):
    """
    Test `tukey_utils.example_cell2_1_load_m2_table()` and its PC counts.
    """

    def helper1(
        self, path: str, *, work_dir: str = _PROJECT_DIR
    ) -> pd.DataFrame:
        """
        Load setting D from a working directory, as the notebook does.

        :param path: table file, as the loader receives it
        :param work_dir: directory the relative paths start from
            - Default: the project directory
        :return: the loaded table
        """
        with hsystem.cd(work_dir):
            table = utils.example_cell2_1_load_m2_table("D", path)
        return table

    def helper2(self, table: pd.DataFrame) -> str:
        """
        Format the `calls` of PC, tuned PC and the prototype's rule.

        :param table: output of `example_cell2_1_load_m2_table()`
        :return: e.g., "pc 159.7, pc_tuned 170.005, proto_scripted 76.555"
        """
        calls = table.set_index("method")["calls"]
        text = ", ".join(
            f"{method} {calls[method]}"
            for method in ("pc", "pc_tuned", "proto_scripted")
        )
        return text

    def test1(self) -> None:
        """
        Test that the committed table loads best first with corrected PC counts.
        """
        # Prepare outputs.
        expected = """
        13 methods, best first: ges
        pc 159.7, pc_tuned 170.005, proto_scripted 76.555
        """
        # Run test.
        table = self.helper1(_TABLE)
        # Check outputs.
        actual = (
            f"{len(table)} methods, best first: {table['method'].iloc[0]}\n"
            + self.helper2(table)
        )
        self.assert_equal(actual, expected, dedent=True)
        self.assertTrue(table["score"].is_monotonic_decreasing)

    def test2(self) -> None:
        """
        Test that other spellings of the committed file's path are corrected.
        """
        # Prepare inputs.
        paths = ["./" + _TABLE, os.path.join(_PROJECT_DIR, _TABLE)]
        # Prepare outputs.
        expected = "pc 159.7, pc_tuned 170.005, proto_scripted 76.555"
        # Run test and check outputs.
        for path in paths:
            actual = self.helper2(self.helper1(path))
            self.assert_equal(actual, expected)

    def test3(self) -> None:
        """
        Test that a changed table keeps its own counts, with one warning.

        The changed table has the committed file's relative path, as a table
        regenerated in place would.
        """
        # Prepare inputs.
        work_dir = self.get_scratch_space()
        with open(os.path.join(_PROJECT_DIR, _TABLE)) as file:
            content = json.load(file)
        content["table"]["D"]["pc"]["calls"] = 123.0
        for path in (_TABLE, _CORRECTIONS):
            os.makedirs(os.path.dirname(os.path.join(work_dir, path)))
        with open(os.path.join(work_dir, _TABLE), "w") as file:
            json.dump(content, file)
        shutil.copy(
            os.path.join(_PROJECT_DIR, _CORRECTIONS),
            os.path.join(work_dir, _CORRECTIONS),
        )
        # Prepare outputs.
        expected = "pc 123.0, pc_tuned 173.005, proto_scripted 76.555"
        # Run test.
        with self.assertLogs(utils._LOG, level="WARNING") as logs:
            table = self.helper1(_TABLE, work_dir=work_dir)
        # Check outputs.
        self.assert_equal(self.helper2(table), expected)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("shown as stored", logs.output[0])


# #############################################################################
# Test_example_cell3_1_load_m3_comparisons
# #############################################################################


class Test_example_cell3_1_load_m3_comparisons(hunitest.TestCase):
    """
    Test `tukey_utils.example_cell3_1_load_m3_comparisons()`.
    """

    def test1(self) -> None:
        """
        Test that the primary row shows the policy's and the rule's own scores.

        The committed summary holds -0.2752 for the policy and -0.4133 for the
        prototype's rule; the table rounds to 3 decimals.
        """
        # Prepare inputs.
        path = "results/m3/confirmatory.json"
        # Prepare outputs.
        expected = "proto_scripted (primary): policy -0.275, comparator -0.413"
        # Run test.
        with hsystem.cd(_PROJECT_DIR):
            table = utils.example_cell3_1_load_m3_comparisons(path)
        # Check outputs.
        row = table.iloc[0]
        actual = (
            f"{row['comparator']}: policy {row['policy_score']}, "
            f"comparator {row['comparator_score']}"
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_example_cell3_4_load_m3_ablations
# #############################################################################


class Test_example_cell3_4_load_m3_ablations(hunitest.TestCase):
    """
    Test `tukey_utils.example_cell3_4_load_m3_ablations()`.
    """

    def test1(self) -> None:
        """
        Test that a variant's row shows its score and the rule's own score.

        The committed report holds -0.2739 for the main recipe and -0.4151
        for the prototype's rule; the table rounds to 3 decimals.
        """
        # Prepare inputs.
        paths = {"main": "results/m3/dev_main.json"}
        # Prepare outputs.
        expected = "main: score -0.274, rule_score -0.415"
        # Run test.
        with hsystem.cd(_PROJECT_DIR):
            table = utils.example_cell3_4_load_m3_ablations(paths)
        # Check outputs.
        row = table.iloc[0]
        actual = (
            f"{row['variant']}: score {row['score']}, "
            f"rule_score {row['rule_score']}"
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_cell4_1_describe_policy
# #############################################################################


class Test_cell4_1_describe_policy(hunitest.TestCase):
    """
    Test `tukey_utils.cell4_1_describe_policy()`.
    """

    def helper(self, toolset: str) -> str:
        """
        Describe a small policy for 6 variables, without its parameter count.

        :param toolset: tool set of the policy
        :return: one "quantity: value" line per row
        """
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8, toolset=toolset)
        table = utils.cell4_1_describe_policy(policy, 6)
        rows = table[table["quantity"] != "parameters"]
        text = "\n".join(f"{q}: {v}" for q, v in zip(rows.quantity, rows.value))
        return text

    def test1(self) -> None:
        """
        Test that 6 variables give 268 candidates, STOP included.

        150 CI tests (15 pairs, 4 + 6 conditioning sets), 90 regressions
        (6 targets, 5 + 10 predictor sets), 15 LiNGAM tests, 6 + 6 node tools.
        """
        # Prepare outputs.
        expected = """
        tool set: m3
        node features: 12
        pair features: 20
        global features: 10
        candidates: ci_test: 150
        candidates: lingam_dir: 15
        candidates: nongauss: 6
        candidates: regress: 90
        candidates: stop: 1
        candidates: variance: 6
        """
        # Run test.
        actual = self.helper("m3")
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True)

    def test2(self) -> None:
        """
        Test that the Milestone 4 tool set adds 3 pair features and 15 calls.
        """
        # Prepare outputs.
        expected = """
        tool set: m4
        node features: 12
        pair features: 23
        global features: 10
        candidates: ci_test: 150
        candidates: lingam_dir: 15
        candidates: mutual_info: 15
        candidates: nongauss: 6
        candidates: regress: 90
        candidates: stop: 1
        candidates: variance: 6
        """
        # Run test.
        actual = self.helper("m4")
        # Check outputs.
        self.assert_equal(actual, expected, dedent=True)


# #############################################################################
# Test_cell4_2_play_policy
# #############################################################################


class Test_cell4_2_play_policy(hunitest.TestCase):
    """
    Test `tukey_utils.cell4_2_play_policy()`.
    """

    def test1(self) -> None:
        """
        Test that the policy plays the calls of a greedy agent.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8)
        cfg = tenv.GraphConfig(family="linear_exp", n_nodes=4, n_edges=4)
        inst = tenv.sample_instance(cfg, 0)
        budget = 5
        # Prepare outputs.
        env = tenv.TukeyEnv(cfg, budget=budget)
        agent = tpolic.PolicyAgent(policy, greedy=True)
        _, history = tscrip.run_episode(env, agent, seed=0)
        expected = [(action.kind, action.args) for action in history]
        # Run test.
        calls, _ = utils.cell4_2_play_policy(policy, inst, budget)
        # Check outputs.
        actual = list(zip(calls["tool"], calls["args"]))
        self.assertEqual(actual, expected)


# #############################################################################
# Test_cell4_4_budget_curve
# #############################################################################


class Test_cell4_4_budget_curve(hunitest.TestCase):
    """
    Test `tukey_utils.cell4_4_budget_curve()`.
    """

    def test1(self) -> None:
        """
        Test that each budget is the fraction of the matched budget, rounded.
        """
        # Prepare inputs.
        torch.manual_seed(0)
        policy = tpolic.TukeyPolicy(hidden=8)
        cfg = tenv.GraphConfig(family="linear_exp", n_nodes=4, n_edges=4)
        inst = tenv.sample_instance(cfg, 0)
        b_match = 20.0
        fractions = [0.0, 0.25, 0.5]
        # Run test.
        table = utils.cell4_4_budget_curve(policy, inst, b_match, fractions)
        # Check outputs.
        self.assertEqual(table["budget"].tolist(), [0, 5, 10])


# #############################################################################
# Test_example_cell4_2_load_curriculum
# #############################################################################


class Test_example_cell4_2_load_curriculum(hunitest.TestCase):
    """
    Test `tukey_utils.example_cell4_2_load_curriculum()`.
    """

    def test1(self) -> None:
        """
        Test that an interval names the arm it favours, by measure.

        A higher score favours the curriculum and a higher SHD the other arm;
        an interval that contains or touches 0 favours neither.
        """
        # Prepare inputs.
        intervals = {
            ("main", "score"): [0.01, 0.03],
            ("nonlinear", "score"): [-0.03, -0.01],
            ("size_15", "score"): [-0.01, 0.01],
            ("star_8", "score"): [0.0, 0.02],
            ("conf_observed", "shd_target"): [0.4, 0.6],
            ("chain_8", "shd_target"): [-0.6, -0.4],
        }
        report = {
            "curriculum_vs_none": {
                suite: {
                    measure: {
                        "mean": (low + high) / 2,
                        "ci": [low, high],
                        "n_graphs": 200,
                    }
                }
                for (suite, measure), (low, high) in intervals.items()
            }
        }
        path = os.path.join(self.get_scratch_space(), "report.json")
        with open(path, "w") as file:
            json.dump(report, file)
        # Prepare outputs.
        expected = (
            "chain_8 shd_target: curriculum; "
            "conf_observed shd_target: no curriculum; "
            "main score: curriculum; "
            "nonlinear score: no curriculum; "
            "size_15 score: neither; "
            "star_8 score: neither"
        )
        # Run test.
        table = utils.example_cell4_2_load_curriculum(path)
        # Check outputs.
        actual = "; ".join(
            sorted(
                f"{row['suite']} {row['measure']}: {row['favours']}"
                for _, row in table.iterrows()
            )
        )
        self.assert_equal(actual, expected)


# #############################################################################
# Test_example_cell4_5_load_confounding
# #############################################################################


class Test_example_cell4_5_load_confounding(hunitest.TestCase):
    """
    Test `tukey_utils.example_cell4_5_load_confounding()`.
    """

    def test1(self) -> None:
        """
        Test that a row shows only the flags its agent's records can hold.

        A policy calls tools and emits edges; PC emits edges without tool
        calls; FCI's records hold neither tool calls nor an edge list.
        """
        # Prepare inputs.
        report = {
            "tables": {
                "conf_observed": {
                    "m3": {
                        "t1_t2_adjacent": {"mean": 0.1},
                        "tested_t1_t2_given_u": {"mean": 1.0},
                    },
                    "pc": {
                        "t1_t2_adjacent": {"mean": 0.05},
                        "tested_t1_t2_given_u": {"mean": 0.0},
                    },
                    "fci": {
                        "t1_t2_adjacent": {"mean": 0.0},
                        "tested_t1_t2_given_u": {"mean": 0.0},
                    },
                }
            }
        }
        path = os.path.join(self.get_scratch_space(), "report.json")
        with open(path, "w") as file:
            json.dump(report, file)
        # Prepare outputs.
        expected = (
            "m3: adjacent 0.1, tested 1.0; "
            "pc: adjacent 0.05, tested nan; "
            "fci: adjacent nan, tested nan"
        )
        # Run test.
        table = utils.example_cell4_5_load_confounding(path)
        # Check outputs.
        actual = "; ".join(
            f"{row['agent']}: adjacent {row['t1_t2_adjacent']}, "
            f"tested {row['tested_t1_t2_given_u']}"
            for _, row in table.iterrows()
        )
        self.assert_equal(actual, expected)
