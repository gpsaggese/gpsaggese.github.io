import logging

import pandas as pd

import helpers.hunit_test as hunitest

from lib import findings_lib as finlib
import UmdTask667_MSML610_Fall2026_Security_Agents_utils as utils

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_get_recall_by_category
# #############################################################################


class Test_get_recall_by_category(hunitest.TestCase):
    """
    Test recall per category, including a run that reviewed only some snippets.
    """

    def test1(self) -> None:
        """
        Test a full run and a partial run, whose unreviewed category is NaN.
        """
        # Prepare inputs.
        labels = pd.DataFrame(
            {
                "snippet_id": ["SEED-001", "SAFE-001", "SEED-002", "SAFE-002"],
                "vulnerable": [True, False, True, False],
                "cwe": [89, 89, 79, 79],
                "bug_lines": [[40], [], [39], []],
                "pair_id": ["P-001", "P-001", "P-002", "P-002"],
                "owasp_2025": ["A05", "A05", "A01", "A01"],
            }
        )
        # Both agents flag only `SEED-001`.
        findings = [
            finlib.make_finding(
                snippet_id="SEED-001", agent=agent, run_id="r1", line=40, cwe=89
            )
            for agent in ("a", "b")
        ]
        findings = pd.DataFrame(findings, columns=list(finlib.FINDING_COLUMNS))
        runs = pd.DataFrame(
            [
                {"agent": "a", "run_id": "r1"},
                {
                    "agent": "b",
                    "run_id": "r1",
                    "snippet_ids": ["SEED-001", "SAFE-001"],
                },
            ]
        )
        # Run test.
        recall = utils.get_recall_by_category(labels, findings, runs)
        # Check outputs.
        actual = recall.to_string()
        expected = """
        a/r1  b/r1
        owasp_2025
        A01   0.0   NaN
        A05   1.0   1.0
        """
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)


# #############################################################################
# Test_get_flagged_by_run
# #############################################################################


class Test_get_flagged_by_run(hunitest.TestCase):
    """
    Test the flagged snippets per run, including a run with unreviewed snippets.
    """

    def test1(self) -> None:
        """
        Test that a snippet a run did not review is `<NA>`, not "not flagged".
        """
        # Prepare inputs.
        labels = pd.DataFrame(
            {
                "snippet_id": ["SEED-001", "SAFE-001"],
                "vulnerable": [True, False],
                "type": ["seeded", "secure"],
                "cwe": [89, 89],
                "bug_lines": [[40], []],
                "pair_id": ["P-001", "P-001"],
            }
        )
        findings = pd.DataFrame(
            [
                finlib.make_finding(
                    snippet_id="SEED-001", agent="a", run_id="r1", line=40, cwe=89
                )
            ],
            columns=list(finlib.FINDING_COLUMNS),
        )
        runs = pd.DataFrame(
            [
                {"agent": "a", "run_id": "r1"},
                {"agent": "b", "run_id": "r1", "snippet_ids": ["SEED-001"]},
            ]
        )
        # Run test.
        flagged = utils.get_flagged_by_run(labels, findings, runs)
        # Check outputs.
        self.assertEqual(flagged["a/r1"].tolist(), [True, False])
        self.assertEqual(flagged.loc["SEED-001", "b/r1"], False)
        self.assertTrue(pd.isna(flagged.loc["SAFE-001", "b/r1"]))



# #############################################################################
# Test_select_paper_runs
# #############################################################################


class Test_select_paper_runs(hunitest.TestCase):
    """
    Test the choice of the paper configurations among all runs.
    """

    def test1(self) -> None:
        """
        Test that smoke runs are dropped and the paper order is kept.
        """
        # Prepare inputs.
        runs = pd.DataFrame(
            [
                {"agent": "plain_llm", "run_id": "smoke"},
                {"agent": "semgrep", "run_id": "r1"},
                {"agent": "bandit", "run_id": "r1"},
            ]
        )
        # Run test.
        actual = utils.select_paper_runs(runs)
        # Check outputs.
        self.assertEqual(actual["name"].tolist(), ["Bandit", "Semgrep"])


# #############################################################################
# Test_make_fake_client
# #############################################################################


class Test_make_fake_client(hunitest.TestCase):
    """
    Test the stand-in model client.
    """

    def test1(self) -> None:
        """
        Test that the answers are replayed in order.
        """
        # Prepare inputs.
        client = utils.make_fake_client(["a", "b"])
        # Run test.
        create = client.chat.completions.create
        actual = [create(model="m").choices[0].message.content for _ in range(2)]
        # Check outputs.
        self.assertEqual(actual, ["a", "b"])
