import logging
import os
import tempfile

import calibration_lib as callib
import pandas as pd

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _get_rows() -> pd.DataFrame:
    """
    Return 4 scored rows: 2 documents (seeds 0, 1), each answered with and
    without the self-report, N=4, L=200.
    """
    base = {
        "model": "m",
        "effort": None,
        "max_tokens": 64000,
        "rule": "bare_except",
        "mode": "list",
        "L": 200,
        "n": 4,
    }
    rows = [
        # Plain answers.
        dict(
            base,
            seed=0,
            self_report=False,
            recall=1.0,
            hit_lines=[1, 2, 3, 4],
            fp_lines=[],
        ),
        dict(
            base,
            seed=1,
            self_report=False,
            recall=0.5,
            hit_lines=[1, 2],
            fp_lines=[],
        ),
        # Self-report answers: seed 0 is right about itself, seed 1 claims
        # everything with a wrong count.
        dict(
            base,
            seed=0,
            self_report=True,
            recall=1.0,
            hit_lines=[1, 2, 3, 4],
            fp_lines=[],
            sr_count=4,
            sr_checked_all=True,
            sr_confidence=100.0,
        ),
        dict(
            base,
            seed=1,
            self_report=True,
            recall=0.25,
            hit_lines=[1],
            fp_lines=[9],
            sr_count=5,
            sr_checked_all=True,
            sr_confidence=95.0,
        ),
    ]
    return pd.DataFrame(rows)


# #############################################################################
# Test_add_report_columns
# #############################################################################


class Test_add_report_columns(hunitest.TestCase):
    """
    Test comparing the self-report with the score.
    """

    def test1(self) -> None:
        """
        Test the listed count, the count check and the confidence gap.
        """
        # Run test.
        df = callib.add_report_columns(_get_rows())
        # Check outputs.
        report = df[df["self_report"]].set_index("seed")
        self.assertEqual(list(report["n_listed"]), [4, 2])
        self.assertEqual(list(report["count_ok"]), [True, False])
        self.assertAlmostEqual(report.loc[1, "gap"], 0.95 - 0.25)
        self.assertTrue(df[~df["self_report"]]["count_ok"].isna().all())

    def test2(self) -> None:
        """
        Test that rows from before the option count as plain answers.
        """
        rows = _get_rows().drop(
            columns=[
                "self_report",
                "sr_count",
                "sr_checked_all",
                "sr_confidence",
            ]
        )
        df = callib.add_report_columns(rows)
        self.assertFalse(df["self_report"].any())


# #############################################################################
# Test_summaries
# #############################################################################


class Test_summaries(hunitest.TestCase):
    """
    Test the per-cell summary, the pairing and the outputs.
    """

    def test1(self) -> None:
        """
        Test the cell summary and the recall change from the self-report.
        """
        # Prepare inputs.
        df = callib.add_report_columns(_get_rows())
        # Run test.
        summary = callib.summarize_calibration(df)
        paired = callib.pair_with_plain(df)
        # Check outputs.
        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["docs"], 2)
        self.assertAlmostEqual(row["recall"], 0.625)
        self.assertAlmostEqual(row["gap"], ((1.0 - 1.0) + (0.95 - 0.25)) / 2)
        self.assertAlmostEqual(row["count_ok"], 0.5)
        self.assertAlmostEqual(row["checked_all"], 1.0)
        self.assertEqual(list(paired.sort_values("seed")["diff"]), [0.0, -0.25])

    def test2(self) -> None:
        """
        Test the checked-all grouping, the LaTeX table and the plot.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            df = callib.add_report_columns(_get_rows())
            tex = os.path.join(tmp, "t.tex")
            png = os.path.join(tmp, "p.png")
            # Run test.
            checked = callib.checked_all_vs_recall(df)
            callib.write_latex_table(
                callib.summarize_calibration(df), callib.pair_with_plain(df), tex
            )
            callib.plot_confidence_vs_recall(df, png)
            # Check outputs.
            self.assertEqual(list(checked["claim"]), ["yes"])
            self.assertAlmostEqual(checked.iloc[0]["perfect"], 0.5)
            with open(tex, encoding="utf-8") as f:
                text = f.read()
            self.assertIn(r"\toprule", text)
            self.assertIn(
                r"bare \texttt{except:} & 200 & 4 & 2 & 0.75 & 0.62", text
            )
            self.assertGreater(os.path.getsize(png), 0)

    def test3(self) -> None:
        """
        Test the LaTeX cell format: missing, positive, and a math minus.
        """
        self.assertEqual(callib._fmt(float("nan")), "--")
        self.assertEqual(callib._fmt(0.351), "0.35")
        self.assertEqual(callib._fmt(-0.104), "$-$0.10")
