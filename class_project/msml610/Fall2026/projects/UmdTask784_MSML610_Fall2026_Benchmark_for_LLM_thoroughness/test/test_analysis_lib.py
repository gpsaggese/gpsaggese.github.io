import json
import logging
import math
import os
import tempfile

import analysis_lib as analib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _row(rule, n, n_lines, seed, hits, missed, model="m", doc_lines=100):
    """
    Return one fake list-mode result row.
    """
    return {
        "status": "ok",
        "key": f"{model}-{rule}-{n}-{n_lines}-{seed}",
        "mode": "list",
        "fmt": None,
        "rule": rule,
        "model": model,
        "n": n,
        "L": n_lines,
        "seed": seed,
        "n_sites": len(hits) + len(missed),
        "hit_lines": hits,
        "missed_lines": missed,
        "fp_lines": [],
        "recall": len(hits) / (len(hits) + len(missed)),
        "fp_rate": 0.0,
        "truncated": False,
        "doc_lines": doc_lines,
    }


def _load(tmp, rows):
    """
    Write rows to a JSONL file and load them like a real run.
    """
    path = os.path.join(tmp, "rows.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    return analib.load_results(path)


def _grid_rows():
    """
    Return rows for two rules, two N and two L, 2 documents per cell.
    """
    rows = []
    for rule in ("bare_except", "docstring_params"):
        for n in (2, 4):
            for n_lines in (5000, 40000):
                for seed in (0, 1):
                    missed = [90] if n_lines == 40000 and seed == 1 else []
                    hits = [10 * (i + 1) for i in range(n - len(missed))]
                    rows.append(_row(rule, n, n_lines, seed, hits, missed))
    return rows


# #############################################################################
# Test_bootstrap_mean_ci
# #############################################################################


class Test_bootstrap_mean_ci(hunitest.TestCase):
    """
    Test the bootstrap interval of a mean.
    """

    def test1(self) -> None:
        """
        Test equal values, two values, the seed, and an empty input.
        """
        self.assertEqual(analib.bootstrap_mean_ci([1.0] * 5), (1.0, 1.0, 1.0))
        mean, low, high = analib.bootstrap_mean_ci([0.0, 1.0])
        self.assertEqual((mean, low, high), (0.5, 0.0, 1.0))
        values = [0.2, 0.5, 0.9, 1.0, 0.7]
        self.assertEqual(
            analib.bootstrap_mean_ci(values), analib.bootstrap_mean_ci(values)
        )
        self.assertTrue(all(math.isnan(x) for x in analib.bootstrap_mean_ci([])))


# #############################################################################
# Test_summarize_by_length
# #############################################################################


class Test_summarize_by_length(hunitest.TestCase):
    """
    Test the E1 table.
    """

    def test1(self) -> None:
        """
        Test the mean, the interval, and the summed sites and misses.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            rows = [
                _row("bare_except", 2, 5000, 0, [10, 20], []),
                _row("bare_except", 2, 5000, 1, [10], [90]),
            ]
            df = _load(tmp, rows)
            # Run test.
            table = analib.summarize_by_length(df)
        # Check outputs.
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual(row["docs"], 2)
        self.assertEqual(row["recall"], 0.75)
        self.assertEqual((row["recall_low"], row["recall_high"]), (0.5, 1.0))
        self.assertEqual((row["sites"], row["missed"]), (4, 1))


# #############################################################################
# Test_miss_position_table
# #############################################################################


class Test_miss_position_table(hunitest.TestCase):
    """
    Test the sites and misses per tenth of the document.
    """

    def test1(self) -> None:
        """
        Test where sites fall, the last line in the last tenth, and recall.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            rows = [_row("bare_except", 4, 5000, 0, [5, 50], [95, 100])]
            df = _load(tmp, rows)
            # Run test.
            table = analib.miss_position_table(df).set_index("tenth")
        # Check outputs.
        self.assertEqual(table.loc[1, "sites"], 1)
        self.assertEqual(table.loc[6, "sites"], 1)
        self.assertEqual(table.loc[10, "sites"], 2)
        self.assertEqual(table.loc[10, "missed"], 2)
        self.assertEqual(table.loc[10, "recall"], 0.0)
        self.assertEqual(int(table["sites"].sum()), 4)


# #############################################################################
# Test_plots
# #############################################################################


class Test_plots(hunitest.TestCase):
    """
    Test that the E1 plots are written, and the one-model check.
    """

    def test1(self) -> None:
        """
        Test both plots on a small grid.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            df = _load(tmp, _grid_rows())
            recall_png = os.path.join(tmp, "recall.png")
            miss_png = os.path.join(tmp, "misses.png")
            # Run test.
            summary = analib.plot_recall_vs_length(df, recall_png, "test")
            misses = analib.plot_miss_positions(df, miss_png, "test")
            # Check outputs.
            self.assertGreater(os.path.getsize(recall_png), 0)
            self.assertGreater(os.path.getsize(miss_png), 0)
        self.assertEqual(len(summary), 8)
        self.assertEqual(set(misses["L"]), {40000})
        self.assertEqual(int(misses["missed"].sum()), 4)

    def test2(self) -> None:
        """
        Test that rows from two models are refused.
        """
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                _row("bare_except", 2, 5000, 0, [10, 20], [], model="a"),
                _row("bare_except", 2, 5000, 0, [10, 20], [], model="b"),
            ]
            df = _load(tmp, rows)
            with self.assertRaises(ValueError):
                analib.plot_recall_vs_length(df, os.path.join(tmp, "x.png"), "t")


# #############################################################################
# Test_rotation
# #############################################################################


def _rotation_rows():
    """
    Return a plain row and its rotated copy (100 lines, cut at line 61).

    Plain: sites 10, 70, 90, only 10 found. Rotated: 70 and 90 are now lines
    10 and 30 and are found, 10 is now line 50 and is missed.
    """
    plain = _row("bare_except", 3, 40000, 0, [10], [70, 90])
    rotated = _row("bare_except", 3, 40000, 0, [10, 30], [50])
    rotated.update({"key": "rotated", "rotate": 0.4, "rotate_cut": 61})
    return [plain, rotated]


class Test_rotation(hunitest.TestCase):
    """
    Test matching rotated documents to plain ones (E2).
    """

    def test1(self) -> None:
        """
        Test the per-site table, the summary and the variant task names.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            df = _load(tmp, _rotation_rows())
            # Run test.
            table = analib.rotation_table(df).set_index("line")
            summary = analib.summarize_rotation(table.reset_index())
        # Check outputs.
        self.assertEqual(sorted(df["task"]), ["list", "list, rotated 0.4"])
        self.assertEqual(table.loc[10, "moved"], "to the back")
        self.assertEqual(
            (table.loc[10, "hit_before"], table.loc[10, "hit_after"]),
            (True, False),
        )
        self.assertEqual(table.loc[70, "moved"], "to the front")
        self.assertAlmostEqual(table.loc[70, "position_after"], 0.1)
        rows = summary.set_index("moved")
        self.assertEqual(rows.loc["to the front", "sites"], 2)
        self.assertEqual(rows.loc["to the front", "recall_after"], 1.0)
        self.assertEqual(rows.loc["to the front", "missed_then_found"], 2)
        self.assertEqual(rows.loc["to the back", "found_then_missed"], 1)

    def test2(self) -> None:
        """
        Test the plot, and that rows without a rotated run are refused.
        """
        with tempfile.TemporaryDirectory() as tmp:
            df = _load(tmp, _rotation_rows())
            png = os.path.join(tmp, "rotation.png")
            analib.plot_rotation(df, png, "test")
            self.assertGreater(os.path.getsize(png), 0)
            with self.assertRaises(ValueError):
                analib.rotation_table(df[df["rotate"].isna()])


# #############################################################################
# Test_effort_and_chunking
# #############################################################################


def _effort_rows():
    """
    Return E1-style rows (default effort) and E3 rows at low and high.
    """
    rows = []
    for level, recall_hits in ((None, 3), ("low", 2), ("high", 4)):
        for seed in (0, 1):
            row = _row(
                "bare_except",
                4,
                40000,
                seed,
                list(range(1, recall_hits + 1)),
                list(range(50, 50 + 4 - recall_hits)),
                model="claude-haiku-5-5",
            )
            row.update(
                {
                    "key": f"{level}-{seed}",
                    "effort": level,
                    "input_tokens": 700000,
                    "output_tokens": 1000 * recall_hits,
                    "reasoning_tokens": 900 * recall_hits,
                }
            )
            rows.append(row)
    return rows


class Test_effort_and_chunking(hunitest.TestCase):
    """
    Test the E3 and E4 tables, prices and plots.
    """

    def test1(self) -> None:
        """
        Test effort levels in order, default effort as medium, thinking.
        """
        with tempfile.TemporaryDirectory() as tmp:
            df = _load(tmp, _effort_rows())
            table = analib.effort_table(df)
            png = os.path.join(tmp, "effort.png")
            analib.plot_effort(df, png, "test")
            self.assertGreater(os.path.getsize(png), 0)
        self.assertEqual(list(table["effort"]), ["low", "medium", "high"])
        self.assertEqual(list(table["recall"]), [0.5, 0.75, 1.0])
        self.assertEqual(list(table["thinking_mean"]), [1800, 2700, 3600])
        self.assertIn("list, effort low", set(df["task"]))

    def test2(self) -> None:
        """
        Test the price step and a chunked row priced piece by piece.
        """
        self.assertAlmostEqual(
            analib.call_cost("claude-haiku-5-5", 700000, 10000), 0.375
        )
        self.assertAlmostEqual(
            analib.call_cost("claude-haiku-5-5", 90000, 1000), 0.0095
        )
        self.assertIsNone(analib.call_cost("m", 1, 1))

    def test3(self) -> None:
        """
        Test matching a chunked document to its single call, and the plot.
        """
        single = _row(
            "bare_except",
            4,
            40000,
            0,
            [10, 20],
            [70, 90],
            model="claude-haiku-5-5",
        )
        single.update({"input_tokens": 700000, "output_tokens": 10000})
        pieces = _row(
            "bare_except",
            4,
            40000,
            0,
            [10, 20, 70],
            [90],
            model="claude-haiku-5-5",
        )
        pieces.update(
            {
                "key": "pieces",
                "chunk_lines": 4000,
                "n_pieces": 2,
                "pieces_unparsed": 0,
                "input_tokens": 180000,
                "output_tokens": 2000,
                "piece_input_tokens": [90000, 90000],
                "piece_output_tokens": [1000, 1000],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            df = _load(tmp, [single, pieces])
            table = analib.chunk_table(df)
            png = os.path.join(tmp, "chunking.png")
            summary = analib.plot_chunking(df, png, "test")
            self.assertGreater(os.path.getsize(png), 0)
        row = table.iloc[0]
        self.assertEqual(
            (row["recall_single"], row["recall_pieces"]), (0.5, 0.75)
        )
        self.assertAlmostEqual(row["cost_single"], 0.375)
        self.assertAlmostEqual(row["cost_pieces"], 0.019)
        self.assertEqual(int(summary["docs"].iloc[0]), 1)
