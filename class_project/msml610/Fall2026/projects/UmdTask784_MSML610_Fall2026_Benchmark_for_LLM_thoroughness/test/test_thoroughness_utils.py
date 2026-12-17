import csv
import json
import logging
import os
import tempfile

import inject_lib as injlib
import llm_client as llmcli
import pandas as pd
import score_lib as scolib
import thoroughness_utils as thouti

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _row(hits, missed, doc_lines=100, task="list", **extra):
    """
    Return one fake answered result row.
    """
    row = {
        "status": "ok",
        "task": task,
        "model": "m",
        "n": len(hits) + len(missed),
        "L": doc_lines,
        "doc_lines": doc_lines,
        "hit_lines": hits,
        "missed_lines": missed,
        "recall": len(hits) / (len(hits) + len(missed)),
    }
    row.update(extra)
    return row


# #############################################################################
# Test_saved_files
# #############################################################################


class Test_saved_files(hunitest.TestCase):
    """
    Test finding the saved result files of an experiment.
    """

    def test1(self) -> None:
        """
        Test that every E1 to E4 file is committed in `saved_results/`.
        """
        # Run test.
        found = {
            experiment: thouti.saved_files(experiment)
            for experiment in thouti.EXPERIMENT_FILES
        }
        # Check outputs.
        for experiment, names in thouti.EXPERIMENT_FILES.items():
            self.assertEqual(len(found[experiment]), len(names), experiment)

    def test2(self) -> None:
        """
        Test that team files are found by pattern and others are skipped.
        """
        # Prepare inputs.
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a1_sonnet.jsonl", "a1_qwen.jsonl", "notes.jsonl"):
                with open(os.path.join(tmp, name), "w", encoding="utf-8"):
                    pass
            # Run test.
            paths = thouti.saved_files("A1", saved_dir=tmp)
            missing = thouti.saved_files("B1", saved_dir=tmp)
        # Check outputs.
        names = [os.path.basename(path) for path in paths]
        self.assertEqual(names, ["a1_qwen.jsonl", "a1_sonnet.jsonl"])
        self.assertEqual(missing, [])

    def test3(self) -> None:
        """
        Test that an unknown experiment raises.
        """
        with self.assertRaises(ValueError):
            thouti.saved_files("E9")


# #############################################################################
# Test_list_saved
# #############################################################################


class Test_list_saved(hunitest.TestCase):
    """
    Test the table of saved result files.
    """

    def test1(self) -> None:
        """
        Test rows and list prices of the committed files.
        """
        # Run test.
        table = thouti.list_saved()
        # Check outputs.
        by_file = table.set_index("file")
        self.assertEqual(by_file.loc["e2_rotate.jsonl", "rows"], 5)
        self.assertEqual(by_file.loc["e4_bare.jsonl", "rows"], 10)
        # Only models in the price table have a price (Haiku for E1 to E4).
        haiku = table[table["experiment"].isin(list(thouti.EXPERIMENT_FILES))]
        self.assertTrue((haiku["list price ($)"] > 0).all())


# #############################################################################
# Test_show_lines
# #############################################################################


class Test_show_lines(hunitest.TestCase):
    """
    Test the numbered lines shown around a site.
    """

    def test1(self) -> None:
        """
        Test the window, the numbers and the mark.
        """
        # Prepare inputs.
        text = "\n".join(f"line {i}" for i in range(1, 11))
        # Run test.
        out = thouti.show_lines(text, 5, before=1, after=1, marks=[5])
        # Check outputs.
        expected = "        4  line 4\n>>      5  line 5\n        6  line 6"
        self.assert_equal(out, expected)

    def test2(self) -> None:
        """
        Test that the window stops at the first and last lines.
        """
        # Prepare inputs.
        text = "a\nb\nc"
        # Run test.
        out = thouti.show_lines(text, 1, before=5, after=5)
        # Check outputs.
        self.assertEqual(len(out.split("\n")), 3)


# #############################################################################
# Test_recall_by_half
# #############################################################################


class Test_recall_by_half(hunitest.TestCase):
    """
    Test recall in the two halves of the documents.
    """

    def test1(self) -> None:
        """
        Test counts per half, with the middle line in the first half.
        """
        # Prepare inputs.
        df = pd.DataFrame(
            [
                _row([10, 50], [90]),
                _row([60, 70], [20, 80]),
            ]
        )
        # Run test.
        table = thouti.recall_by_half(df)
        # Check outputs.
        row = table.iloc[0]
        self.assertEqual(row["sites, first half"], 3)
        self.assertEqual(row["misses, first half"], 1)
        self.assertEqual(row["sites, second half"], 4)
        self.assertEqual(row["misses, second half"], 2)
        self.assertEqual(row["recall, second half"], 0.5)


# #############################################################################
# Test_calibration_table
# #############################################################################


class Test_calibration_table(hunitest.TestCase):
    """
    Test the first look at the B1 self-reports.
    """

    def test1(self) -> None:
        """
        Test the shares and the confidence gap of one cell.
        """
        # Prepare inputs.
        common = {"self_report": True}
        df = pd.DataFrame(
            [
                _row(
                    [1, 2],
                    [],
                    n_listed=2,
                    sr_count=2,
                    sr_checked_all=True,
                    sr_confidence=90,
                    **common,
                ),
                _row(
                    [1],
                    [2],
                    n_listed=1,
                    sr_count=2,
                    sr_checked_all=False,
                    sr_confidence=70,
                    **common,
                ),
            ]
        )
        # Run test.
        table = thouti.calibration_table(df)
        # Check outputs.
        row = table.iloc[0]
        self.assertEqual(row["docs"], 2)
        self.assertEqual(row["count = own list"], 0.5)
        self.assertEqual(row["says checked all"], 0.5)
        self.assertEqual(row["recall when it says so"], 1.0)
        self.assertEqual(row["mean confidence"], 80.0)
        self.assertAlmostEqual(row["confidence / 100 - recall"], 0.05)

    def test2(self) -> None:
        """
        Test that rows without a self-report raise.
        """
        with self.assertRaises(ValueError):
            thouti.calibration_table(pd.DataFrame([_row([1], [])]))


# #############################################################################
# Test_validity_scores
# #############################################################################


class Test_validity_scores(hunitest.TestCase):
    """
    Test reading the B2 key and label files.
    """

    def test1(self) -> None:
        """
        Test that a missing key gives None.
        """
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(thouti.validity_scores("bare_except", tmp))

    def test2(self) -> None:
        """
        Test accuracy and agreement from one key and two label files.
        """
        # Prepare inputs.
        key = [("BE01", "added", "natural"), ("BE02", "real", "real")]
        labels = {
            "ann": [("BE01", "added"), ("BE02", "real")],
            "bob": [("BE01", "real"), ("BE02", "real")],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with open(
                os.path.join(tmp, "key_bare_except.csv"), "w", newline=""
            ) as f:
                writer = csv.writer(f)
                writer.writerow(["id", "truth", "kind"])
                writer.writerows(key)
            for rater, rows in labels.items():
                path = os.path.join(tmp, f"labels_bare_except_{rater}.csv")
                with open(path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["id", "label"])
                    writer.writerows(rows)
            # Run test.
            accuracy, agreement = thouti.validity_scores("bare_except", tmp)
        # Check outputs.
        overall = accuracy[accuracy["kind"] == "all"].set_index("rater")
        self.assertEqual(overall.loc["ann", "accuracy"], 1.0)
        self.assertEqual(overall.loc["bob", "accuracy"], 0.5)
        self.assertEqual(len(agreement), 1)


# #############################################################################
# Test_demo_client
# #############################################################################


class Test_demo_client(hunitest.TestCase):
    """
    Test that the saved demo answer matches the demo document.
    """

    def test1(self) -> None:
        """
        Test that the demo request is answered offline and scores 1.0.
        """
        # Prepare inputs.
        demo = thouti.DEMO
        corpus = injlib.load_corpus(rule=demo["rule"])
        doc = injlib.make_document(
            corpus, demo["n"], demo["n_lines"], demo["seed"], rule=demo["rule"]
        )
        req = llmcli.LLMRequest(
            provider=demo["provider"],
            model=demo["model"],
            prompt=scolib.build_prompt(doc, "list", rule=demo["rule"]),
            max_tokens=demo["max_tokens"],
        )
        # Run test.
        resp = thouti.demo_client().complete(req)
        score = scolib.score_answer(doc, resp.text, "list", rule=demo["rule"])
        # Check outputs.
        self.assertTrue(resp.cached)
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.fp_lines, [])

    def test2(self) -> None:
        """
        Test that a request missing from the demo cache raises.
        """
        # Prepare inputs.
        req = llmcli.LLMRequest(
            provider="anthropic", model="claude-haiku-5-5", prompt="hello"
        )
        # Run test and check output.
        with self.assertRaises(KeyError):
            thouti.demo_client().complete(req)


# #############################################################################
# Test_saved_rows
# #############################################################################


class Test_saved_rows(hunitest.TestCase):
    """
    Test that the committed rows reproduce the numbers in the research doc.
    """

    def test1(self) -> None:
        """
        Test E1 recall of bare except at 40,000 lines and N = 100.
        """
        # Run test.
        df = thouti.load_experiments("E1")
        cell = df[(df["task"] == "list") & (df["L"] == 40000) & (df["n"] == 100)]
        # Check outputs.
        self.assertEqual(len(cell), 5)
        self.assertAlmostEqual(cell["recall"].mean(), 0.762)

    def test2(self) -> None:
        """
        Test that no saved row holds a path from the machine that ran it.
        """
        # Run test.
        texts = []
        for experiment in thouti.EXPERIMENT_FILES:
            for path in thouti.saved_files(experiment):
                with open(path, encoding="utf-8") as f:
                    texts.append(f.read())
        # Check outputs.
        for text in texts:
            self.assertNotIn("/Users/", text)
            self.assertNotIn("/home/", text)
            json.loads(text.splitlines()[0])
