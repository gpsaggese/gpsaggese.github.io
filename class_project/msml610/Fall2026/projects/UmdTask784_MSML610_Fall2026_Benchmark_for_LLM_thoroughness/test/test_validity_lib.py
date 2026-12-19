import json
import logging
import os
import tempfile
import textwrap

import inject_lib as injlib
import llm_client as llmcli
import validity_lib as vallib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


# A clean file: `parse` has a natural host, `double` only wrappable lines.
_CLEAN_BARE = textwrap.dedent(
    """\
    def parse{i}(x):
        try:
            y = int(x)
        except ValueError:
            y = 0
        return y


    def double{i}(x):
        a = x + 1
        b = a * 2
        return b
    """
)
# A file with a real bare `except:` on line 4.
_REAL_BARE = textwrap.dedent(
    """\
    def load{i}(path):
        try:
            return open(path).read()
        except:
            return None
    """
)
# A documented function that mentions all its parameters.
_CLEAN_DOC = textwrap.dedent(
    '''\
    def area{i}(width, height):
        """
        Return the area of a rectangle.

        :param width: the width
        :param height: the height
        """
        return width * height
    '''
)
# A real violation: `factor` is not in the docstring.
_REAL_DOC = textwrap.dedent(
    '''\
    def scale{i}(value, factor):
        """
        Return the value scaled.

        :param value: the value
        """
        return value * factor
    '''
)
_BARE_KINDS = {"natural": 2, "synthetic": 2, "real": 4}
_DOC_KINDS = {"added_param": 3, "real": 3}


def _bare_inputs():
    corpus = [
        (f"file{i}.py", injlib.split_top_level_chunks(_CLEAN_BARE.format(i=i)))
        for i in range(8)
    ]
    real = [(f"real{i}.py", _REAL_BARE.format(i=i)) for i in range(6)]
    return corpus, real


def _doc_inputs():
    corpus = [
        (f"file{i}.py", injlib.split_top_level_chunks(_CLEAN_DOC.format(i=i)))
        for i in range(6)
    ]
    real = [(f"real{i}.py", _REAL_DOC.format(i=i)) for i in range(6)]
    return corpus, real


class _FakeJudge:
    """
    Answer every prompt with the label "real".
    """

    def __init__(self) -> None:
        self.calls = 0
        self.last_prompt = ""

    def __call__(self, req: llmcli.LLMRequest) -> llmcli.LLMResponse:
        self.calls += 1
        self.last_prompt = req.prompt
        return llmcli.LLMResponse(
            text="It looks like normal code.\nLABEL: real",
            input_tokens=len(req.prompt),
            output_tokens=10,
            reasoning_tokens=None,
            stop_reason="end",
            served_model=req.model,
            latency_s=0.0,
            created_at="2026-12-11T00:00:00+00:00",
        )


# #############################################################################
# Test_render_piece
# #############################################################################


class Test_render_piece(hunitest.TestCase):
    """
    Test the piece shown around a violation.
    """

    def test1(self) -> None:
        """
        Test 6 lines on each side, the gutter and the removed indentation.
        """
        # Prepare inputs.
        rows = "".join(f"    x{i} = {i}\n" for i in range(1, 21))
        chunk = "class A:\n" + rows
        # Run test.
        lines = vallib.render_piece(chunk, 11, "bare_except").splitlines()
        # Check outputs.
        self.assertEqual(len(lines), 13)
        self.assertEqual(lines[0], "   x4 = 4")
        self.assertEqual(lines[6], ">> x10 = 10")

    def test2(self) -> None:
        """
        Test that a long docstring is cut after 25 lines with a "..." line.
        """
        # Prepare inputs.
        body = "".join(f"    line {i}\n" for i in range(40))
        chunk = f'def f(a):\n    """\n{body}    """\n    return a\n'
        # Run test.
        lines = vallib.render_piece(chunk, 1, "docstring_params").splitlines()
        # Check outputs.
        self.assertEqual(len(lines), 26)
        self.assertEqual(lines[0], ">> def f(a):")
        self.assertEqual(lines[-1].strip(), "...")


# #############################################################################
# Test_find_real_sites
# #############################################################################


class Test_find_real_sites(hunitest.TestCase):
    """
    Test finding real violations chunk by chunk.
    """

    def test1(self) -> None:
        """
        Test that a violation comes with its chunk and its line in the file.
        """
        # Prepare inputs.
        source = "x = 1\n\n\n" + _REAL_BARE.format(i=0)
        # Run test.
        sites = vallib.find_real_sites([("a.py", source)], "bare_except")
        # Check outputs.
        self.assertEqual(len(sites), 1)
        path, chunk, line, file_line = sites[0]
        self.assertEqual((path, line, file_line), ("a.py", 4, 7))
        self.assertTrue(chunk.startswith("def load0"))


# #############################################################################
# Test_build_items
# #############################################################################


class Test_build_items(hunitest.TestCase):
    """
    Test building the items of a sheet.
    """

    def test1(self) -> None:
        """
        Test the bare_except kinds, the one marked line, truths and ids.
        """
        # Prepare inputs.
        corpus, real = _bare_inputs()
        # Run test.
        items = vallib.build_items(
            "bare_except", 0, corpus, real, kinds=_BARE_KINDS
        )
        # Check outputs.
        kinds = sorted(item.kind for item in items)
        expected = ["natural"] * 2 + ["real"] * 4 + ["synthetic"] * 2
        self.assertEqual(kinds, expected)
        self.assertEqual(
            [item.id for item in items], [f"BE{i:02d}" for i in range(1, 9)]
        )
        for item in items:
            marked = [x for x in item.code.splitlines() if x.startswith(">> ")]
            self.assertEqual(len(marked), 1)
            self.assertEqual(marked[0][3:].strip(), "except:")
            self.assertEqual(
                item.truth, "real" if item.kind == "real" else "added"
            )

    def test2(self) -> None:
        """
        Test that the same seed gives the same items and another seed doesn't.
        """
        # Prepare inputs.
        corpus, real = _bare_inputs()
        # Run test.
        first = vallib.build_items(
            "bare_except", 0, corpus, real, kinds=_BARE_KINDS
        )
        again = vallib.build_items(
            "bare_except", 0, corpus, real, kinds=_BARE_KINDS
        )
        other = vallib.build_items(
            "bare_except", 1, corpus, real, kinds=_BARE_KINDS
        )
        # Check outputs.
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test3(self) -> None:
        """
        Test docstring pieces: the marked `def` line, the whole docstring, and
        the added parameter with a None default.
        """
        # Prepare inputs.
        corpus, real = _doc_inputs()
        # Run test.
        items = vallib.build_items(
            "docstring_params", 0, corpus, real, kinds=_DOC_KINDS
        )
        # Check outputs.
        self.assertEqual(
            sorted(item.kind for item in items),
            ["added_param"] * 3 + ["real"] * 3,
        )
        for item in items:
            lines = item.code.splitlines()
            self.assertTrue(lines[0].startswith(">> def "))
            self.assertEqual(lines[-1].strip(), '"""')
            if item.kind == "added_param":
                self.assertIn("=None):", lines[0])

    def test4(self) -> None:
        """
        Test that asking for more pieces than fit raises.
        """
        corpus, real = _bare_inputs()
        with self.assertRaises(ValueError):
            vallib.build_items(
                "bare_except", 0, corpus, real, kinds={"natural": 20}
            )


# #############################################################################
# Test_write_sheet
# #############################################################################


class Test_write_sheet(hunitest.TestCase):
    """
    Test the files of a sheet.
    """

    def test1(self) -> None:
        """
        Test that the sheet, labels and items hold no answers and the key does.
        """
        # Prepare inputs.
        corpus, real = _bare_inputs()
        items = vallib.build_items(
            "bare_except", 0, corpus, real, kinds=_BARE_KINDS
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Run test.
            paths = vallib.write_sheet(items, "bare_except", tmp)
            # Check outputs.
            with open(paths["sheet"], encoding="utf-8") as f:
                sheet = f.read()
            for item in items:
                self.assertIn(f"## {item.id}", sheet)
            self.assertNotIn("natural", sheet)
            self.assertNotIn("synthetic", sheet)
            labels = vallib.read_labels(paths["labels"])
            self.assertEqual(labels, {item.id: None for item in items})
            with open(paths["items"], encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual([set(x) for x in data], [{"id", "code"}] * 8)
            key = vallib.read_key(paths["key"])
            self.assertEqual(key[items[0].id], (items[0].truth, items[0].kind))


# #############################################################################
# Test_judge_with_llm
# #############################################################################


class Test_judge_with_llm(hunitest.TestCase):
    """
    Test the model rater with a fake backend.
    """

    def test1(self) -> None:
        """
        Test a dry run, the labels, and that a second run is cached.
        """
        # Prepare inputs.
        items = [
            {"id": "BE01", "code": ">> except:"},
            {"id": "BE02", "code": "   try:\n>> except:"},
        ]
        kwargs = {"provider": "anthropic", "model": "m"}
        with tempfile.TemporaryDirectory() as tmp:
            fake = _FakeJudge()
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            dry = vallib.judge_with_llm(
                client, items, "bare_except", dry_run=True, **kwargs
            )
            rows = vallib.judge_with_llm(client, items, "bare_except", **kwargs)
            again = vallib.judge_with_llm(client, items, "bare_except", **kwargs)
            # Check outputs.
            self.assertEqual(fake.calls, 2)
            self.assertFalse(any(r["cached"] for r in dry))
            self.assertEqual([r["label"] for r in rows], ["real", "real"])
            self.assertTrue(all(r["cached"] for r in again))
            self.assertIn(
                "<code>\n   try:\n>> except:\n</code>", fake.last_prompt
            )

    def test2(self) -> None:
        """
        Test reading the label from an answer.
        """
        self.assertEqual(vallib.parse_label("Hmm.\nLABEL: added"), "added")
        text = "LABEL: added\nOn second thought, **LABEL:** Real."
        self.assertEqual(vallib.parse_label(text), "real")
        self.assertIsNone(vallib.parse_label("Probably real."))


# #############################################################################
# Test_scoring
# #############################################################################


class Test_scoring(hunitest.TestCase):
    """
    Test the binomial test, Cohen's kappa and the score of a sheet.
    """

    def test1(self) -> None:
        """
        Test exact two-sided binomial p-values against 1/2.
        """
        self.assertAlmostEqual(vallib.binom_test_half(15, 20), 0.0413894653)
        self.assertEqual(vallib.binom_test_half(10, 20), 1.0)
        self.assertEqual(vallib.binom_test_half(0, 4), 0.125)
        self.assertIsNone(vallib.binom_test_half(0, 0))

    def test2(self) -> None:
        """
        Test Cohen's kappa on a small example and when it is undefined.
        """
        a = ["added", "added", "real", "real"]
        b = ["added", "real", "real", "real"]
        self.assertAlmostEqual(vallib.cohen_kappa(a, b), 0.5)
        self.assertIsNone(vallib.cohen_kappa(["real"] * 3, ["real"] * 3))

    def test3(self) -> None:
        """
        Test accuracy per kind, an unlabeled item, and agreement.
        """
        # Prepare inputs.
        key = {
            "BE01": ("added", "natural"),
            "BE02": ("added", "synthetic"),
            "BE03": ("real", "real"),
            "BE04": ("real", "real"),
        }
        first = {"BE01": "added", "BE02": "real", "BE03": "real", "BE04": None}
        second = {
            "BE01": "added",
            "BE02": "added",
            "BE03": "real",
            "BE04": "added",
        }
        # Run test.
        accuracy, agreement = vallib.score_sheet(
            key, {"first": first, "second": second}
        )
        # Check outputs.
        rows = {(r["rater"], r["kind"]): r for r in accuracy}
        self.assertEqual(rows[("first", "all")]["n_labeled"], 3)
        self.assertEqual(rows[("first", "all")]["n_correct"], 2)
        self.assertEqual(rows[("first", "real")]["accuracy"], 1.0)
        self.assertEqual(rows[("second", "real")]["accuracy"], 0.5)
        self.assertEqual(agreement[0]["n"], 3)
        self.assertAlmostEqual(agreement[0]["agreement"], 2 / 3)

    def test4(self) -> None:
        """
        Test reading labels with spaces and capitals, and unknown labels.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            path = os.path.join(tmp, "labels.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("id,label\nBE01, Added \nBE02,maybe\nBE03,\n")
            # Run test.
            labels = vallib.read_labels(path)
        # Check outputs.
        self.assertEqual(labels, {"BE01": "added", "BE02": None, "BE03": None})
