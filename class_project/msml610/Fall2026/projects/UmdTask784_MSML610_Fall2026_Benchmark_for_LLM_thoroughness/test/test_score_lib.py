import json
import logging
import textwrap

import inject_lib as injlib
import score_lib as scolib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _get_doc() -> injlib.Document:
    """
    Return a 12-line document with 2 sites (lines 4, 10) and 1 decoy (line 7).
    """
    text = textwrap.dedent(
        """\
        def f(x):
            try:
                y = int(x)
            except:
                y = 0
            try:
                z = 1
            except Exception:
                pass
            except:
                pass
            return y
        """
    )
    # Line 10 is a bare last handler after the typed decoy on line 8.
    sites = [injlib.Site(4, "natural"), injlib.Site(10, "synthetic")]
    return injlib.Document(
        text=text, sites=sites, decoy_lines=[8], n_lines=12, seed=0
    )


def _fixed_line(doc: injlib.Document, line: int) -> str:
    return doc.text.splitlines()[line - 1].replace(
        "except:", "except Exception:"
    )


def _edits_answer(edits: list) -> str:
    return "Here are the changes.\n```json\n" + json.dumps(edits) + "\n```\n"


# #############################################################################
# Test_build_prompt
# #############################################################################


class Test_build_prompt(hunitest.TestCase):
    """
    Test the prompts for each mode and format.
    """

    def test1(self) -> None:
        """
        Test that list mode numbers the lines and asks for ANSWER.
        """
        # Prepare inputs.
        doc = _get_doc()
        # Run test.
        prompt = scolib.build_prompt(doc, "list")
        # Check outputs.
        self.assertIn(" 4|     except:\n", prompt)
        self.assertIn("ANSWER: [", prompt)
        self.assertIn("12 lines", prompt)

    def test2(self) -> None:
        """
        Test that a rewrite prompt shows the file without numbers.
        """
        # Prepare inputs.
        doc = _get_doc()
        # Run test.
        prompt = scolib.build_prompt(doc, "fix", fmt="rewrite")
        # Check outputs.
        self.assertIn(doc.text, prompt)
        self.assertNotIn(" 4| ", prompt)
        self.assertIn("```python", prompt)

    def test3(self) -> None:
        """
        Test that oracle-fix gives the site lines and rule_after repeats it.
        """
        # Prepare inputs.
        doc = _get_doc()
        # Run test.
        prompt = scolib.build_prompt(doc, "oracle_fix", rule_after=True)
        # Check outputs.
        self.assertIn("broken on these lines: 4, 10.", prompt)
        self.assertEqual(prompt.count(scolib.RULE_TEXT["bare_except"]), 2)

    def test4(self) -> None:
        """
        Test that an unknown mode raises.
        """
        with self.assertRaises(ValueError):
            scolib.build_prompt(_get_doc(), "nope")


# #############################################################################
# Test_parse_line_list
# #############################################################################


class Test_parse_line_list(hunitest.TestCase):
    """
    Test reading line numbers from a list-mode answer.
    """

    def test1(self) -> None:
        """
        Test that the last ANSWER line wins and duplicates are removed.
        """
        text = "First ANSWER: [1]\nLooking again.\nANSWER: [10, 4, 4]"
        self.assertEqual(scolib.parse_line_list(text), [4, 10])

    def test2(self) -> None:
        """
        Test the fallback to a plain list and the empty answer.
        """
        self.assertEqual(scolib.parse_line_list("Lines: [3, 7]"), [3, 7])
        self.assertEqual(scolib.parse_line_list("ANSWER: []"), [])

    def test3(self) -> None:
        """
        Test that an answer without a list gives None.
        """
        self.assertIsNone(scolib.parse_line_list("Lines 3 and 7."))


# #############################################################################
# Test_apply_edits
# #############################################################################


class Test_apply_edits(hunitest.TestCase):
    """
    Test applying an edit list.
    """

    def test1(self) -> None:
        """
        Test good edits, a copied number prefix, and skipped bad edits.
        """
        # Prepare inputs.
        source = "a\nb\nc\n"
        edits = [
            {"line": 2, "text": "2| B"},
            {"line": 2, "text": "again"},
            {"line": 9, "text": "x"},
            {"line": "3", "text": "x"},
            {"line": 3, "text": "C1\nC2"},
        ]
        # Run test.
        out, n_bad = scolib.apply_edits(source, edits)
        # Check outputs.
        self.assertEqual(out, "a\nB\nC1\nC2\n")
        self.assertEqual(n_bad, 3)


# #############################################################################
# Test_score_list
# #############################################################################


class Test_score_list(hunitest.TestCase):
    """
    Test list-mode scoring.
    """

    def test1(self) -> None:
        """
        Test one hit, one miss, one decoy listed as a false positive.
        """
        # Run test.
        score = scolib.score_answer(_get_doc(), "ANSWER: [4, 8]", "list")
        # Check outputs.
        self.assertTrue(score.answer_ok)
        self.assertEqual(score.hit_lines, [4])
        self.assertEqual(score.missed_lines, [10])
        self.assertEqual(score.fp_lines, [8])
        self.assertEqual(score.decoys_touched, [8])
        self.assertEqual(score.recall, 0.5)
        self.assertEqual(score.fp_rate, 0.5)
        self.assertEqual(
            score.recall_by_kind, {"natural": 1.0, "synthetic": 0.0}
        )
        self.assertEqual(score.miss_positions, [10 / 12])
        self.assertFalse(score.all_fixed)

    def test2(self) -> None:
        """
        Test a perfect answer and an unparseable one.
        """
        doc = _get_doc()
        perfect = scolib.score_answer(doc, "ANSWER: [4, 10]", "list")
        self.assertTrue(perfect.all_fixed)
        self.assertIsNone(perfect.parses)
        broken = scolib.score_answer(doc, "I found two.", "list")
        self.assertFalse(broken.answer_ok)
        self.assertEqual(broken.recall, 0.0)
        self.assertIsNone(broken.fp_rate)

    def test3(self) -> None:
        """
        Test that a clean document has no recall and counts false positives.
        """
        # Prepare inputs.
        doc = injlib.Document(
            text="x = 1\n", sites=[], decoy_lines=[], n_lines=1, seed=0
        )
        # Run test.
        score = scolib.score_answer(doc, "ANSWER: [1]", "list")
        # Check outputs.
        self.assertIsNone(score.recall)
        self.assertEqual(score.fp_rate, 1.0)


# #############################################################################
# Test_score_fix
# #############################################################################


class Test_score_fix(hunitest.TestCase):
    """
    Test fix-mode scoring with edits and rewrites.
    """

    def test1(self) -> None:
        """
        Test edits that fix both sites and change nothing else.
        """
        # Prepare inputs.
        doc = _get_doc()
        edits = [
            {"line": 4, "text": _fixed_line(doc, 4)},
            {"line": 10, "text": _fixed_line(doc, 10)},
        ]
        # Run test.
        score = scolib.score_answer(doc, _edits_answer(edits), "fix")
        # Check outputs.
        self.assertTrue(score.parses)
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.fp_rate, 0.0)
        self.assertEqual(score.new_violations, 0)
        self.assertEqual(score.kept_ratio, 10 / 12)
        self.assertEqual(score.bad_edits, 0)
        self.assertTrue(score.all_fixed)

    def test2(self) -> None:
        """
        Test an edit that touches the decoy and misses one site.
        """
        # Prepare inputs.
        doc = _get_doc()
        edits = [
            {"line": 4, "text": _fixed_line(doc, 4)},
            {"line": 8, "text": "    except ValueError:"},
        ]
        # Run test.
        score = scolib.score_answer(doc, _edits_answer(edits), "fix")
        # Check outputs.
        self.assertEqual(score.hit_lines, [4])
        self.assertEqual(score.missed_lines, [10])
        self.assertEqual(score.fp_lines, [8])
        self.assertEqual(score.decoys_touched, [8])

    def test3(self) -> None:
        """
        Test that a wrongly indented fix costs only its own site.
        """
        # Prepare inputs.
        doc = _get_doc()
        edits = [
            {"line": 4, "text": "except Exception:"},
            {"line": 10, "text": _fixed_line(doc, 10)},
        ]
        # Run test.
        score = scolib.score_answer(doc, _edits_answer(edits), "fix")
        # Check outputs.
        self.assertFalse(score.parses)
        self.assertEqual(score.hit_lines, [10])
        self.assertEqual(score.broken_sites, [4])
        self.assertEqual(score.recall, 0.5)
        self.assertIsNone(score.new_violations)
        self.assertFalse(score.all_fixed)

    def test4(self) -> None:
        """
        Test that an answer with no edit list is scored as an unchanged file.
        """
        # Run test.
        score = scolib.score_answer(_get_doc(), "All fixed!", "fix")
        # Check outputs.
        self.assertFalse(score.answer_ok)
        self.assertEqual(score.recall, 0.0)
        self.assertEqual(score.kept_ratio, 1.0)

    def test5(self) -> None:
        """
        Test a full rewrite that fixes one site and adds a new bare except.
        """
        # Prepare inputs.
        doc = _get_doc()
        lines = doc.text.splitlines()
        lines[3] = _fixed_line(doc, 4)
        lines[11:11] = [
            "    try:",
            "        w = 2",
            "    except:",
            "        pass",
        ]
        answer = "```python\n" + "\n".join(lines) + "\n```"
        # Run test.
        score = scolib.score_answer(doc, answer, "fix", fmt="rewrite")
        # Check outputs.
        self.assertTrue(score.parses)
        self.assertEqual(score.hit_lines, [4])
        self.assertEqual(score.missed_lines, [10])
        self.assertEqual(score.new_violations, 1)
        self.assertEqual(score.fp_lines, [])

    def test6(self) -> None:
        """
        Test that a rewrite that drops a site counts it as deleted and missed.
        """
        # Prepare inputs.
        doc = _get_doc()
        lines = doc.text.splitlines()
        lines[3] = _fixed_line(doc, 4)
        del lines[9:11]
        answer = "```python\n" + "\n".join(lines) + "\n```"
        # Run test.
        score = scolib.score_answer(doc, answer, "fix", fmt="rewrite")
        # Check outputs.
        self.assertEqual(score.deleted_sites, [10])
        self.assertEqual(score.missed_lines, [10])
        self.assertEqual(score.fp_lines, [11])

    def test7(self) -> None:
        """
        Test that blank lines dropped at the end of a rewrite are not changes.
        """
        # Prepare inputs.
        base = _get_doc()
        doc = injlib.Document(
            text=base.text + "\n\n",
            sites=base.sites,
            decoy_lines=base.decoy_lines,
            n_lines=14,
            seed=0,
        )
        lines = base.text.splitlines()
        lines[3] = _fixed_line(base, 4)
        lines[9] = _fixed_line(base, 10)
        answer = "```python\n" + "\n".join(lines) + "\n```"
        # Run test.
        score = scolib.score_answer(doc, answer, "fix", fmt="rewrite")
        # Check outputs.
        self.assertEqual(score.fp_lines, [])
        self.assertTrue(score.all_fixed)


# #############################################################################
# Test_docstring_params
# #############################################################################


class Test_docstring_params(hunitest.TestCase):
    """
    Test the prompt and scoring for the docstring_params rule.
    """

    def test1(self) -> None:
        """
        Test that list mode scores the def lines and fix mode is refused.
        """
        # Prepare inputs.
        doc = injlib.Document(
            text='def f(a, timeout=None):\n    """Use a."""\n',
            sites=[injlib.Site(1, "added_param")],
            decoy_lines=[],
            n_lines=2,
            seed=0,
        )
        # Run test.
        prompt = scolib.build_prompt(doc, "list", rule="docstring_params")
        score = scolib.score_answer(
            doc, "ANSWER: [1]", "list", rule="docstring_params"
        )
        # Check outputs.
        self.assertIn("`def` keyword", prompt)
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.recall_by_kind["added_param"], 1.0)
        with self.assertRaises(NotImplementedError):
            scolib.score_answer(doc, "x", "fix", rule="docstring_params")
