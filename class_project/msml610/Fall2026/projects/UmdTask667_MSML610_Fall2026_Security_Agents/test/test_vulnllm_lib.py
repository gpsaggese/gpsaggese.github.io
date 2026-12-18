import logging
import os
import types
from typing import List

import pandas as pd

import helpers.hunit_test as hunitest

from lib import findings_lib as finlib
from lib import vulnllm_lib as vulllib

_LOG = logging.getLogger(__name__)


class _ScriptedClient:
    """
    Stand-in for `openai.OpenAI` that returns the given answers in order.
    """

    def __init__(self, answers: List[str], tokens_out: int = 50) -> None:
        self.n_calls = 0
        self._answers = list(answers)
        self._tokens_out = tokens_out
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):  # type: ignore[no-untyped-def]
        text = self._answers[self.n_calls]
        self.n_calls += 1
        usage = types.SimpleNamespace(
            prompt_tokens=100, completion_tokens=self._tokens_out
        )
        message = types.SimpleNamespace(content=text)
        completion = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)], usage=usage
        )
        return completion


# #############################################################################
# Test_build_messages
# #############################################################################


class Test_build_messages(hunitest.TestCase):
    """
    Test building the prompt of VulnLLM-R.
    """

    def test1(self) -> None:
        """
        Test that the native prompt is one user message with the raw code.
        """
        # Run test.
        messages = vulllib.build_messages("x = 1\ny = 2\n")
        # Check outputs.
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        content = messages[0]["content"]
        self.assertIn("```\nx = 1\ny = 2\n```", content)
        self.assertNotIn("1| x = 1", content)
        self.assertNotIn("#line:", content)
        # The authors' final answer format is in the prompt.
        self.assertIn("## Final Answer\n#judge: <yes/no>", content)

    def test2(self) -> None:
        """
        Test that the `line` prompt numbers the lines and asks for a line.
        """
        # Run test.
        messages = vulllib.build_messages("x = 1\ny = 2\n", config="line")
        # Check outputs.
        content = messages[0]["content"]
        self.assertIn("```\n1| x = 1\n2| y = 2\n```", content)
        self.assertIn("#line: <number>", content)

    def test3(self) -> None:
        """
        Test that an unknown config is rejected.
        """
        with self.assertRaises(ValueError):
            vulllib.build_messages("x = 1\n", config="other")


# #############################################################################
# Test_parse_answer
# #############################################################################


class Test_parse_answer(hunitest.TestCase):
    """
    Test converting a model answer into findings.
    """

    def test1(self) -> None:
        """
        Test a vulnerable verdict: one finding with the CWE and no line.
        """
        # Prepare inputs.
        text = (
            "Step 1: the query is built with an f-string.\n"
            "## Final Answer\n#judge: yes\n#type: CWE-89\n"
        )
        # Run test.
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        # Check outputs.
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["cwe"], 89)
        self.assertEqual(findings[0]["line"], finlib.NO_LINE)
        self.assertEqual(findings[0]["agent"], "v")
        self.assertIn("f-string", findings[0]["explanation"])

    def test2(self) -> None:
        """
        Test that a safe verdict is an empty list, not a parse error.
        """
        text = "All inputs are checked.\n## Final Answer\n#judge: no\n#type: N/A"
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        self.assertEqual(findings, [])

    def test3(self) -> None:
        """
        Test that an answer cut before the final answer is `None`.
        """
        text = "Step 1: the code reads a path from the request and then"
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        self.assertIsNone(findings)

    def test4(self) -> None:
        """
        Test that a verdict with both `yes` and `no`, or neither, is `None`.
        """
        for judge in ("yes or no", "maybe"):
            text = f"## Final Answer\n#judge: {judge}\n#type: N/A"
            findings = vulllib.parse_answer(
                text, case_file="case_a.py", agent="v"
            )
            self.assertIsNone(findings, judge)

    def test5(self) -> None:
        """
        Test that only the last `## Final Answer` counts.

        The model sometimes repeats the format of the prompt while reasoning.
        """
        # Prepare inputs.
        text = (
            "The example says:\n## Final Answer\n#judge: yes\n#type: CWE-79\n"
            "but this code escapes its output.\n"
            "## Final Answer\n#judge: no\n#type: N/A\n"
        )
        # Run test.
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        # Check outputs.
        self.assertEqual(findings, [])

    def test6(self) -> None:
        """
        Test that a vulnerable verdict without a CWE still flags the snippet.
        """
        text = "## Final Answer\n#judge: yes\n#type: path traversal\n"
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        self.assertEqual(len(findings), 1)
        self.assertIsNone(findings[0]["cwe"])

    def test7(self) -> None:
        """
        Test that the `line` config reads the line, and `native` ignores it.
        """
        # Prepare inputs.
        text = "## Final Answer\n#judge: yes\n#type: CWE-22\n#line: 7\n"
        # Run test.
        with_line = vulllib.parse_answer(
            text, case_file="case_a.py", agent="v", config="line"
        )
        native = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        # Check outputs.
        self.assertEqual(with_line[0]["line"], 7)
        self.assertEqual(native[0]["line"], finlib.NO_LINE)

    def test8(self) -> None:
        """
        Test that the `line` config without a line gives a finding with no line.
        """
        text = "## Final Answer\n#judge: yes\n#type: CWE-22\n"
        findings = vulllib.parse_answer(
            text, case_file="case_a.py", agent="v", config="line"
        )
        self.assertEqual(findings[0]["line"], finlib.NO_LINE)

    def test9(self) -> None:
        """
        Test that the explanation drops think tags and keeps the end.
        """
        # Prepare inputs.
        text = "<think>" + "a" * 5000 + "end</think>\n## Final Answer\n#judge: yes\n#type: CWE-1\n"
        # Run test.
        findings = vulllib.parse_answer(text, case_file="case_a.py", agent="v")
        # Check outputs.
        explanation = findings[0]["explanation"]
        self.assertEqual(len(explanation), 2000)
        self.assertTrue(explanation.endswith("end"))
        self.assertNotIn("<think>", explanation)


# #############################################################################
# Test_review_cases
# #############################################################################


class Test_review_cases(hunitest.TestCase):
    """
    Test reviewing snippets with a model that answers in prose.
    """

    def _prepare(self, n_cases: int) -> tuple:
        scratch = self.get_scratch_space()
        cases_dir = os.path.join(scratch, "cases")
        os.makedirs(cases_dir, exist_ok=True)
        files = [f"case_{i}.py" for i in range(n_cases)]
        for name in files:
            with open(os.path.join(cases_dir, name), "w", encoding="utf-8") as f:
                f.write("x = 1\n")
        case_map = pd.DataFrame({"case_file": files})
        return cases_dir, os.path.join(scratch, "responses"), case_map

    def test1(self) -> None:
        """
        Test that a snippet without a verdict is failed, not counted as safe.
        """
        # Prepare inputs.
        cases_dir, cache_dir, case_map = self._prepare(3)
        client = _ScriptedClient(
            [
                "## Final Answer\n#judge: yes\n#type: CWE-89\n",
                "I think the code",
                "## Final Answer\n#judge: no\n#type: N/A\n",
            ]
        )
        # Run test.
        result = vulllib.review_cases(
            client,
            case_map,
            cases_dir=cases_dir,
            cache_dir=cache_dir,
            model="m",
            config="native",
            agent="v",
            max_tokens=1000,
        )
        # Check outputs.
        self.assertEqual(result["reviewed"], ["case_0.py", "case_2.py"])
        self.assertEqual(result["failed"], ["case_1.py"])
        self.assertEqual(len(result["findings"]), 1)
        self.assertEqual(result["findings"][0]["case_file"], "case_0.py")
        self.assertEqual(result["n_requests"], 3)
        self.assertEqual(result["tokens_out"], 150)

    def test2(self) -> None:
        """
        Test that a rerun reads the cache and that a full answer is truncated.
        """
        # Prepare inputs.
        cases_dir, cache_dir, case_map = self._prepare(1)
        client = _ScriptedClient(
            ["## Final Answer\n#judge: no\n#type: N/A\n"], tokens_out=1000
        )
        kwargs = dict(
            cases_dir=cases_dir,
            cache_dir=cache_dir,
            model="m",
            config="native",
            agent="v",
            max_tokens=1000,
        )
        # Run test.
        first = vulllib.review_cases(client, case_map, **kwargs)
        second = vulllib.review_cases(client, case_map, **kwargs)
        # Check outputs.
        self.assertEqual(client.n_calls, 1)
        self.assertEqual(first["n_requests"], 1)
        self.assertEqual(second["n_requests"], 0)
        self.assertEqual(second["n_truncated"], 1)
