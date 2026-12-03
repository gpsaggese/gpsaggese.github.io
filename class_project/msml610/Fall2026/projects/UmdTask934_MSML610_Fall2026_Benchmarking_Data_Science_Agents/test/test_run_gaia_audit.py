"""
Import as:

import test.test_run_gaia_audit as ttrugaau
"""

import contextlib
import importlib
import importlib.metadata
import io
import json
import os
import sys
import types
import unittest.mock as umock
import urllib.error
import urllib.request
from typing import Any, Dict, List

import pandas as pd

import helpers.hunit_test as hunitest

import benchmarking_agents_utils as bagutil


class TestAuditCheckpoint(hunitest.TestCase):
    """
    Test `benchmarking_agents_utils.AuditCheckpoint`.
    """

    def helper(self) -> Any:
        """
        Create a checkpoint for a synthetic, fixed two-question experiment.

        :return: open checkpoint; registered for cleanup
        """
        output_dir = os.path.join(self.get_scratch_space(), "audit")
        config = {"model_id": "fake-model", "framework": "fake-framework"}
        sample = pd.DataFrame({
            "task_id": ["a", "b"], "selected": [True, True],
            "exclusion_reason": ["", ""],
        })
        checkpoint = bagutil.AuditCheckpoint(output_dir, config, sample)
        self.addCleanup(checkpoint.close)
        return checkpoint

    def test1(self) -> None:
        """
        Test reserving, settling, and saving an actual scored result.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        task_id, day = "a", "2026-12-02"
        # Run test.
        checkpoint.reserve(task_id, day, 100, daily_limit=200)
        checkpoint.settle(60)
        checkpoint.record_result(task_id, True, day)
        # Check outputs.
        self.assertEqual(checkpoint.completed_ids(), {"a"})
        self.assertEqual(checkpoint.state["daily_tokens"], {day: 60})
        row = checkpoint.results[0]
        self.assertEqual(row["tokens"], 60)
        self.assertEqual(row["steps"], 1)
        self.assertIs(row["correct"], True)
        bagutil.summarize_audit_results(checkpoint.results_file)

    def test2(self) -> None:
        """
        Test that a different model cannot reuse the same output directory.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        config = dict(checkpoint.config, model_id="other-model")
        checkpoint.close()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.AuditCheckpoint(
                checkpoint.output_dir, config, checkpoint.sample
            )

    def test3(self) -> None:
        """
        Test that the frozen sample cannot change when resuming.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        sample = checkpoint.sample.copy()
        sample.loc[0, "selected"] = False
        checkpoint.close()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            bagutil.AuditCheckpoint(
                checkpoint.output_dir, checkpoint.config, sample
            )

    def test4(self) -> None:
        """
        Test that interrupted requests retain their budget reservation.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        checkpoint.reserve("a", "2026-12-02", 100, daily_limit=200)
        checkpoint.close()
        # Run test and check outputs.
        with self.assertRaises(RuntimeError):
            bagutil.AuditCheckpoint(
                checkpoint.output_dir, checkpoint.config, checkpoint.sample
            )
        with open(checkpoint.state_file) as stream:
            state = json.load(stream)
        self.assertEqual(state["daily_tokens"], {"2026-12-02": 100})

    def test5(self) -> None:
        """
        Test that insufficient daily budget prevents another reservation.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        checkpoint.reserve("a", "2026-12-02", 100, daily_limit=100)
        checkpoint.settle(80)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            checkpoint.reserve("b", "2026-12-02", 100, daily_limit=100)
        self.assertIsNone(checkpoint.state["pending"])
        self.assertEqual(checkpoint.state["daily_tokens"], {"2026-12-02": 80})

    def test6(self) -> None:
        """
        Test that clean resume preserves completed IDs and token accounting.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        checkpoint.reserve("a", "2026-12-02", 100, daily_limit=100)
        checkpoint.settle(80)
        checkpoint.record_result("a", False, "2026-12-02")
        checkpoint.close()
        # Run test.
        resumed = bagutil.AuditCheckpoint(
            checkpoint.output_dir, checkpoint.config, checkpoint.sample
        )
        self.addCleanup(resumed.close)
        resumed.reserve("b", "2026-12-03", 100, daily_limit=100)
        resumed.settle(20)
        # Check outputs.
        self.assertEqual(resumed.completed_ids(), {"a"})
        self.assertEqual(
            resumed.state["daily_tokens"],
            {"2026-12-02": 80, "2026-12-03": 20},
        )

    def test7(self) -> None:
        """
        Test exclusive use of one checkpoint directory.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        # Run test and check outputs.
        with self.assertRaises(RuntimeError):
            bagutil.AuditCheckpoint(
                checkpoint.output_dir, checkpoint.config, checkpoint.sample
            )

    def test8(self) -> None:
        """
        Test that a completed question cannot be appended twice.
        """
        # Prepare inputs.
        checkpoint = self.helper()
        checkpoint.reserve("a", "2026-12-02", 100, daily_limit=100)
        checkpoint.settle(80)
        checkpoint.record_result("a", True, "2026-12-02")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            checkpoint.record_result("a", True, "2026-12-02")

    def test9(self) -> None:
        """
        Test full-reservation accounting for a known generation rejection.
        """
        checkpoint = self.helper()
        checkpoint.reserve("a", "2026-12-02", 100, daily_limit=200)
        checkpoint.settle(100, estimated_error="json_validate_failed")
        self.assertIsNone(checkpoint.state["pending"])
        self.assertEqual(checkpoint.state["daily_tokens"], {"2026-12-02": 100})
        self.assertEqual(checkpoint.state["estimated_requests"], [{
            "task_id": "a", "day": "2026-12-02", "tokens": 100,
            "error_code": "json_validate_failed",
        }])
        checkpoint.record_result(
            "a", False, "2026-12-02",
            failure_reason="provider_generation_rejected",
        )
        self.assertEqual(checkpoint.results[0]["tokens"], 100)


    def test10(self) -> None:
        """
        Test reconciled quota across new calls and resume without losing estimates.
        """
        checkpoint = self.helper()
        day = "2026-12-02"
        checkpoint.reserve("a", day, 100, daily_limit=100)
        checkpoint.settle(100, estimated_error="json_validate_failed")
        checkpoint.reconcile_budget(day, 40, {
            "source": "synthetic provider snapshot", "observed_at": day,
        })
        checkpoint.reserve("b", day, 60, daily_limit=100)
        checkpoint.settle(20)
        checkpoint.close()
        resumed = bagutil.AuditCheckpoint(
            checkpoint.output_dir, checkpoint.config, checkpoint.sample
        )
        self.addCleanup(resumed.close)
        self.assertEqual(resumed.budget_used(day), 60)
        self.assertEqual(resumed.state["daily_tokens"][day], 120)
        self.assertEqual(resumed.state["task_usage"]["a"]["tokens"], 100)
        self.assertEqual(len(resumed.state["estimated_requests"]), 1)
        with self.assertRaises(AssertionError):
            resumed.reserve("b", day, 41, daily_limit=100)

    def test11(self) -> None:
        """
        Test that uncertain requests and invalid snapshots cannot release quota.
        """
        checkpoint = self.helper()
        day = "2026-12-02"
        evidence = {"source": "synthetic", "observed_at": day}
        checkpoint.reserve("a", day, 100, daily_limit=100)
        with self.assertRaises(AssertionError):
            checkpoint.reconcile_budget(day, 40, evidence)
        checkpoint.settle(60)
        for invalid in [-1, 61]:
            with self.assertRaises(AssertionError):
                checkpoint.reconcile_budget(day, invalid, evidence)
        self.assertEqual(checkpoint.budget_used(day), 60)
        self.assertNotIn("quota_credits", checkpoint.state)


class Test_run_gaia_audit_py(hunitest.TestCase):
    """
    Test `run_gaia_audit` with synthetic questions and fake external services.
    """

    def helper(self, flags: List[str]) -> str:
        """
        Call the real parser and CLI with synthetic argv and capture stdout.

        :param flags: CLI arguments
        :return: captured output, checked for sensitive fixture values
        """
        module = importlib.import_module("run_gaia_audit")
        output = io.StringIO()
        argv = ["run_gaia_audit.py"] + flags
        with (
            umock.patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(output),
        ):
            module._main(module._parse())
        actual = output.getvalue()
        self.assertNotIn("SYNTHETIC_PRIVATE_QUESTION", actual)
        self.assertNotIn("SYNTHETIC_PRIVATE_ANSWER", actual)
        return actual

    def helper2(self) -> Dict[str, str]:
        """
        Write private synthetic questions into the managed scratch directory.

        :return: private input and public output paths
        """
        scratch = self.get_scratch_space()
        file_name = os.path.join(scratch, "private_questions.json")
        rows = [{
            "task_id": task_id, "Level": 1, "file_name": "",
            "Question": "SYNTHETIC_PRIVATE_QUESTION",
            "Final answer": "SYNTHETIC_PRIVATE_ANSWER",
        } for task_id in ["a", "b"]]
        with open(file_name, "w") as stream:
            json.dump(rows, stream)
        return {"input": file_name, "output": os.path.join(scratch, "audit")}

    def helper3(self) -> Dict[str, Any]:
        """
        Build fake third-party APIs without importing model client packages.

        :return: modules to install temporarily in `sys.modules`
        """
        smolagents = types.ModuleType("smolagents")
        models = types.ModuleType("smolagents.models")
        monitoring = types.ModuleType("smolagents.monitoring")
        tokenizer = types.ModuleType("tiktoken")
        models.get_clean_message_list = lambda messages, **kwargs: messages
        models.ChatMessage = lambda **kwargs: types.SimpleNamespace(**kwargs)
        monitoring.TokenUsage = lambda **kwargs: types.SimpleNamespace(**kwargs)
        tokenizer.get_encoding = lambda name: types.SimpleNamespace(
            encode=lambda text, **kwargs: list(text.encode())
        )

        class FakeAgent:
            """
            Emulate the external agent through the real model adapter.
            """

            def __init__(self, **kwargs: Any) -> None:
                self.model = kwargs["model"]

            def run(self, prompt: str) -> str:
                # Exercise the real budgeted model adapter, not a fake runner.
                return self.model.generate([
                    {"role": "user", "content": prompt}
                ], response_format={
                    "type": "json_schema", "json_schema": {
                        "name": "Synthetic", "strict": True,
                        "schema": {"type": "object"},
                    },
                }).content

        smolagents.CodeAgent = FakeAgent
        smolagents.DuckDuckGoSearchTool = lambda **kwargs: object()
        smolagents.VisitWebpageTool = lambda **kwargs: object()
        return {
            "smolagents": smolagents, "smolagents.models": models,
            "smolagents.monitoring": monitoring, "tiktoken": tokenizer,
        }

    def helper4(self, directory: str) -> None:
        """
        Check that saved public artifacts contain no fixture text or API key.

        :param directory: audit output directory
        """
        for file_name in os.listdir(directory):
            with open(os.path.join(directory, file_name)) as stream:
                content = stream.read()
            self.assertNotIn("SYNTHETIC_PRIVATE_QUESTION", content)
            self.assertNotIn("SYNTHETIC_PRIVATE_ANSWER", content)
            self.assertNotIn("fake-api-key", content)

    def test1(self) -> None:
        """
        Test that dry-run requires no keys, packages, network, or output writes.
        """
        # Prepare inputs.
        paths = self.helper2()
        flags = ["--dst_dir", paths["output"], "--dry_run"]
        # Run test.
        with (
            umock.patch.dict(os.environ, {}, clear=True),
            umock.patch.dict(
                sys.modules, {"smolagents": None, "tiktoken": None}
            ),
            umock.patch.object(
                urllib.request, "urlopen", side_effect=AssertionError
            ),
        ):
            self.helper(flags)
        # Check outputs.
        self.assertFalse(os.path.exists(paths["output"]))

    def test2(self) -> None:
        """
        Test sample preparation without model calls or model credentials.
        """
        # Prepare inputs.
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2", "--prepare_only",
        ]
        # Run test.
        with (
            umock.patch.dict(os.environ, {}, clear=True),
            umock.patch.object(
                urllib.request, "urlopen", side_effect=AssertionError
            ),
        ):
            self.helper(flags)
        # Check outputs.
        sample = pd.read_csv(os.path.join(paths["output"], "sample.csv"))
        self.assertEqual(sample["selected"].sum(), 2)
        self.helper4(paths["output"])

    def test3(self) -> None:
        """
        Test incremental results, actual usage, privacy, and clean resume.
        """
        # Prepare inputs.
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2",
        ]
        response = {
            "model": "openai/gpt-oss-120b",
            "choices": [{"message": {"content": "SYNTHETIC_PRIVATE_ANSWER"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }
        # Run test with the external model HTTP endpoint replaced by canned JSON.
        with (
            umock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-api-key"}),
            umock.patch.dict(sys.modules, self.helper3()),
            umock.patch.object(
                importlib.metadata, "version", return_value="1.26.0"
            ),
            umock.patch("time.sleep"),
            umock.patch.object(
                urllib.request, "urlopen",
                side_effect=lambda *a, **k: io.BytesIO(
                    json.dumps(response).encode()
                ),
            ) as http,
        ):
            self.helper(flags)
            self.assertEqual(http.call_count, 2)
            request = http.call_args_list[0].args[0]
            self.assertEqual(
                request.get_header("User-agent"),
                "benchmarking-agents-audit/1.0",
            )
            payload = json.loads(request.data)
            self.assertEqual(payload["response_format"]["type"], "json_schema")
            self.assertIs(
                payload["response_format"]["json_schema"]["strict"], True
            )
            self.assertNotIn(
                "SYNTHETIC_PRIVATE_ANSWER", request.data.decode()
            )
            self.helper(flags)
            self.assertEqual(http.call_count, 2)
        # Check outputs.
        csv_file = os.path.join(paths["output"], "gaia_audit.csv")
        results = pd.read_csv(csv_file)
        self.assertEqual(results["correct"].tolist(), [True, True])
        self.assertEqual(results["tokens"].tolist(), [30, 30])
        self.helper4(paths["output"])

    def test4(self) -> None:
        """
        Test that changed agent settings cannot resume a prepared audit.
        """
        # Prepare inputs.
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2", "--prepare_only",
        ]
        self.helper(flags)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper(flags + ["--max_steps", "3"])

    def test5(self) -> None:
        """
        Test that a timeout preserves uncertain usage and blocks blind retries.
        """
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2",
        ]
        with (
            umock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-api-key"}),
            umock.patch.dict(sys.modules, self.helper3()),
            umock.patch.object(
                importlib.metadata, "version", return_value="1.26.0"
            ),
            umock.patch("time.sleep"),
            umock.patch.object(
                urllib.request, "urlopen", side_effect=TimeoutError
            ) as http,
        ):
            with self.assertRaises(RuntimeError):
                self.helper(flags)
            with self.assertRaises(RuntimeError):
                self.helper(flags)
            self.assertEqual(http.call_count, 1)
        with open(os.path.join(paths["output"], "audit_state.json")) as stream:
            state = json.load(stream)
        self.assertIsNotNone(state["pending"])
        self.assertGreater(sum(state["daily_tokens"].values()), 0)
        results = pd.read_csv(os.path.join(paths["output"], "gaia_audit.csv"))
        self.assertEqual(len(results), 0)
        self.helper4(paths["output"])

    def test6(self) -> None:
        """
        Test daily limits before transmission, preserving the completed result.
        """
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2", "--daily_tokens", "2000",
            "--max_request_tokens", "2000", "--max_new_tokens", "1024",
        ]
        response = {
            "model": "openai/gpt-oss-120b",
            "choices": [{"message": {"content": "SYNTHETIC_PRIVATE_ANSWER"}}],
            "usage": {"prompt_tokens": 1100, "completion_tokens": 200},
        }
        with (
            umock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-api-key"}),
            umock.patch.dict(sys.modules, self.helper3()),
            umock.patch.object(
                importlib.metadata, "version", return_value="1.26.0"
            ),
            umock.patch("time.sleep"),
            umock.patch.object(
                urllib.request, "urlopen",
                side_effect=lambda *a, **k: io.BytesIO(
                    json.dumps(response).encode()
                ),
            ) as http,
        ):
            with self.assertRaises(RuntimeError):
                self.helper(flags)
            with self.assertRaises(RuntimeError):
                self.helper(flags)
            self.assertEqual(http.call_count, 1)
        results = pd.read_csv(os.path.join(paths["output"], "gaia_audit.csv"))
        self.assertEqual(results["tokens"].tolist(), [1300])
        self.helper4(paths["output"])

    def test7(self) -> None:
        """
        Test rejecting excess context before making a model request.
        """
        paths = self.helper2()
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2", "--max_request_tokens", "1100",
            "--max_new_tokens", "1024",
        ]
        with (
            umock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-api-key"}),
            umock.patch.dict(sys.modules, self.helper3()),
            umock.patch.object(
                importlib.metadata, "version", return_value="1.26.0"
            ),
            umock.patch.object(urllib.request, "urlopen") as http,
        ):
            self.helper(flags)
            http.assert_not_called()
        with open(os.path.join(paths["output"], "audit_state.json")) as stream:
            state = json.load(stream)
        self.assertEqual(state["daily_tokens"], {})
        self.assertIsNone(state["pending"])
        self.assertEqual(state["failure_reasons"], {
            "a": "request_context_limit", "b": "request_context_limit"
        })
        results = pd.read_csv(os.path.join(paths["output"], "gaia_audit.csv"))
        self.assertEqual(results["correct"].tolist(), [False, False])
        self.assertEqual(results["tokens"].tolist(), [0, 0])

    def test8(self) -> None:
        """
        Test recording unsupported attachments before deterministic sampling.
        """
        paths = self.helper2()
        with open(paths["input"]) as stream:
            rows = json.load(stream)
        rows[0]["file_name"] = "synthetic_attachment.pdf"
        with open(paths["input"], "w") as stream:
            json.dump(rows, stream)
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "1", "--prepare_only",
        ]
        self.helper(flags)
        sample = pd.read_csv(
            os.path.join(paths["output"], "sample.csv"), keep_default_na=False
        )
        self.assertEqual(sample.to_dict("records"), [
            {"task_id": "a", "selected": False,
             "exclusion_reason": "unsupported_attachment"},
            {"task_id": "b", "selected": True, "exclusion_reason": ""},
        ])
        self.helper4(paths["output"])

    def test9(self) -> None:
        """
        Test that a known generation failure can consume a bounded agent step.
        """
        paths = self.helper2()
        modules = self.helper3()
        base_agent = modules["smolagents"].CodeAgent

        class RecoveringAgent(base_agent):
            """
            Emulate the external framework recovering from one generation error.
            """

            def run(self, prompt: str) -> str:
                answer = super().run(prompt)
                if not self.model.last_response_valid:
                    answer = super().run(prompt)
                return answer

        modules["smolagents"].CodeAgent = RecoveringAgent
        response = {
            "model": "openai/gpt-oss-120b",
            "choices": [{"message": {"content": "SYNTHETIC_PRIVATE_ANSWER"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }
        failure = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions", 400,
            "Bad Request", {}, io.BytesIO(json.dumps({
                "error": {"code": "json_validate_failed"}
            }).encode()),
        )
        replies = [failure] + [
            io.BytesIO(json.dumps(response).encode()) for _ in range(2)
        ]
        flags = [
            "--dst_dir", paths["output"], "--questions_file", paths["input"],
            "--n_tasks", "2",
        ]
        with (
            umock.patch.dict(os.environ, {"GROQ_API_KEY": "fake-api-key"}),
            umock.patch.dict(sys.modules, modules),
            umock.patch.object(
                importlib.metadata, "version", return_value="1.26.0"
            ),
            umock.patch("time.sleep"),
            umock.patch.object(
                urllib.request, "urlopen", side_effect=replies
            ) as http,
        ):
            self.helper(flags)
            self.assertEqual(http.call_count, 3)
        with open(os.path.join(paths["output"], "audit_state.json")) as stream:
            state = json.load(stream)
        self.assertIsNone(state["pending"])
        self.assertEqual(len(state["estimated_requests"]), 1)
        reserved = state["estimated_requests"][0]["tokens"]
        results = pd.read_csv(os.path.join(paths["output"], "gaia_audit.csv"))
        self.assertEqual(results["correct"].tolist(), [True, True])
        self.assertEqual(results["tokens"].tolist(), [reserved + 30, 30])
        self.assertEqual(results["steps"].tolist(), [2, 1])
        self.helper4(paths["output"])
