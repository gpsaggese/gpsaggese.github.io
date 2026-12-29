import json
import os
import unittest.mock as umock

import helpers.hunit_test as hunitest

import research.agentic_data_science.bakeoff.benchmarks as radsbben
import research.agentic_data_science.bakeoff.run_benchmarks as radsbrube
import research.agentic_data_science.bakeoff.task_agents as radsbtaag


def _task(task_id: str = "1", gold: str = "0.5") -> radsbben.Task:
    return radsbben.Task(
        "qrdata", task_id, "What is the rate?", [], gold, {"question_type": "numerical"}
    )


class _TracedAgent(radsbtaag.TaskAgent):
    """
    Answer with a two-step trace.
    """

    name = "traced"

    def answer(self, task, workdir):
        trace = [radsbtaag.trace_step("code", code="x = 1"),
                 radsbtaag.trace_step("code", code="x / 0", error="ZeroDivisionError")]
        return radsbtaag.TaskResult(answer="FINAL 0.5", trace=trace)


class _FixedAgent(radsbtaag.TaskAgent):
    """
    Answer every task with the same text; crash on task id "boom".
    """

    name = "fixed"

    def __init__(self, text: str) -> None:
        self.text = text

    def answer(self, task, workdir):
        if task.task_id == "boom":
            raise RuntimeError("agent crashed")
        return radsbtaag.TaskResult(answer=self.text, cost_usd=0.01)


# #############################################################################
# Test_prompt
# #############################################################################


class Test_prompt(hunitest.TestCase):
    def test_extract_final_answer(self) -> None:
        """
        The last `FINAL ANSWER:` line wins; no marker gives "".
        """
        text = "draft FINAL ANSWER: 1\nchecked again\nFinal Answer: `0.52`"
        self.assertEqual(radsbtaag.extract_final_answer(text), "0.52")
        self.assertEqual(radsbtaag.extract_final_answer("no marker"), "")

    def test_build_prompt_lists_files(self) -> None:
        """
        The prompt lists the working-directory files by relative path.
        """
        workdir = self.get_scratch_space()
        open(os.path.join(workdir, "data.csv"), "w").close()
        prompt = radsbtaag.build_prompt(_task(), workdir)
        self.assertIn("- data.csv", prompt)
        self.assertIn("What is the rate?", prompt)
        self.assertIn("FINAL ANSWER:", prompt)
        tool = radsbtaag.build_prompt(_task(), workdir, radsbtaag.FINISH_TOOL)
        self.assertIn("final_answer", tool)
        self.assertNotIn("FINAL ANSWER:", tool)

    def test_timed_answer_records_crash(self) -> None:
        res = _FixedAgent("x").timed_answer(_task("boom"), self.get_scratch_space())
        self.assertIn("agent crashed", res.error)
        self.assertIsNotNone(res.runtime_s)


# #############################################################################
# Test_agents
# #############################################################################


class Test_agents(hunitest.TestCase):
    def test_claude_code_reads_result(self) -> None:
        """
        The Claude Code wrapper takes answer, cost and tokens from the result.
        """
        import claude_agent_sdk as cas

        result = cas.ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
            num_turns=3, session_id="s", total_cost_usd=0.12,
            usage={"input_tokens": 100, "cache_read_input_tokens": 50,
                   "output_tokens": 20},
            result="The rate is about half.\nFINAL ANSWER: 0.5",
        )

        async def fake_query(prompt, options):
            self.assertEqual(options.setting_sources, [])
            yield cas.AssistantMessage(
                content=[cas.TextBlock(text="Reading the data."),
                         cas.ToolUseBlock(id="t1", name="Bash", input={"command": "ls"})],
                model="claude-test",
            )
            yield cas.UserMessage(content=[cas.ToolResultBlock(tool_use_id="t1", content="data.csv")])
            yield result

        with umock.patch.object(cas, "query", fake_query):
            res = radsbtaag.ClaudeCodeAgent().answer(_task(), self.get_scratch_space())
        self.assertEqual(res.answer, "0.5")
        self.assertEqual(res.cost_usd, 0.12)
        self.assertEqual(res.tokens_in, 150)
        self.assertEqual(res.tokens_out, 20)
        self.assertIsNone(res.error)
        self.assertEqual([s["kind"] for s in res.trace], ["text", "tool_call", "tool_result"])
        self.assertIn("ls", res.trace[1]["input"])
        self.assertEqual(res.trace[2]["output"], "data.csv")

    def test_smolagents_needs_model(self) -> None:
        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: ""}):
            res = radsbtaag.SmolagentsAgent().answer(_task(), self.get_scratch_space())
        self.assertIn(radsbtaag.MODEL_ENV, res.error)

    def test_oracle(self) -> None:
        res = radsbtaag.OracleAgent().answer(_task(gold="0.5"), "")
        self.assertEqual(radsbben.score(_task(gold="0.5"), res.answer), 1.0)


# #############################################################################
# Test_run_benchmarks
# #############################################################################


class Test_run_benchmarks(hunitest.TestCase):
    def _run(self, runs_file: str, agent: radsbtaag.TaskAgent, tasks) -> int:
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=agent
        ), umock.patch.object(radsbben, "load_sample", return_value=tasks):
            return radsbrube.run(["fixed"], ["qrdata"], runs_file=runs_file)

    def test_run_scores_and_resumes(self) -> None:
        """
        Runs are scored and written once; a crash scores 0 and is kept.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        tasks = [_task("1", "0.5"), _task("2", "0.9"), _task("boom", "0.5")]
        self.assertEqual(self._run(runs, _FixedAgent("FINAL 0.5"), tasks), 3)
        self.assertEqual(self._run(runs, _FixedAgent("FINAL 0.5"), tasks), 0)
        with open(runs, encoding="utf-8") as f:
            rows = {r["task_id"]: r for r in map(json.loads, f)}
        self.assertEqual(rows["1"]["score"], 1.0)
        self.assertEqual(rows["2"]["score"], 0.0)
        self.assertEqual(rows["boom"]["score"], 0.0)
        self.assertIn("agent crashed", rows["boom"]["error"])
        summary = radsbrube.summarize(runs)[0]
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["accuracy"], 1 / 3)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["cost_usd"], 0.02)

    def test_workdir_copies_files(self) -> None:
        scratch = self.get_scratch_space()
        src = os.path.join(scratch, "in.csv")
        with open(src, "w", encoding="utf-8") as f:
            f.write("a\n1\n")
        task = radsbben.Task("qrdata", "7", "q", [src], "1", {})
        workdir = radsbrube.make_workdir(task, os.path.join(scratch, "work"), "fixed")
        self.assertEqual(os.listdir(workdir), ["in.csv"])

    def test_bootstrap_ci(self) -> None:
        lo, hi = radsbrube.bootstrap_ci([1.0] * 5 + [0.0] * 5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(radsbrube.bootstrap_ci([1.0, 1.0]), (1.0, 1.0))

    def test_retry_errors(self) -> None:
        """
        `retry_errors` reruns only failed tasks, and the summary keeps the latest.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        tasks = [_task("1", "0.5"), _task("boom", "0.5")]
        self._run(runs, _FixedAgent("0.5"), tasks)
        self.assertEqual(radsbrube.summarize(runs)[0]["errors"], 1)
        # The crash is fixed: only the failed task runs again.
        fixed = _FixedAgent("0.5")
        fixed.answer = lambda task, workdir: radsbtaag.TaskResult(answer="0.5")
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=fixed
        ), umock.patch.object(radsbben, "load_sample", return_value=tasks):
            n = radsbrube.run(["fixed"], ["qrdata"], runs_file=runs, retry_errors=True)
        self.assertEqual(n, 1)
        summary = radsbrube.summarize(runs)[0]
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["accuracy"], 1.0)

    def test_stops_after_errors_in_a_row(self) -> None:
        """
        Many failures in a row stop the run instead of burning every task.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        tasks = [_task(str(i)) for i in range(8)]
        broken = _FixedAgent("x")
        broken.answer = lambda task, workdir: radsbtaag.TaskResult(error="limit")
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=broken
        ), umock.patch.object(radsbben, "load_sample", return_value=tasks):
            with self.assertRaises(radsbrube.TooManyErrors):
                radsbrube.run(["fixed"], ["qrdata"], runs_file=runs)
        self.assertEqual(len(radsbrube.latest_runs(runs)), 5)

    def test_stops_on_quota(self) -> None:
        """
        A usage quota stops the run at the first task that hits it.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        tasks = [_task(str(i)) for i in range(4)]
        quota = _FixedAgent("x")
        quota.answer = lambda task, workdir: radsbtaag.TaskResult(
            error="RateLimitError: Rate limit exceeded: free-models-per-day"
        )
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=quota
        ), umock.patch.object(radsbben, "load_sample", return_value=tasks):
            with self.assertRaises(radsbrube.TooManyErrors):
                radsbrube.run(["fixed"], ["qrdata"], runs_file=runs)
        self.assertEqual(len(radsbrube.latest_runs(runs)), 1)

    def test_stops_before_running_without_model(self) -> None:
        """
        A missing `BAKEOFF_MODEL` stops the run before any task.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: ""}), umock.patch.object(
            radsbben, "load_sample", return_value=[_task()]
        ):
            with self.assertRaises(radsbrube.TooManyErrors) as cm:
                radsbrube.run(["smolagents"], ["qrdata"], runs_file=runs)
        self.assertIn(radsbtaag.MODEL_ENV, str(cm.exception))
        self.assertFalse(os.path.exists(runs) and os.path.getsize(runs))


# #############################################################################
# Test_error_kinds
# #############################################################################


class Test_error_kinds(hunitest.TestCase):
    def test_api_and_quota_errors(self) -> None:
        """
        Model-API failures and quotas are told apart from agent failures.
        """
        self.assertTrue(radsbtaag.is_api_error("litellm.AuthenticationError: User not found"))
        self.assertTrue(radsbtaag.is_api_error("Planner invocation failed: RateLimitError"))
        self.assertFalse(radsbtaag.is_api_error("Max step limit reached (10)"))
        self.assertFalse(radsbtaag.is_api_error("CodeValidationError: Call to 'open' is not allowed."))
        self.assertTrue(radsbtaag.is_quota_error("Rate limit exceeded: free-models-per-day"))
        self.assertFalse(radsbtaag.is_quota_error("Rate limit exceeded: 20 requests per minute"))

    def test_claude_code_needs_claude_model(self) -> None:
        """
        Claude Code refuses a non-Claude `BAKEOFF_MODEL`; LiteLLM agents need one.
        """
        env = {radsbtaag.MODEL_ENV: "openrouter/nvidia/nemotron:free"}
        with umock.patch.dict(os.environ, env):
            self.assertIn("Claude", radsbtaag.ClaudeCodeAgent().config_error())
            self.assertIsNone(radsbtaag.SmolagentsAgent().config_error())
        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: ""}):
            self.assertIsNone(radsbtaag.ClaudeCodeAgent().config_error())
            self.assertIn(radsbtaag.MODEL_ENV, radsbtaag.SmolagentsAgent().config_error())

    def test_smolagents_does_not_retry_quota(self) -> None:
        """
        smolagents retries per-minute rate limits but not a daily quota.
        """
        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "openrouter/x/y"}):
            model = radsbtaag.SmolagentsAgent()._model()
        retry = model.retryer.retry_predicate
        self.assertTrue(retry(RuntimeError("429 Rate limit exceeded: per-minute")))
        self.assertFalse(retry(RuntimeError("429 Rate limit exceeded: free-models-per-day")))


# #############################################################################
# Test_build_prompt
# #############################################################################


class Test_build_prompt(hunitest.TestCase):
    def test_libraries(self) -> None:
        """
        The prompt lists the shared libraries unless an agent passes its own.
        """
        workdir = self.get_scratch_space()
        task = radsbben.Task(
            benchmark="qrdata", task_id="1", question="Q?", files=[], gold=None
        )
        self.assertIn(radsbtaag.LIBRARIES, radsbtaag.build_prompt(task, workdir))
        prompt = radsbtaag.build_prompt(task, workdir, libraries="pandas only")
        self.assertIn("(pandas only)", prompt)
        self.assertNotIn("statsmodels", prompt)


# #############################################################################
# Test_trace
# #############################################################################


class Test_trace(hunitest.TestCase):
    def test_trace_step_clips_and_drops_empty(self) -> None:
        """
        A trace step keeps non-empty fields as text and cuts long ones in the middle.
        """
        step = radsbtaag.trace_step("code", code="a" * 5000, output="", error=None,
                                    input={"command": "ls"})
        self.assertEqual(set(step), {"kind", "code", "input"})
        self.assertLess(len(step["code"]), 4100)
        self.assertIn("chars cut", step["code"])
        self.assertTrue(step["code"].startswith("a") and step["code"].endswith("a"))
        self.assertEqual(step["input"], '{"command": "ls"}')

    def test_cap_trace_keeps_both_ends(self) -> None:
        trace = [radsbtaag.trace_step("code", code=str(i)) for i in range(150)]
        capped = radsbtaag.cap_trace(trace, max_steps=10)
        self.assertEqual(len(capped), 11)
        self.assertEqual(capped[0]["code"], "0")
        self.assertEqual(capped[5]["kind"], "cut")
        self.assertEqual(capped[-1]["code"], "149")

    def test_runner_writes_trace_file(self) -> None:
        """
        The runner writes each trace to its own file and keeps it out of the runs file.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=_TracedAgent()
        ), umock.patch.object(radsbben, "load_sample", return_value=[_task("a/1")]):
            radsbrube.run(["traced"], ["qrdata"], runs_file=runs)
        with open(runs, encoding="utf-8") as f:
            row = json.loads(f.readline())
        self.assertNotIn("trace", row)
        self.assertEqual(row["trace_file"], os.path.join("traces", "traced", "qrdata", "a_1.json"))
        with open(os.path.join(os.path.dirname(runs), row["trace_file"]), encoding="utf-8") as f:
            trace = json.load(f)
        self.assertEqual(trace[1]["error"], "ZeroDivisionError")


# #############################################################################
# Test_confidence
# #############################################################################


class _ConfidentAgent(radsbtaag.TaskAgent):
    """
    Return a fixed answer and final message.
    """

    name = "confident"

    def __init__(self, answer: str, raw: str = "") -> None:
        self.answer_text = answer
        self.raw = raw

    def answer(self, task, workdir):
        return radsbtaag.TaskResult(answer=self.answer_text, raw=self.raw)


class Test_confidence(hunitest.TestCase):
    def test_split_confidence(self) -> None:
        """
        The last CONFIDENCE line is taken out; other uses of the word stay.
        """
        split = radsbtaag.split_confidence
        self.assertEqual(split("0.5\nCONFIDENCE: 80"), ("0.5", 80.0))
        self.assertEqual(split("@mean[2.1] CONFIDENCE: 65%"), ("@mean[2.1]", 65.0))
        self.assertEqual(split("B\n**Confidence:** 90.5"), ("B", 90.5))
        self.assertEqual(split("yes\nCONFIDENCE: 250"), ("yes", 100.0))
        # The line break written as two characters, as DA-Agent does.
        self.assertEqual(split("no\\nCONFIDENCE: 99"), ("no", 99.0))
        self.assertEqual(split("The 95% confidence interval is 1.2"),
                         ("The 95% confidence interval is 1.2", None))
        self.assertEqual(split(""), ("", None))

    def test_prompt_asks_for_confidence(self) -> None:
        prompt = radsbtaag.build_prompt(_task(), self.get_scratch_space())
        self.assertIn("CONFIDENCE: <a number from 0 to 100", prompt)
        self.assertIn("accepted as correct under the benchmark's scoring rules", prompt)

    def test_confidence_goes_inside_a_returned_answer(self) -> None:
        """
        What is written after a tool call or a structured answer is lost.
        """
        workdir = self.get_scratch_space()
        for finish, where in [
            (radsbtaag.FINISH_TOOL, "inside the same string"),
            (radsbtaag.FINISH_TERMINATE, "Inside the same output"),
            (radsbtaag.FINISH_PLAIN, "inside the answer text itself"),
        ]:
            prompt = radsbtaag.build_prompt(_task(), workdir, finish=finish)
            self.assertIn(where, prompt)
            self.assertNotIn("After your final answer", prompt)
            self.assertIn("CONFIDENCE: <a number from 0 to 100", prompt)

    def test_timed_answer_reads_confidence(self) -> None:
        """
        A tool-based agent puts it in the answer, which is then scored without it;
        an agent ending with FINAL ANSWER puts it only in its final message.
        """
        res = _ConfidentAgent("0.5\nCONFIDENCE: 70").timed_answer(_task(), "")
        self.assertEqual(res.answer, "0.5")
        self.assertEqual(res.confidence, 70.0)
        self.assertEqual(radsbben.score(_task(gold="0.5"), res.answer), 1.0)
        raw = "The rate is half.\nFINAL ANSWER: 0.5\nCONFIDENCE: 40"
        res = _ConfidentAgent(radsbtaag.extract_final_answer(raw), raw).timed_answer(_task(), "")
        self.assertEqual(res.answer, "0.5")
        self.assertEqual(res.confidence, 40.0)
        res = _ConfidentAgent("0.5").timed_answer(_task(), "")
        self.assertIsNone(res.confidence)

    def test_relative_runs_file(self) -> None:
        """
        The working directory is absolute even if the runs file is not, since
        agents change into it before they read the data.
        """
        seen = []

        class _Agent(_ConfidentAgent):
            def answer(self, task, workdir):
                seen.append(workdir)
                return super().answer(task, workdir)

        runs = os.path.relpath(os.path.join(self.get_scratch_space(), "runs.jsonl"))
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=_Agent("0.5")
        ), umock.patch.object(radsbben, "load_sample", return_value=[_task("1", "0.5")]):
            radsbrube.run(["confident"], ["qrdata"], runs_file=runs)
        self.assertTrue(os.path.isabs(seen[0]))
        self.assertEqual(len(radsbrube.latest_runs(runs)), 1)

    def test_runner_records_confidence(self) -> None:
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        with umock.patch.object(
            radsbtaag, "get_task_agent", return_value=_ConfidentAgent("0.5 CONFIDENCE: 85")
        ), umock.patch.object(radsbben, "load_sample", return_value=[_task("1", "0.5")]):
            radsbrube.run(["confident"], ["qrdata"], runs_file=runs)
        with open(runs, encoding="utf-8") as f:
            row = json.loads(f.readline())
        self.assertEqual((row["answer"], row["confidence"], row["score"]), ("0.5", 85.0, 1.0))
