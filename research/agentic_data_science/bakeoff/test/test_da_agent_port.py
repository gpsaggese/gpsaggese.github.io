import os
import types
import unittest.mock as umock

import helpers.hunit_test as hunitest

import research.agentic_data_science.bakeoff.benchmarks as radsbben
import research.agentic_data_science.bakeoff.da_agent_port as radsbdaap
import research.agentic_data_science.bakeoff.task_agents as radsbtaag

_PY_STEP = '''Thought: compute the mean.
Action: Python(file_path="mean.py"):
```python
import pandas as pd
print(pd.read_csv("data.csv")["x"].mean())
```'''


def _workdir(scratch: str) -> str:
    with open(os.path.join(scratch, "data.csv"), "w", encoding="utf-8") as f:
        f.write("x\n1\n2\n3\n")
    return scratch


def _scripted(responses):
    """
    Return a fake model call that replays `responses` and records the prompts.
    """
    calls = []

    def complete(messages):
        calls.append(messages)
        return responses[len(calls) - 1]

    return complete, calls


# #############################################################################
# Test_parse_action
# #############################################################################


class Test_parse_action(hunitest.TestCase):
    def test_actions(self) -> None:
        """
        DA-Agent's response formats parse into its four actions.
        """
        bash = radsbdaap.parse_action('Thought: look.\nAction: Bash(code="ls -l")')
        self.assertIsInstance(bash, radsbdaap.Bash)
        self.assertEqual(bash.code, "ls -l")
        py = radsbdaap.parse_action(_PY_STEP)
        self.assertIsInstance(py, radsbdaap.Python)
        self.assertEqual(py.filepath, "mean.py")
        self.assertIn("read_csv", py.code)
        sql = radsbdaap.parse_action(
            'Action: SQL(file_path="d.db", command="SELECT 1", output="direct")'
        )
        self.assertIsInstance(sql, radsbdaap.SQL)
        end = radsbdaap.parse_action('Action: Terminate(output="2.0")')
        self.assertIsInstance(end, radsbdaap.Terminate)
        self.assertEqual(end.output, "2.0")
        self.assertIsNone(radsbdaap.parse_action("I am not sure."))


# #############################################################################
# Test_run_da_agent
# #############################################################################


class Test_run_da_agent(hunitest.TestCase):
    def test_solves_task_in_workdir(self) -> None:
        """
        The loop runs real actions in the working directory and returns the
        `Terminate` output.
        """
        workdir = _workdir(self.get_scratch_space())
        complete, calls = _scripted(
            [
                'Thought: list files.\nAction: Bash(code="ls")',
                _PY_STEP,
                'Thought: done.\nAction: Terminate(output="2.0")',
            ]
        )
        out = radsbdaap.run_da_agent("What is the mean of x?", workdir, complete)
        self.assertTrue(out["done"])
        self.assertEqual(out["answer"], "2.0")
        self.assertEqual(out["steps"], 3)
        self.assertIn("data.csv", out["trajectory"][0][1])
        self.assertIn("2.0", out["trajectory"][1][1])
        # The system prompt is DA-Agent's, with the task and work dir filled in.
        system = calls[0][0]["content"]
        self.assertIn("What is the mean of x?", system)
        self.assertIn("## Terminate Action", system)
        self.assertIn(os.path.abspath(workdir), system)

    def test_repeated_action_stops(self) -> None:
        """
        The same action twice in a row is refused once, then ends the run.
        """
        workdir = _workdir(self.get_scratch_space())
        complete, _ = _scripted(['Action: Bash(code="ls")'] * 3)
        out = radsbdaap.run_da_agent("q", workdir, complete)
        self.assertFalse(out["done"])
        self.assertEqual(out["trajectory"][-1][1], "ERROR: Repeated action")

    def test_unparsable_responses_stop(self) -> None:
        workdir = _workdir(self.get_scratch_space())
        complete, calls = _scripted(["no action here"] * 10)
        out = radsbdaap.run_da_agent("q", workdir, complete)
        self.assertFalse(out["done"])
        self.assertEqual(len(calls), 4)


# #############################################################################
# Test_LocalEnv
# #############################################################################


class Test_LocalEnv(hunitest.TestCase):
    def test_truncation_cd_and_timeout(self) -> None:
        workdir = _workdir(self.get_scratch_space())
        os.makedirs(os.path.join(workdir, "sub"))
        env = radsbdaap.LocalEnv(workdir, timeout_s=2)
        long_obs, _ = env.step(radsbdaap.Python(code="print('x' * 5000)", filepath="a.py"))
        self.assertLess(len(long_obs), 3200)
        self.assertIn("truncated", long_obs)
        env.step(radsbdaap.Bash(code="cd sub"))
        self.assertTrue(env.work_dir.endswith("sub"))
        slow, _ = env.step(
            radsbdaap.Python(code="import time; time.sleep(5)", filepath="slow.py")
        )
        self.assertEqual(slow, "Action execution time exceeded!")


# #############################################################################
# Test_wrappers
# #############################################################################


def _task() -> radsbben.Task:
    return radsbben.Task(
        "qrdata", "1", "What is the mean of x?", [], "2", {"question_type": "numerical"}
    )


class Test_wrappers(hunitest.TestCase):
    def test_da_agent_wrapper(self) -> None:
        """
        The wrapper calls LiteLLM on `BAKEOFF_MODEL` and sums tokens.
        """
        workdir = _workdir(self.get_scratch_space())
        replies = iter(['Action: Bash(code="ls")', 'Action: Terminate(output="2")'])

        def fake_completion(model, messages, **kwargs):
            self.assertEqual(model, "anthropic/test-model")
            self.assertNotIn("top_p", kwargs)
            return types.SimpleNamespace(
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=10),
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=next(replies)))],
            )

        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "anthropic/test-model"}), \
                umock.patch("litellm.completion", fake_completion), \
                umock.patch("litellm.completion_cost", return_value=0.01):
            res = radsbtaag.DAAgent().answer(_task(), workdir)
        self.assertEqual(res.answer, "2")
        self.assertEqual(res.tokens_in, 200)
        self.assertEqual(res.tokens_out, 20)
        self.assertAlmostEqual(res.cost_usd, 0.02)
        self.assertTrue(res.extra["terminated"])
        self.assertEqual(radsbben.score(_task(), res.answer), 1.0)
        # Each action and its observation is kept for failure analysis.
        self.assertEqual(len(res.trace), 2)
        self.assertIn('Bash(code="ls")', res.trace[0]["action"])
        self.assertIn("data.csv", res.trace[0]["output"])

    def test_open_ds_star_wrapper(self) -> None:
        """
        The wrapper runs OpenDsStar from the working directory and reads its
        answer, tokens and errors.
        """
        workdir = _workdir(self.get_scratch_space())
        seen = {}

        class FakeAgent:
            def __init__(self, model, tools, max_steps, code_timeout):
                seen["max_steps"] = max_steps
                seen["tools"] = [t.name for t in tools]

            def invoke(self, query):
                seen["cwd"] = os.getcwd()
                seen["query"] = query
                return {"answer": "The mean is 2.\nFINAL ANSWER: 2", "input_tokens": 50,
                        "output_tokens": 5, "fatal_error": "", "steps_used": 2,
                        "verifier_sufficient": True,
                        "trajectory": [{"node": "n_execute", "last_step": {
                            "plan": "Load data.csv", "code": "df = load_file('data.csv')",
                            "logs": "", "execution_error": "NameError: df"}}]}

        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "anthropic/test-model"}), \
                umock.patch("OpenDsStar.agents.ds_star.open_ds_star_agent.OpenDsStarAgent", FakeAgent), \
                umock.patch("OpenDsStar.agents.utils.model_builder.ModelBuilder.build",
                            return_value=("model", "anthropic/test-model")):
            res = radsbtaag.OpenDsStarTaskAgent().answer(_task(), workdir)
        self.assertEqual(os.path.realpath(seen["cwd"]), os.path.realpath(workdir))
        self.assertNotEqual(os.path.realpath(os.getcwd()), os.path.realpath(workdir))
        self.assertIn("- data.csv", seen["query"])
        self.assertEqual(res.answer, "2")
        self.assertEqual(res.tokens_in, 50)
        self.assertIsNone(res.error)
        self.assertEqual(res.extra["steps"], 2)
        self.assertEqual(seen["tools"], ["load_file"])
        # The prompt promises only what OpenDsStar's sandbox has.
        self.assertIn("statsmodels and sklearn are not available", seen["query"])
        self.assertIn("import lines are removed", seen["query"])
        self.assertIn("open(), os, sys and pathlib are blocked", seen["query"])
        self.assertNotIn("scipy, statsmodels, sklearn)", seen["query"])
        # Each graph node's step is kept, with its code and error.
        self.assertEqual(res.trace[0]["kind"], "n_execute")
        self.assertIn("load_file", res.trace[0]["code"])
        self.assertEqual(res.trace[0]["error"], "NameError: df")

    def test_open_ds_star_confidence_only_in_finalizer(self) -> None:
        """
        The question, which all steps see, does not ask for the confidence; the
        finalizer's prompt does, and only while the agent runs.
        """
        import OpenDsStar.agents.ds_star.ds_star_state as state
        import OpenDsStar.agents.ds_star.nodes.finalizer as finalizer

        workdir = _workdir(self.get_scratch_space())
        seen = {}

        class FakeAgent:
            def __init__(self, model, tools, max_steps, code_timeout):
                pass

            def invoke(self, query):
                seen["query"] = query
                _, seen["final"] = finalizer.build_finalizer_prompt(
                    state.DSState(user_query=query, tools={})
                )
                return {"answer": "0.5\nCONFIDENCE: 60", "fatal_error": "", "steps_used": 1}

        original = finalizer.build_finalizer_prompt
        with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "anthropic/test-model"}), \
                umock.patch("OpenDsStar.agents.ds_star.open_ds_star_agent.OpenDsStarAgent", FakeAgent), \
                umock.patch("OpenDsStar.agents.utils.model_builder.ModelBuilder.build",
                            return_value=("model", "anthropic/test-model")):
            res = radsbtaag.OpenDsStarTaskAgent().timed_answer(_task(), workdir)
        self.assertNotIn("CONFIDENCE", seen["query"])
        self.assertIn(radsbtaag.CONFIDENCE_NOTE, seen["final"])
        self.assertEqual((res.answer, res.confidence), ("0.5", 60.0))
        self.assertIs(finalizer.build_finalizer_prompt, original)

    def test_open_ds_star_gave_up(self) -> None:
        """
        Running out of steps is a failed answer, not an error; a model API
        failure is an error.
        """
        workdir = _workdir(self.get_scratch_space())
        fatal = {}

        class FakeAgent:
            def __init__(self, model, tools, max_steps, code_timeout):
                pass

            def invoke(self, query):
                return {"answer": "partial", "fatal_error": fatal["msg"], "steps_used": 10}

        def run(msg):
            fatal["msg"] = msg
            with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "anthropic/test-model"}), \
                    umock.patch("OpenDsStar.agents.ds_star.open_ds_star_agent.OpenDsStarAgent", FakeAgent), \
                    umock.patch("OpenDsStar.agents.utils.model_builder.ModelBuilder.build",
                                return_value=("model", "anthropic/test-model")):
                return radsbtaag.OpenDsStarTaskAgent().answer(_task(), workdir)

        res = run("Max step limit reached (10)")
        self.assertIsNone(res.error)
        self.assertEqual(res.extra["gave_up"], "Max step limit reached (10)")
        res = run("Planner invocation failed: AuthenticationError")
        self.assertEqual(res.error, "Planner invocation failed: AuthenticationError")
        self.assertIsNone(res.extra["gave_up"])
        res = run("No steps found after verification.")
        self.assertIsNone(res.error)
        self.assertEqual(res.extra["gave_up"], "No steps found after verification.")

    def test_open_ds_star_sandbox_violation(self) -> None:
        """
        Code that breaks OpenDsStar's sandbox rules fails the task; it is not an
        error. A model-API exception stays an error.
        """
        workdir = _workdir(self.get_scratch_space())
        raised = {}

        class CodeValidationError(Exception):
            pass

        class FakeAgent:
            def __init__(self, model, tools, max_steps, code_timeout):
                pass

            def invoke(self, query):
                raise raised["exc"]

        def run(exc):
            raised["exc"] = exc
            with umock.patch.dict(os.environ, {radsbtaag.MODEL_ENV: "anthropic/test-model"}), \
                    umock.patch("OpenDsStar.agents.ds_star.open_ds_star_agent.OpenDsStarAgent", FakeAgent), \
                    umock.patch("OpenDsStar.agents.utils.model_builder.ModelBuilder.build",
                                return_value=("model", "anthropic/test-model")):
                return radsbtaag.OpenDsStarTaskAgent().timed_answer(_task(), workdir)

        res = run(CodeValidationError("Call to 'open' is not allowed."))
        self.assertIsNone(res.error)
        self.assertIn("not allowed", res.extra["gave_up"])
        res = run(RuntimeError("litellm.RateLimitError: Rate limit exceeded"))
        self.assertIn("RateLimitError", res.error)

    def test_load_file_tool(self) -> None:
        """
        `load_file` reads tables as DataFrames and refuses paths outside the
        working directory.
        """
        workdir = _workdir(self.get_scratch_space())
        with open(os.path.join(workdir, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("hello")
        load_file = radsbtaag._make_load_file_tool(workdir).func
        self.assertEqual(list(load_file("data.csv")["x"]), [1, 2, 3])
        self.assertEqual(load_file("notes.txt"), "hello")
        with self.assertRaises(ValueError):
            load_file("../outside.csv")
        with self.assertRaises(FileNotFoundError):
            load_file("missing.csv")

    def test_read_text_tool(self) -> None:
        """
        The smolagents `read_text_file` tool reads text files in the working
        directory only.
        """
        workdir = _workdir(self.get_scratch_space())
        read_text_file = radsbtaag._make_read_text_tool(workdir)
        self.assertEqual(read_text_file.name, "read_text_file")
        self.assertEqual(read_text_file(filename="data.csv"), "x\n1\n2\n3\n")
        with self.assertRaises(ValueError):
            read_text_file(filename="../outside.txt")
