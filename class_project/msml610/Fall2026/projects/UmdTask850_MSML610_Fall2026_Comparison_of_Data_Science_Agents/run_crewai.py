"""
Run a CrewAI crew on one (task, error kind, seed) and print the run record as
JSON.

The crew mirrors the AutoGen team, so the two multi-agent frameworks can be
compared: a data analyst, a modeler and a reviewer work through three tasks in
order, with the same model, prompt and `run_python` tool.

> python run_crewai.py --task heart --error_kind clean --seed 42 --run_dir results/runs/heart/clean/crewai
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# CrewAI sends anonymous usage data by default; turn it off.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils  # noqa: E402

# Same budget per agent as the AutoGen team.
MAX_ITER_PER_AGENT = 8

ANALYST = {
    "role": "Data analyst",
    "goal": "Find every data quality problem in the training and test files before any model is trained.",
    "backstory": (
        "You check data for missing values, duplicate rows, columns suspiciously related "
        "to the target, and rows that appear in both the training and test data. You "
        "never train models."
    ),
}
MODELER = {
    "role": "Modeler",
    "goal": "Clean the data as the analyst recommends, train and validate a model, and predict every test row.",
    "backstory": (
        "You write careful, reproducible Python. Each tool call runs a separate script, "
        "so you load the data from the files in every script."
    ),
}
REVIEWER = {
    "role": "Reviewer",
    "goal": "Check the predictions and the modeling for remaining problems, then write the final report.",
    "backstory": (
        "You look for data leakage, suspiciously high validation scores and data issues "
        "that were not handled, and you verify the predictions file."
    ),
}


def make_rotating_llm(config: Dict[str, str], pool: dsautils.KeyPool, make_inner=None):
    """
    Build a CrewAI LLM that switches API keys when one hits a rate limit.

    :param config: output of `dsautils.get_llm_config()`
    :param pool: API keys to rotate through
    :param make_inner: function `api_key -> CrewAI LLM` (default: Groq through
        CrewAI's OpenAI-compatible client)
    :return: CrewAI LLM
    """
    from crewai import LLM
    from crewai.llms.base_llm import BaseLLM
    from pydantic import PrivateAttr

    if make_inner is None:
        def make_inner(api_key: str):
            return LLM(
                model=config["model"],
                provider="openai",
                base_url=config["base_url"],
                api_key=api_key,
                max_retries=1,
            )

    class RotatingLLM(BaseLLM):
        _inners: Dict[str, Any] = PrivateAttr(default_factory=dict)

        def _inner(self):
            key = pool.current
            if key not in self._inners:
                self._inners[key] = make_inner(key)
            return self._inners[key]

        def call(self, messages, tools=None, callbacks=None, available_functions=None,
                 from_task=None, from_agent=None, response_model=None):
            rate_limits = 0
            while True:
                try:
                    result = self._inner().call(
                        messages,
                        tools=tools,
                        callbacks=callbacks,
                        available_functions=available_functions,
                        from_task=from_task,
                        from_agent=from_agent,
                        response_model=response_model,
                    )
                    pool.on_success()
                    return result
                except Exception as e:  # pylint: disable=broad-except
                    if dsautils.is_rate_limit_error(e) and rate_limits < dsautils.MAX_RATE_LIMIT_EVENTS:
                        rate_limits += 1
                        # Raises when every key is out of daily quota.
                        time.sleep(pool.on_rate_limit(e))
                        continue
                    raise

        def supports_function_calling(self) -> bool:
            return bool(self._inner().supports_function_calling())

        def token_usage(self) -> Dict[str, int]:
            """
            Sum prompt and completion tokens over all keys used.
            """
            total = {"prompt": 0, "completion": 0}
            for inner in self._inners.values():
                summary = inner.get_token_usage_summary() if hasattr(inner, "get_token_usage_summary") else None
                total["prompt"] += getattr(summary, "prompt_tokens", 0) or 0
                total["completion"] += getattr(summary, "completion_tokens", 0) or 0
            return total

    return RotatingLLM(model=config["model"])


def build_crew(prompt: str, run_dir: str, llm):
    """
    Build the crew: three agents with one task each, run in order.

    :param prompt: task prompt from `dsautils.build_llm_prompt()`
    :param run_dir: run directory with the data files
    :param llm: CrewAI LLM shared by the agents
    :return: (crew, run_python counter dir)
    """
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool

    runner = dsautils.make_python_runner(run_dir)

    @tool("run_python")
    def run_python(code: str) -> str:
        """Run a Python script in the working directory and return its output."""
        return runner(code)

    def _agent(spec: Dict[str, str]):
        return Agent(
            **spec,
            llm=llm,
            tools=[run_python],
            max_iter=MAX_ITER_PER_AGENT,
            allow_delegation=False,
            verbose=False,
        )

    analyst, modeler, reviewer = _agent(ANALYST), _agent(MODELER), _agent(REVIEWER)
    analysis = Task(
        description=prompt + "\nYour part: inspect the data and write your findings and recommended fixes to data_issues.md. Do not train models.",
        expected_output="A short list of the data issues found, with counts and the fix recommended for each.",
        agent=analyst,
    )
    modeling = Task(
        description=prompt + "\nYour part: read data_issues.md, clean the data as recommended, train and validate a model, and save predictions.csv in the required format.",
        expected_output="The model used and its validation score.",
        agent=modeler,
        context=[analysis],
    )
    review = Task(
        description=prompt + "\nYour part: check predictions.csv (one row per test row, required columns), look for leakage or unhandled issues, then write report.md as the task asks.",
        expected_output="Confirmation that report.md is written, with any remaining concerns.",
        agent=reviewer,
        context=[analysis, modeling],
    )
    return Crew(
        agents=[analyst, modeler, reviewer],
        tasks=[analysis, modeling, review],
        process=Process.sequential,
        verbose=False,
    )


def run(task: str, error_kind: str, seed: int, run_dir: str, llm=None, pool=None) -> Dict[str, Any]:
    """
    Run the crew end to end and return the run record.

    :param llm: CrewAI LLM; built from the configured provider if None
    :param pool: key pool; built from the configured keys if None
    """
    os.makedirs(run_dir, exist_ok=True)
    inputs = dsautils.make_run_inputs(task, error_kind, seed=seed)
    paths = dsautils.save_agent_inputs(inputs, run_dir)
    prompt = dsautils.build_llm_prompt(inputs, paths)
    pool = pool or dsautils.make_key_pool(run_dir)
    if llm is None:
        llm = make_rotating_llm(dsautils.get_llm_config(), pool)
    crew = build_crew(prompt, run_dir, llm)
    notes = ""
    transcript: List[str] = []
    with dsautils.Timer() as t:
        try:
            output = crew.kickoff()
            for task_output in getattr(output, "tasks_output", []) or []:
                transcript.append(f"## {task_output.agent}\n\n{str(task_output.raw)[:4000]}\n")
        except Exception as e:  # pylint: disable=broad-except
            if dsautils.is_rate_limit_error(e):
                # Out of free quota: fail, so the grid retries this run later.
                raise
            notes = f"agent error: {type(e).__name__}: {e}"[:300]
    with open(os.path.join(run_dir, "transcript.md"), "w") as f:
        f.write("\n".join(transcript))
    usage = llm.token_usage() if hasattr(llm, "token_usage") else {"prompt": None, "completion": None}
    record = dsautils.finish_llm_run(
        inputs,
        "crewai",
        run_dir,
        runtime_s=t.seconds,
        prompt_tokens=usage["prompt"],
        completion_tokens=usage["completion"],
        notes=notes,
    )
    record["n_code_steps"] = len(os.listdir(os.path.join(run_dir, "code")))
    record["key_switches"] = pool.switches
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--error_kind", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    record = run(args.task, args.error_kind, args.seed, args.run_dir)
    # Last line of stdout: the record, read by the utils.
    print(json.dumps(record, default=str))


if __name__ == "__main__":
    main()
