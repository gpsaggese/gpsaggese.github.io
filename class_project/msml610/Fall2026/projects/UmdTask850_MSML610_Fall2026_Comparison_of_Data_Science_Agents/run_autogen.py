"""
Run an AutoGen agent setup on one (task, error kind, seed) and print the run
record as JSON.

Two setups use the same model, tool and prompt, so the comparison isolates the
effect of having several agents:

- `single`: one data-scientist agent that writes and runs Python code
- `team`: a data analyst, a modeler and a reviewer taking turns

> python run_autogen.py --mode single --task heart --error_kind clean --seed 42 --run_dir results/runs/heart/clean/autogen_single
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils  # noqa: E402

# Limits that keep each run inside the free tier's tokens-per-minute budget.
MAX_TOOL_OUTPUT_CHARS = 1200
CODE_TIMEOUT_S = 300
SINGLE_MAX_TOOL_ITERATIONS = 15
TEAM_MAX_TOOL_ITERATIONS = 6
TEAM_MAX_MESSAGES = 9
# Each agent sees the task plus its last few messages.
CONTEXT_TAIL_SIZE = 6

SINGLE_SYSTEM_MESSAGE = """You are an expert data scientist.
Solve the task by writing Python code and running it with the run_python tool.
Each tool call runs a separate script, so load the data from the files in every
script. When predictions.csv and report.md are written, reply with a short
summary and the word TERMINATE."""

ANALYST_SYSTEM_MESSAGE = """You are the data analyst in a data science team.
Use the run_python tool to inspect the data files and check their quality:
missing values, duplicate rows, columns suspiciously related to the target,
and rows that appear in both the training and test data. Write your findings and
the fixes you recommend to data_issues.md. Do not train models. End your turn
with a short summary of the issues."""

MODELER_SYSTEM_MESSAGE = """You are the modeler in a data science team.
Use the run_python tool. Read data_issues.md, clean the data as recommended,
train and validate a model, predict every test row and save predictions.csv in
the required format. Each tool call runs a separate script, so load the data
from the files in every script. End your turn with your validation score."""

REVIEWER_SYSTEM_MESSAGE = """You are the reviewer in a data science team.
Use the run_python tool to check that predictions.csv has one row per test row
and the required columns, and look for remaining problems such as data leakage,
a suspiciously high validation score, or data issues that were not handled. If
something must be fixed, explain what and stop; the team will continue.
Otherwise write report.md as the task asks and reply with the word TERMINATE."""


def make_run_python_tool(run_dir: str):
    """
    Build the `run_python` tool, which runs code inside the run directory.

    Every script is saved as `code/step_<n>.py`, so the agent's work can be
    inspected and re-run.

    :param run_dir: run directory, used as working directory
    :return: async function usable as an AutoGen tool
    """
    code_dir = os.path.join(run_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    counter = {"n": 0}

    async def run_python(code: str) -> str:
        """Run a Python script in the working directory and return its output."""
        counter["n"] += 1
        path = os.path.join(code_dir, f"step_{counter['n']:02d}.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, os.path.relpath(path, run_dir)],
                cwd=run_dir,
                capture_output=True,
                text=True,
                timeout=CODE_TIMEOUT_S,
            )
            output = proc.stdout + proc.stderr
            status = f"exit code {proc.returncode}"
        except subprocess.TimeoutExpired:
            output, status = "", f"timed out after {CODE_TIMEOUT_S}s"
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            half = MAX_TOOL_OUTPUT_CHARS // 2
            output = output[:half] + "\n... [output truncated] ...\n" + output[-half:]
        return f"[{status}]\n{output}"

    return run_python


# Retries when the provider rejects a malformed tool call (e.g. Groq's
# "Failed to parse tool call arguments as JSON"), which happens occasionally.
TOOL_CALL_RETRIES = 4


def is_tool_call_format_error(error: BaseException) -> bool:
    """
    Tell whether the provider rejected a tool call the model wrote badly.
    """
    text = str(error).lower()
    return "tool call" in text and ("parse" in text or "json" in text) or "tool_use_failed" in text


def make_model_client(config: Dict[str, str], pool: Optional[dsautils.KeyPool] = None):
    """
    Build an OpenAI-compatible model client for the configured provider.

    The client retries a request when:
    - the model writes a tool call the provider cannot parse
      (counted in `client.tool_call_retries`)
    - a key hits a rate limit: it switches to the next key of `pool`
      (counted in `client.pool.switches`)

    :param config: output of `dsautils.get_llm_config()`
    :param pool: API keys to rotate through (default: just `config["api_key"]`)
    :return: AutoGen chat completion client
    """
    from autogen_core.models import ModelInfo
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    from openai import AsyncOpenAI

    pool = pool or dsautils.KeyPool([config["api_key"]])

    class _RetryingClient(OpenAIChatCompletionClient):
        async def create(self, *args: Any, **kwargs: Any):
            format_errors = rate_limits = 0
            while True:
                try:
                    result = await super().create(*args, **kwargs)
                    pool.on_success()
                    return result
                except Exception as e:  # pylint: disable=broad-except
                    if is_tool_call_format_error(e) and format_errors < TOOL_CALL_RETRIES:
                        format_errors += 1
                        self.tool_call_retries += 1
                        continue
                    if dsautils.is_rate_limit_error(e) and rate_limits < dsautils.MAX_RATE_LIMIT_EVENTS:
                        rate_limits += 1
                        # Raises when every key is out of daily quota.
                        wait_s = pool.on_rate_limit(e)
                        # Switch the underlying OpenAI client to the new key.
                        self._client = AsyncOpenAI(
                            api_key=pool.current, base_url=config["base_url"], max_retries=1
                        )
                        if wait_s:
                            await asyncio.sleep(wait_s)
                        continue
                    raise

    client = _RetryingClient(
        model=config["model"],
        base_url=config["base_url"],
        api_key=pool.current,
        model_info=ModelInfo(
            vision=False,
            function_calling=True,
            json_output=False,
            family="unknown",
            structured_output=False,
        ),
        # Rate limits are handled above by switching keys.
        max_retries=1,
    )
    client.pool = pool
    client.tool_call_retries = 0
    return client


def _make_agent(name: str, system_message: str, client, tool, max_tool_iterations: int):
    from autogen_agentchat.agents import AssistantAgent
    from autogen_core.model_context import HeadAndTailChatCompletionContext

    return AssistantAgent(
        name,
        model_client=client,
        tools=[tool],
        system_message=system_message,
        max_tool_iterations=max_tool_iterations,
        model_context=HeadAndTailChatCompletionContext(head_size=1, tail_size=CONTEXT_TAIL_SIZE),
    )


async def run_agents(mode: str, prompt: str, run_dir: str, client) -> List[Any]:
    """
    Run the single agent or the team on the task prompt.

    :param mode: "single" or "team"
    :param prompt: task prompt from `dsautils.build_llm_prompt()`
    :param run_dir: run directory with the data files
    :param client: model client
    :return: the messages of the conversation
    """
    from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
    from autogen_agentchat.teams import RoundRobinGroupChat

    tool = make_run_python_tool(run_dir)
    if mode == "single":
        agent = _make_agent(
            "data_scientist", SINGLE_SYSTEM_MESSAGE, client, tool, SINGLE_MAX_TOOL_ITERATIONS
        )
        result = await agent.run(task=prompt)
    else:
        agents = [
            _make_agent("analyst", ANALYST_SYSTEM_MESSAGE, client, tool, TEAM_MAX_TOOL_ITERATIONS),
            _make_agent("modeler", MODELER_SYSTEM_MESSAGE, client, tool, TEAM_MAX_TOOL_ITERATIONS),
            _make_agent("reviewer", REVIEWER_SYSTEM_MESSAGE, client, tool, TEAM_MAX_TOOL_ITERATIONS),
        ]
        termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(
            TEAM_MAX_MESSAGES
        )
        team = RoundRobinGroupChat(agents, termination_condition=termination)
        result = await team.run(task=prompt)
    return list(result.messages)


def save_transcript(messages: List[Any], path: str) -> None:
    """
    Write the conversation as markdown, for scoring and debugging.
    """
    with open(path, "w") as f:
        for msg in messages:
            text = msg.to_text() if hasattr(msg, "to_text") else str(getattr(msg, "content", msg))
            f.write(f"## {msg.source} ({type(msg).__name__})\n\n{text[:4000]}\n\n")


def run(
    task: str,
    error_kind: str,
    seed: int,
    run_dir: str,
    mode: str,
    client=None,
) -> Dict[str, Any]:
    """
    Run one AutoGen setup end to end and return the run record.

    :param client: model client; built from the configured provider if None
    """
    os.makedirs(run_dir, exist_ok=True)
    inputs = dsautils.make_run_inputs(task, error_kind, seed=seed)
    paths = dsautils.save_agent_inputs(inputs, run_dir)
    prompt = dsautils.build_llm_prompt(inputs, paths)
    if client is None:
        client = make_model_client(dsautils.get_llm_config(), dsautils.make_key_pool(run_dir))
    notes = ""
    messages: List[Any] = []
    with dsautils.Timer() as t:
        try:
            messages = asyncio.run(run_agents(mode, prompt, run_dir, client))
        except Exception as e:  # pylint: disable=broad-except
            if dsautils.is_rate_limit_error(e):
                # Out of free quota: fail, so the grid retries this run later.
                raise
            notes = f"agent error: {type(e).__name__}: {e}"[:300]
    save_transcript(messages, os.path.join(run_dir, "transcript.md"))
    usage = client.total_usage()
    agent = f"autogen_{mode}"
    record = dsautils.finish_llm_run(
        inputs,
        agent,
        run_dir,
        runtime_s=t.seconds,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        notes=notes,
    )
    record["n_messages"] = len(messages)
    record["tool_call_retries"] = getattr(client, "tool_call_retries", 0)
    record["key_switches"] = getattr(getattr(client, "pool", None), "switches", 0)
    record["n_code_steps"] = len(os.listdir(os.path.join(run_dir, "code")))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--error_kind", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--mode", choices=["single", "team"], required=True)
    args = parser.parse_args()
    record = run(args.task, args.error_kind, args.seed, args.run_dir, args.mode)
    # Last line of stdout: the record, read by the utils.
    print(json.dumps(record, default=str))


if __name__ == "__main__":
    main()
