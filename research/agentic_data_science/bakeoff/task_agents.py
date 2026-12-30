"""
Agents that answer benchmark tasks.

Each agent gets one `benchmarks.Task` and a private working directory that holds
copies of the task's data files, and returns a `TaskResult` with its final
answer plus cost and usage. The runner (`run_benchmarks.py`) scores the answer.

| Name        | Agent                                  | Model                        |
| :---------- | :------------------------------------- | :--------------------------- |
| claude_code | Claude Code, through the Agent SDK     | `BAKEOFF_MODEL` or default   |
| smolagents  | Hugging Face smolagents `CodeAgent`    | `BAKEOFF_MODEL` (LiteLLM id) |
| da_agent    | DA-Agent from DA-Code, run locally     | `BAKEOFF_MODEL` (LiteLLM id) |
| open_ds_star| OpenDsStar, IBM's open DS-STAR         | `BAKEOFF_MODEL` (LiteLLM id) |
| oracle      | Returns the gold answer (testing only) | none                         |

All LLM agents receive the same prompt (`build_prompt`) and must end with
`FINAL ANSWER: ...`, so differences come from the agent, not the instructions.
"""

import abc
import asyncio
import contextlib
import json
import logging
import os
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple, Type

import research.agentic_data_science.bakeoff.benchmarks as radsbben

_LOG = logging.getLogger(__name__)

# Model used by every LLM agent, so the comparison is between agents.
MODEL_ENV = "BAKEOFF_MODEL"

# Text of model-API failures: these are errors on our side (key, limits,
# outages), not the agent failing the task.
_API_ERROR_MARKERS = (
    "litellm.",
    "AuthenticationError",
    "RateLimitError",
    "APIConnectionError",
    "APIError",
    "ServiceUnavailable",
    "InternalServerError",
    "Timeout",
)
# Text of usage limits that last until a reset or a top-up: retrying is useless.
_QUOTA_MARKERS = (
    "free-models-per-day",
    "insufficient credits",
    "requires more credits",
    "exceeded your current quota",
)


def is_api_error(text: Optional[str]) -> bool:
    """
    Return whether `text` describes a failure of the model API.
    """
    return bool(text) and any(m in text for m in _API_ERROR_MARKERS)


def is_quota_error(text: Optional[str]) -> bool:
    """
    Return whether `text` describes a usage limit that retrying cannot fix.
    """
    low = (text or "").lower()
    return any(m in low for m in _QUOTA_MARKERS)

_PROMPT = """You are a data scientist. Answer the question below using the data files.

Data files (in your working directory):
{files}

Question:
{question}

You can write and run Python code ({libraries}).
Work only inside your working directory. {finish}
{confidence}
"""

# Libraries an agent's code can use; the prompt must not promise more.
LIBRARIES = "pandas, numpy, scipy, statsmodels, sklearn"

# How an agent hands back its answer.
FINISH_MARKER = (
    "When you are done, end your reply with one line in exactly this form:\n"
    "FINAL ANSWER: <your answer, in the format the question asks for>"
)
FINISH_TOOL = (
    "When you are done, call final_answer with your answer, in the format the "
    "question asks for."
)
FINISH_TERMINATE = (
    "When you are done, use the Terminate action with your answer, in the format "
    "the question asks for, as its output."
)
FINISH_PLAIN = "Give your final answer in the format the question asks for."

# Every agent also states how likely its answer is to be right, for calibration.
# The line is removed from the answer before scoring.
# An agent that hands back its answer through a tool or a structured field loses
# whatever it writes after it, so the line must go inside the answer itself.
_CONFIDENCE_PLACE = {
    FINISH_MARKER: "After your final answer, add one more line in exactly this form:",
    FINISH_TOOL: (
        "Pass one string to final_answer: your answer, then a new last line in "
        "exactly this form, inside the same string:"
    ),
    FINISH_TERMINATE: (
        "Inside the same output, after your answer, add a new last line in exactly "
        "this form:"
    ),
    FINISH_PLAIN: (
        "The final answer you return must end with a new last line in exactly this "
        "form, inside the answer text itself:"
    ),
}
CONFIDENCE_NOTE = (
    "CONFIDENCE: <a number from 0 to 100: your estimated probability that your "
    "final answer will be accepted as correct under the benchmark's scoring rules>"
)
_CONFIDENCE_RE = re.compile(
    # Some agents write the line break as the two characters "\\n".
    r"(?:(?:\\n)+\s*\**|\**\b)CONFIDENCE\s*[:=]\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%?", re.IGNORECASE
)


@dataclass
class TaskResult:
    """
    What an agent returns for one task.

    :param answer: final answer text; empty if the agent gave none
    :param raw: full final message of the agent, for failure analysis
    :param tokens_in: input tokens used, if known
    :param tokens_out: output tokens used, if known
    :param cost_usd: cost in US dollars, if known
    :param runtime_s: wall-clock seconds, filled by `TaskAgent.timed_answer`
    :param error: None on success, otherwise the error text
    :param model: model id the agent used
    :param trace: the agent's steps (code, tool calls, outputs, errors), for
        failure analysis; the runner writes it to its own file
    :param confidence: the agent's stated probability (0-100) that its answer
        is correct, or None if it gave none
    """

    answer: str = ""
    raw: str = ""
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    cost_usd: Optional[float] = None
    runtime_s: Optional[float] = None
    error: Optional[str] = None
    model: Optional[str] = None
    extra: Dict = field(default_factory=dict)
    trace: List[Dict[str, str]] = field(default_factory=list)
    confidence: Optional[float] = None


# Each trace field keeps its start and end, and a trace keeps its first and last
# steps, so a long run stays readable and its file stays small.
TRACE_MAX_CHARS = 4000
TRACE_MAX_STEPS = 100


def _clip(text: Any, max_chars: int = TRACE_MAX_CHARS) -> str:
    """
    Return `text` as a string, cut in the middle if it is longer than `max_chars`.
    """
    if not isinstance(text, str):
        text = json.dumps(text, default=str) if isinstance(text, (dict, list)) else str(text)
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n...[{len(text) - max_chars} chars cut]...\n{text[-half:]}"


def trace_step(kind: str, **fields: Any) -> Dict[str, str]:
    """
    Build one trace entry: its kind and each non-empty field as clipped text.

    E.g., `trace_step("code", code="df.mean()", error="NameError: df")`.
    """
    step = {"kind": kind}
    step.update({k: _clip(v) for k, v in fields.items() if v not in (None, "", [], {})})
    return step


def cap_trace(trace: List[Dict[str, str]], max_steps: int = TRACE_MAX_STEPS) -> List[Dict[str, str]]:
    """
    Keep the first and last steps of a trace longer than `max_steps`.
    """
    if len(trace) <= max_steps:
        return trace
    half = max_steps // 2
    cut = trace_step("cut", text=f"{len(trace) - max_steps} steps cut")
    return trace[:half] + [cut] + trace[-half:]


def build_prompt(
    task: radsbben.Task,
    workdir: str,
    finish: str = FINISH_MARKER,
    libraries: str = LIBRARIES,
    ask_confidence: bool = True,
) -> str:
    """
    Build the prompt every LLM agent receives.

    :param finish: how to hand back the answer
    :param libraries: what the agent's code can use; differs only when an
        agent's own sandbox offers less
    :param ask_confidence: False if the agent is asked for its confidence only
        when it writes the final answer (OpenDsStar)
    """
    files = [os.path.relpath(f, workdir) for f in workdir_files(workdir)]
    listing = "\n".join(f"- {f}" for f in files) or "- (none)"
    return _PROMPT.format(
        files=listing, question=task.question, finish=finish, libraries=libraries,
        confidence=confidence_request(finish) if ask_confidence else "",
    ).rstrip() + "\n"


def confidence_request(finish: str) -> str:
    """
    Return the text that asks for a confidence, placed as `finish` needs it.
    """
    return f"{_CONFIDENCE_PLACE[finish]}\n{CONFIDENCE_NOTE}"


def workdir_files(workdir: str) -> List[str]:
    out = []
    for dirpath, _, names in os.walk(workdir):
        out.extend(os.path.join(dirpath, n) for n in sorted(names))
    return sorted(out)


def split_confidence(text: str) -> Tuple[str, Optional[float]]:
    """
    Take the last `CONFIDENCE: <n>` out of `text`.

    E.g., "0.5\nCONFIDENCE: 80" -> ("0.5", 80.0). A value above 100 is capped.

    :return: the text without the confidence, and the confidence (0-100) or None
    """
    matches = list(_CONFIDENCE_RE.finditer(text or ""))
    if not matches:
        return text, None
    last = matches[-1]
    rest = (text[: last.start()] + text[last.end():]).strip()
    return rest, min(float(last.group(1)), 100.0)


def extract_final_answer(text: str) -> str:
    """
    Return what follows the last `FINAL ANSWER:` marker, or "" if there is none.
    """
    matches = re.findall(r"FINAL ANSWER:\s*(.*)", text or "", re.IGNORECASE)
    if not matches:
        return ""
    return matches[-1].strip().strip("`").strip()


# #############################################################################
# TaskAgent
# #############################################################################


class TaskAgent(abc.ABC):
    """
    Base class of every agent that answers benchmark tasks.
    """

    name: str = "task_agent"
    # Whether the agent needs `BAKEOFF_MODEL` to run.
    needs_model: bool = False

    def config_error(self) -> Optional[str]:
        """
        Return why the agent cannot run with the current settings, or None.

        The runner checks this before any task, so a missing setting stops the
        run instead of being recorded as one failed task after another.
        """
        if self.needs_model and not os.environ.get(MODEL_ENV):
            return f"{self.name}: set {MODEL_ENV} to a LiteLLM model id"
        return None

    @abc.abstractmethod
    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        """
        Answer `task`, reading its data files from `workdir`.
        """

    def timed_answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        """
        Run `answer`, timing it and recording a crash as a failed result.
        """
        start = time.perf_counter()
        try:
            res = self.answer(task, workdir)
        except Exception:  # pylint: disable=broad-except
            res = TaskResult(error=traceback.format_exc(limit=5))
        res.runtime_s = round(time.perf_counter() - start, 2)
        # The confidence is in the answer (tool-based agents) or only in the
        # final message (agents that end with FINAL ANSWER).
        res.answer, conf = split_confidence(res.answer)
        if conf is None:
            _, conf = split_confidence(res.raw)
        res.confidence = conf
        return res


class OracleAgent(TaskAgent):
    """
    Answer with the gold answer: checks the pipeline end to end without an LLM.

    Never report its score as a result.
    """

    name = "oracle"

    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        return TaskResult(answer=radsbben.gold_as_prediction(task), model="none")


# #############################################################################
# Claude Code
# #############################################################################


class ClaudeCodeAgent(TaskAgent):
    """
    Claude Code running headless through the Claude Agent SDK.

    It uses the user's Claude Code login or `ANTHROPIC_API_KEY`. User settings and
    CLAUDE.md files are not loaded, so every run starts from the same state.
    """

    name = "claude_code"

    def config_error(self) -> Optional[str]:
        model = os.environ.get(MODEL_ENV)
        if model and "claude" not in model.lower():
            return (f"claude_code runs only Claude models, but {MODEL_ENV}={model}; "
                    "run it separately, without that setting")
        return None

    def __init__(
        self, max_turns: int = 30, timeout_s: int = 600, max_budget_usd: float = 1.0
    ) -> None:
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        self.max_budget_usd = max_budget_usd
        self.model = os.environ.get(MODEL_ENV) or None

    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        return asyncio.run(
            asyncio.wait_for(self._answer(task, workdir), timeout=self.timeout_s)
        )

    async def _answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        import claude_agent_sdk as cas

        options = cas.ClaudeAgentOptions(
            cwd=workdir,
            allowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep"],
            max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd,
            model=self.model,
            setting_sources=[],
        )
        final: Optional[cas.ResultMessage] = None
        trace: List[Dict[str, str]] = []
        async for msg in cas.query(prompt=build_prompt(task, workdir), options=options):
            if isinstance(msg, cas.ResultMessage):
                final = msg
            else:
                trace.extend(_claude_steps(msg))
        if final is None:
            return TaskResult(error="No result message from Claude Code", trace=cap_trace(trace))
        usage = final.usage or {}
        raw = final.result or ""
        return TaskResult(
            answer=extract_final_answer(raw),
            raw=raw,
            tokens_in=_sum_keys(usage, "input_tokens", "cache_read_input_tokens",
                                "cache_creation_input_tokens"),
            tokens_out=usage.get("output_tokens"),
            cost_usd=final.total_cost_usd,
            error=f"Claude Code: {final.subtype}" if final.is_error else None,
            model=self.model or ",".join(sorted(final.model_usage or {})) or None,
            extra={"num_turns": final.num_turns},
            trace=cap_trace(trace),
        )


def _claude_steps(msg: Any) -> List[Dict[str, str]]:
    """
    Turn the content blocks of one Claude Code message into trace steps.
    """
    steps = []
    content = getattr(msg, "content", None)
    if not isinstance(content, list):
        return steps
    for block in content:
        name = type(block).__name__
        if name == "TextBlock":
            steps.append(trace_step("text", text=block.text))
        elif name == "ToolUseBlock":
            steps.append(trace_step("tool_call", tool=block.name, input=block.input))
        elif name == "ToolResultBlock":
            steps.append(trace_step(
                "tool_result", output=block.content,
                error="tool error" if getattr(block, "is_error", False) else None,
            ))
    return steps


def _sum_keys(d: Dict, *keys: str) -> Optional[int]:
    vals = [d[k] for k in keys if isinstance(d.get(k), int)]
    return sum(vals) if vals else None


# #############################################################################
# smolagents
# #############################################################################


class SmolagentsAgent(TaskAgent):
    """
    Hugging Face smolagents `CodeAgent`: it acts by writing Python code.

    The model is a LiteLLM id from `BAKEOFF_MODEL` (e.g. an `anthropic/...` id);
    the matching API key must be set (e.g. `ANTHROPIC_API_KEY`).
    """

    name = "smolagents"
    needs_model = True

    _IMPORTS = [
        "pandas", "numpy", "scipy", "scipy.*", "statsmodels", "statsmodels.*",
        "sklearn", "sklearn.*", "json", "math", "statistics", "re", "os",
        "os.path", "collections", "datetime", "itertools",
    ]

    def __init__(self, max_steps: int = 20) -> None:
        self.max_steps = max_steps
        self.model_id = os.environ.get(MODEL_ENV)

    def _model(self) -> Any:
        """
        Build the LiteLLM model, retrying per-minute rate limits but not quotas.

        smolagents waits about 2, 5 and 14 minutes between retries of any rate
        limit; for a daily quota every retry fails, so give up at once.
        """
        import smolagents
        import smolagents.models

        model = smolagents.LiteLLMModel(model_id=self.model_id)
        model.retryer.retry_predicate = lambda e: (
            smolagents.models.is_rate_limit_error(e) and not is_quota_error(str(e))
        )
        return model

    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        if not self.model_id:
            return TaskResult(error=f"Set {MODEL_ENV} to a LiteLLM model id")
        import smolagents

        agent = smolagents.CodeAgent(
            tools=[_make_read_text_tool(workdir)],
            model=self._model(),
            additional_authorized_imports=self._IMPORTS,
            max_steps=self.max_steps,
            verbosity_level=0,
        )
        prompt = build_prompt(task, workdir, finish=FINISH_TOOL)
        # The local executor resolves relative paths against the process cwd.
        cwd = os.getcwd()
        os.chdir(workdir)
        try:
            out = agent.run(prompt)
        finally:
            os.chdir(cwd)
        counts = agent.monitor.get_total_token_counts()
        trace = [
            trace_step(
                "step",
                code=getattr(step, "code_action", None) or getattr(step, "model_output", None),
                output=getattr(step, "observations", None),
                error=getattr(step, "error", None),
            )
            for step in agent.memory.steps
            if type(step).__name__ == "ActionStep"
        ]
        return TaskResult(
            answer=str(out).strip(),
            raw=str(out),
            tokens_in=counts.input_tokens,
            tokens_out=counts.output_tokens,
            cost_usd=_litellm_cost(self.model_id, counts.input_tokens, counts.output_tokens),
            model=self.model_id,
            trace=cap_trace(trace),
        )


def _litellm_cost(model: str, tokens_in: int, tokens_out: int) -> Optional[float]:
    try:
        import litellm

        cin, cout = litellm.cost_per_token(
            model=model, prompt_tokens=tokens_in, completion_tokens=tokens_out
        )
        return round(cin + cout, 6)
    except Exception:  # pylint: disable=broad-except
        return None


# #############################################################################
# DA-Agent
# #############################################################################


class DAAgent(TaskAgent):
    """
    DA-Agent, the agent shipped with DA-Code, run locally (`da_agent_port.py`).

    It keeps DA-Agent's prompt, actions and loop with the DA-Code `run.py`
    settings (20 steps, memory of 15 turns, temperature 0, 1500 output tokens).
    `top_p=0.9` is not sent, because recent Claude models do not accept both
    `temperature` and `top_p`.
    """

    name = "da_agent"
    needs_model = True

    def __init__(self, max_steps: int = 20, max_memory_length: int = 15) -> None:
        self.max_steps = max_steps
        self.max_memory_length = max_memory_length
        self.model_id = os.environ.get(MODEL_ENV)

    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        if not self.model_id:
            return TaskResult(error=f"Set {MODEL_ENV} to a LiteLLM model id")
        import litellm

        import research.agentic_data_science.bakeoff.da_agent_port as radsbdaap

        usage = {"in": 0, "out": 0, "cost": 0.0}
        # Free models have no LiteLLM price; skip its "Provider List" banner.
        litellm.suppress_debug_info = True

        def complete(messages: List[Dict[str, str]]) -> str:
            resp = litellm.completion(
                model=self.model_id, messages=messages, temperature=0.0,
                max_tokens=1500,
            )
            usage["in"] += resp.usage.prompt_tokens or 0
            usage["out"] += resp.usage.completion_tokens or 0
            try:
                usage["cost"] += litellm.completion_cost(completion_response=resp)
            except Exception:  # pylint: disable=broad-except
                pass
            return resp.choices[0].message.content or ""

        out = radsbdaap.run_da_agent(
            build_prompt(task, workdir, finish=FINISH_TERMINATE),
            workdir,
            complete,
            max_steps=self.max_steps,
            max_memory_length=self.max_memory_length,
        )
        return TaskResult(
            answer=str(out["answer"]).strip(),
            raw=out["trajectory"][-1][0] if out["trajectory"] else "",
            tokens_in=usage["in"],
            tokens_out=usage["out"],
            cost_usd=round(usage["cost"], 6) if usage["cost"] else None,
            model=self.model_id,
            extra={"steps": out["steps"], "terminated": out["done"]},
            trace=cap_trace(
                [trace_step("step", action=resp, output=obs) for resp, obs in out["trajectory"]]
            ),
        )


# #############################################################################
# OpenDsStar
# #############################################################################


def _workdir_path(workdir: str, filename: str) -> str:
    """
    Return the real path of `filename` inside `workdir`, refusing paths outside it.
    """
    root = os.path.realpath(workdir)
    path = os.path.realpath(os.path.join(root, filename))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"{filename} is outside the working directory")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{filename} not found; files: {sorted(os.listdir(root))}")
    return path


def _make_read_text_tool(workdir: str) -> Any:
    """
    Build the smolagents `read_text_file` tool.

    smolagents' code sandbox forbids `open()`, so text files such as a task's
    README can only be read through a tool.
    """
    from smolagents import tool

    @tool
    def read_text_file(filename: str) -> str:
        """
        Read a text file (e.g. README.md, a .txt or .sql file) from the working
        directory. Use pandas for tables.

        Args:
            filename: name of the file in the working directory
        """
        with open(_workdir_path(workdir, filename), encoding="utf-8", errors="replace") as f:
            return f.read()

    return read_text_file


def _make_load_file_tool(workdir: str) -> Any:
    """
    Build the `load_file` tool that OpenDsStar's generated code uses to read data.

    OpenDsStar tells the model its code has no filesystem access and must read
    files through tools, so without this tool the model has to ignore its own
    instructions. Tables come back as DataFrames, other files as text.
    """
    from langchain_core.tools import StructuredTool

    def load_file(filename: str) -> Any:
        """
        Load a data file from the working directory.

        CSV, TSV, Excel, JSON and Parquet files are returned as a pandas
        DataFrame; any other file is returned as text. Example:
        df = load_file(filename="data.csv")
        """
        path = _workdir_path(workdir, filename)
        import pandas as pd

        ext = os.path.splitext(path)[1].lower()
        if ext == ".csv":
            return pd.read_csv(path, low_memory=False)
        if ext == ".tsv":
            return pd.read_csv(path, sep="\t", low_memory=False)
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path)
        if ext == ".parquet":
            return pd.read_parquet(path)
        if ext == ".json":
            try:
                return pd.read_json(path)
            except ValueError:
                pass
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    return StructuredTool.from_function(func=load_file, name="load_file")


class OpenDsStarTaskAgent(TaskAgent):
    """
    OpenDsStar (`pip install OpenDsStar`), IBM's open implementation of DS-STAR.

    It plans, writes and runs code step by step, and a verifier decides when the
    answer is sufficient. Settings: 10 planning steps, 5 debug tries per step,
    60 seconds per code run, temperature 0.
    """

    # OpenDsStar's sandbox forbids imports and preloads only pandas, numpy and
    # scipy; telling it about statsmodels and sklearn made it write code that
    # cannot run (`NameError: name 'sm' is not defined`).
    # The sandbox deletes every import line before it runs the code, so a
    # name like `stats` from `from scipy import stats` is never defined.
    # A blocked call such as open() raises outside the retry loop and ends the
    # task at once (DABStep 1305 failed after 3 s), so name those too.
    LIBRARIES = (
        "pandas as pd, numpy as np, and scipy, already loaded; import lines are "
        "removed before your code runs, so always write full names such as "
        "scipy.stats.ttest_ind or scipy.stats.chi2_contingency, never stats.* "
        "or a bare function name; statsmodels and sklearn are not available; "
        "read every file, text files too, with load_file(filename=...), because "
        "open(), os, sys and pathlib are blocked and a blocked call ends the task"
    )

    name = "open_ds_star"
    needs_model = True

    def __init__(self, max_steps: int = 10, code_timeout: int = 60) -> None:
        self.max_steps = max_steps
        self.code_timeout = code_timeout
        self.model_id = os.environ.get(MODEL_ENV)

    def answer(self, task: radsbben.Task, workdir: str) -> TaskResult:
        if not self.model_id:
            return TaskResult(error=f"Set {MODEL_ENV} to a LiteLLM model id")
        from OpenDsStar.agents.ds_star.open_ds_star_agent import OpenDsStarAgent
        from OpenDsStar.agents.utils.model_builder import ModelBuilder

        model, _ = ModelBuilder.build(self.model_id, temperature=0.0, framework="langchain")
        agent = OpenDsStarAgent(
            model=model,
            tools=[_make_load_file_tool(workdir)],
            max_steps=self.max_steps,
            code_timeout=self.code_timeout,
        )
        # OpenDsStar logs every prompt at INFO; keep only its warnings.
        logging.getLogger("OpenDsStar").setLevel(logging.WARNING)
        prompt = build_prompt(
            task, workdir, finish=FINISH_PLAIN, libraries=self.LIBRARIES,
            ask_confidence=False,
        )
        # Generated code resolves relative paths against the process cwd.
        cwd = os.getcwd()
        os.chdir(workdir)
        try:
            with _confidence_in_finalizer():
                out = agent.invoke(prompt)
        except Exception as e:  # pylint: disable=broad-except
            # OpenDsStar raises when the code the model wrote breaks its own
            # sandbox rules (e.g. "Call to 'open' is not allowed"): the agent
            # failed the task. Model-API failures stay errors.
            if is_api_error(f"{type(e).__name__}: {e}"):
                raise
            out = {"answer": "", "fatal_error": f"{type(e).__name__}: {e}"}
        finally:
            os.chdir(cwd)
        raw = str(out.get("answer") or "")
        fatal = out.get("fatal_error") or None
        # Running out of steps or debug tries, or a sandbox violation, is the
        # agent failing the task, not a crash. Only model-API failures are
        # errors, so `--retry-errors` does not rerun tasks the agent could not
        # solve.
        gave_up = bool(fatal) and not is_api_error(fatal)
        tokens_in = int(out.get("input_tokens") or 0)
        tokens_out = int(out.get("output_tokens") or 0)
        return TaskResult(
            answer=extract_final_answer(raw) or raw.strip(),
            raw=raw,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=_litellm_cost(self.model_id, tokens_in, tokens_out),
            error=None if gave_up else fatal,
            model=self.model_id,
            extra={
                "steps": out.get("steps_used"),
                "verifier_sufficient": out.get("verifier_sufficient"),
                "gave_up": fatal if gave_up else None,
            },
            trace=cap_trace(_open_ds_star_steps(out)),
        )


@contextlib.contextmanager
def _confidence_in_finalizer() -> Iterator[None]:
    """
    Ask for the confidence only in OpenDsStar's last step.

    OpenDsStar gives the user's question to all its steps, but only the finalizer
    writes the answer. Asking there keeps the request out of the planning, coding
    and checking steps.
    """
    import OpenDsStar.agents.ds_star.nodes.finalizer as finalizer

    original = finalizer.build_finalizer_prompt

    def build(state: Any) -> Tuple[str, str]:
        system, user = original(state)
        return system, f"{user}\n{confidence_request(FINISH_PLAIN)}\n"

    finalizer.build_finalizer_prompt = build
    try:
        yield
    finally:
        finalizer.build_finalizer_prompt = original


def _open_ds_star_steps(out: Dict) -> List[Dict[str, str]]:
    """
    Turn OpenDsStar's trajectory events (one per graph node) into trace steps.
    """
    steps = []
    for event in out.get("trajectory") or []:
        last = event.get("last_step") or {}
        steps.append(trace_step(
            str(event.get("node", "event")),
            plan=last.get("plan"),
            code=last.get("code"),
            output=last.get("logs"),
            error=last.get("execution_error") or event.get("fatal_error"),
        ))
    if out.get("fatal_error"):
        steps.append(trace_step("fatal", error=out["fatal_error"]))
    return steps


# #############################################################################
# Registry
# #############################################################################


TASK_AGENTS: Dict[str, Type[TaskAgent]] = {
    "claude_code": ClaudeCodeAgent,
    "smolagents": SmolagentsAgent,
    "da_agent": DAAgent,
    "open_ds_star": OpenDsStarTaskAgent,
    "oracle": OracleAgent,
}


def get_task_agent(name: str) -> TaskAgent:
    if name not in TASK_AGENTS:
        raise KeyError(f"Unknown agent '{name}'. Known: {sorted(TASK_AGENTS)}")
    return TASK_AGENTS[name]()
