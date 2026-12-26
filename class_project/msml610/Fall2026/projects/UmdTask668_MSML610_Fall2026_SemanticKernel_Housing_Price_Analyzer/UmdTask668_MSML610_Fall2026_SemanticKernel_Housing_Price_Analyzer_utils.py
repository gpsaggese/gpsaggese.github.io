"""
Utilities for the Semantic Kernel housing notebooks.

- Synthetic data and an offline scripted chat model, so that the notebooks
  run without network access, a local model server, or an API key
- Helpers that turn plugin results, chat messages, and traces into tables

Import as:

import UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils as utils
"""

import asyncio
import json
import logging
import re
import threading
import urllib.request
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, TypeVar

import numpy as np
import pandas as pd
from pydantic import PrivateAttr
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.chat_completion_client_base import (
    ChatCompletionClientBase,
)
from semantic_kernel.contents import (
    AuthorRole,
    ChatHistory,
    ChatMessageContent,
    FunctionCallContent,
    FunctionResultContent,
)

import helpers.hnotebook as hnotebo
import housing_data
import housing_kernel
import housing_llm
import housing_trace

_LOG = logging.getLogger(__name__)
T = TypeVar("T")


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    # Hide per-call INFO logs, which include timings that change on each run.
    for name in ("semantic_kernel", "housing_trace"):
        logging.getLogger(name).setLevel(logging.WARNING)


# #############################################################################
# Offline scripted chat model
# #############################################################################

# A scripted model turn: a list of function calls, or a function that builds
# the final answer from the chat history. A function call is a function name
# (called with `{}`) or a `(function name, raw JSON arguments)` pair.
Turn = list[str | tuple[str, str]] | Callable[[ChatHistory], str]


class ScriptedChatService(ChatCompletionClientBase):
    """Chat service that replays scripted turns instead of calling a model."""

    SUPPORTS_FUNCTION_CALLING: ClassVar[bool] = True
    _turns: list[Turn] = PrivateAttr(default_factory=list)
    _requests: int = PrivateAttr(default=0)
    _offered_functions: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, turns: list[Turn]) -> None:
        super().__init__(ai_model_id="scripted-model")
        self._turns = list(turns)

    @property
    def requests(self) -> int:
        """Return the number of model requests received."""
        return self._requests

    @property
    def offered_functions(self) -> list[str]:
        """Return the functions advertised to the model as tools."""
        return self._offered_functions

    def _update_function_choice_settings_callback(self):
        def callback(configuration, settings, choice_type):
            self._offered_functions = sorted(
                function.fully_qualified_name
                for function in configuration.available_functions or []
            )

        return callback

    async def _inner_get_chat_message_contents(
        self, chat_history: ChatHistory, settings: Any
    ) -> list[ChatMessageContent]:
        turn = self._turns[self._requests]
        self._requests += 1
        if callable(turn):
            return [
                ChatMessageContent(
                    role=AuthorRole.ASSISTANT, content=turn(chat_history)
                )
            ]
        calls = []
        for index, call in enumerate(turn):
            name, arguments = call if isinstance(call, tuple) else (call, "{}")
            calls.append(
                FunctionCallContent(
                    id=f"call-{self._requests}-{index}",
                    plugin_name=housing_kernel.PLUGIN_NAME,
                    function_name=name,
                    arguments=arguments,
                )
            )
        return [ChatMessageContent(role=AuthorRole.ASSISTANT, items=calls)]


# #############################################################################
# Running Semantic Kernel coroutines from notebook cells
# #############################################################################

_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_LOOP_LOCK = threading.Lock()


def run_async(awaitable: Awaitable[T]) -> T:
    """
    Run a coroutine to completion and return its result.

    The notebooks call Semantic Kernel through this function instead of a
    top-level `await`, so that the paired `.py` files are valid Python that
    passes `check-ast`, Ruff, and `py_compile`, and also run as scripts.
    Jupyter already runs an event loop in the main thread, so every
    coroutine runs on one background loop. A single loop keeps the HTTP
    clients of the chat services usable across cells.

    :param awaitable: coroutine, e.g., `kernel.invoke(...)`
    :return: result of the coroutine
    """
    global _ASYNC_LOOP
    with _ASYNC_LOOP_LOCK:
        if _ASYNC_LOOP is None:
            _ASYNC_LOOP = asyncio.new_event_loop()
            threading.Thread(
                target=_ASYNC_LOOP.run_forever,
                name="notebook-event-loop",
                daemon=True,
            ).start()
    return asyncio.run_coroutine_threadsafe(awaitable, _ASYNC_LOOP).result()


async def thread_messages(thread: Any) -> list[ChatMessageContent]:
    """Return all messages of an agent thread."""
    return [message async for message in thread.get_messages()]


def tool_results(chat_history: ChatHistory) -> list[str]:
    """
    Return the function results that were sent back to the model.

    :param chat_history: conversation seen by the model
    :return: function results, oldest first
    """
    return [
        str(item.result)
        for message in chat_history.messages
        if message.role == AuthorRole.TOOL
        for item in message.items
    ]


# #############################################################################
# Cell 1.1: Synthetic housing data
# #############################################################################


def cell1_1_synthetic_housing_data(
    n_rows: int = 200, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Return reproducible synthetic data with the UCI column names.

    The price falls with the distance to the MRT station and the house age,
    and rises with the number of convenience stores; the other features do
    not affect it.

    :param n_rows: number of rows
    :param seed: random seed
    :return: features `X` and target `y`, validated like the UCI data
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "X1 transaction date": rng.uniform(2012.67, 2013.58, n_rows),
        "X2 house age": rng.uniform(0, 43, n_rows),
        "X3 distance to the nearest MRT station": rng.exponential(
            1000, n_rows
        ),
        "X4 number of convenience stores": rng.integers(0, 11, n_rows),
        "X5 latitude": rng.uniform(24.93, 25.01, n_rows),
        "X6 longitude": rng.uniform(121.47, 121.57, n_rows),
    })
    y = pd.Series(
        45
        - 0.006 * X["X3 distance to the nearest MRT station"]
        - 0.25 * X["X2 house age"]
        + 1.2 * X["X4 number of convenience stores"]
        + rng.normal(scale=3, size=n_rows),
        name="Y house price of unit area",
    )
    housing_data.validate_housing_data(X, y)
    return X, y


# #############################################################################
# Cell 1.3: Registered kernel functions
# #############################################################################


def cell1_3_functions_frame(kernel: Kernel, plugin_name: str) -> pd.DataFrame:
    """
    Describe the functions of a plugin as the model sees them.

    :param kernel: kernel with the plugin registered
    :param plugin_name: name of the plugin
    :return: one row per function with its name, parameters, and
        description
    """
    rows = [
        {
            "function": function.name,
            "parameters": [p.name for p in function.metadata.parameters],
            "description": function.description,
        }
        for function in kernel.plugins[plugin_name].functions.values()
    ]
    return pd.DataFrame(rows).sort_values("function", ignore_index=True)


# #############################################################################
# Part 2: Plugin results as tables
# #############################################################################


def cell2_2_comparison_frame(result: str) -> pd.DataFrame:
    """
    Convert the `compare_models` JSON result into a table.

    :param result: JSON returned by `compare_models`
    :return: one row per model with its test MAE, RMSE, and R2
    """
    frame = pd.DataFrame(json.loads(result)).T
    frame.index.name = "model"
    return frame


def cell2_3_coefficients_frame(result: str) -> pd.DataFrame:
    """
    Return the Linear Regression coefficients from `explain_models`.

    :param result: JSON returned by `explain_models`
    :return: one row per feature with its coefficient and units
    """
    explanation = json.loads(result)
    return pd.DataFrame(explanation["linear_regression"]["coefficients"])


def cell2_3_importances_frame(result: str) -> pd.DataFrame:
    """
    Return the ranked Random Forest importances from `explain_models`.

    :param result: JSON returned by `explain_models`
    :return: one row per feature, highest importance first
    """
    explanation = json.loads(result)
    frame = pd.DataFrame(explanation["random_forest"]["feature_importances"])
    return frame.set_index("rank")


class CountingLoader:
    """Data loader that counts how often the plugin loads data."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> tuple[pd.DataFrame, pd.Series]:
        self.calls += 1
        return cell1_1_synthetic_housing_data()


# #############################################################################
# Part 3: Automatic function calling
# #############################################################################


def cell3_1_answer_best_model(chat_history: ChatHistory) -> str:
    """
    Build the scripted final answer from the `compare_models` result.

    :param chat_history: conversation seen by the model
    :return: answer naming the model with the lower test RMSE
    """
    scores = json.loads(tool_results(chat_history)[-1])
    best = min(scores, key=lambda model: scores[model]["RMSE"])
    return (
        f"{best} performs better, with test RMSE "
        f"{scores[best]['RMSE']:.4f} and R2 {scores[best]['R2']:.4f}."
    )


def cell3_3_messages_frame(
    messages: list[ChatMessageContent],
) -> pd.DataFrame:
    """
    Describe each message of a conversation in one row.

    :param messages: messages of an agent thread
    :return: role, content type, and a short summary of each message
    """
    rows = []
    for message in messages:
        for item in message.items:
            if isinstance(item, FunctionCallContent):
                kind = "function call"
                text = f"{item.name}({item.arguments})"
            elif isinstance(item, FunctionResultContent):
                kind = "function result"
                text = str(item.result)
            else:
                kind = "text"
                text = str(message.content)
            rows.append({
                "role": message.role.value,
                "type": kind,
                "content": text[:80],
            })
    return pd.DataFrame(rows)


# #############################################################################
# Part 4: Execution traces
# #############################################################################


def cell4_2_trace_frame(trace: housing_trace.ExecutionTrace) -> pd.DataFrame:
    """
    Return the executed calls of a trace, without timings.

    :param trace: execution trace of an agent run
    :return: one row per executed call
    """
    columns = ["step", "request_index", "function", "arguments", "status"]
    return pd.DataFrame(trace.to_dicts(), columns=columns)


def cell4_3_attempts_frame(
    trace: housing_trace.ExecutionTrace,
) -> pd.DataFrame:
    """
    Return every call the model requested, including rejected ones.

    :param trace: execution trace of an agent run
    :return: one row per requested call
    """
    columns = ["request_index", "name", "arguments", "outcome", "reason"]
    frame = pd.DataFrame(trace.attempts_to_dicts(), columns=columns)
    return frame.fillna("")


# #############################################################################
# Part 5: Chat model configuration
# #############################################################################


def cell5_4_is_llm_available(config: housing_llm.LLMConfig) -> bool:
    """
    Return whether the configured chat model can be reached.

    Hosted providers are assumed reachable once their API key is set;
    a local Ollama server is probed with a short request.

    :param config: chat model configuration
    :return: True if a live request can be attempted
    """
    if config.provider != "ollama":
        return True
    try:
        with urllib.request.urlopen(f"{config.base_url}/models", timeout=2):
            return True
    except OSError:
        return False


# #############################################################################
# Example notebook: recorded answers
# #############################################################################

# Answers produced by Groq `openai/gpt-oss-120b` in live runs on the UCI
# dataset. The offline replay returns them after the same function calls.
REAL_GROQ_ROWS = "The dataset contains **414 rows** and **6 features**."
REAL_GROQ_COMPARE = (
    "The Random Forest model has lower MAE (3.9652 vs 5.3054) and RMSE "
    "(5.6705 vs 7.3148) and a higher R² (0.8083 vs 0.6811) on the test set, "
    "so it performs better than Linear Regression."
)
REAL_GROQ_FEATURES = (
    "According to the Random Forest model, the feature with the greatest "
    "effect on the predicted price is **X3 (distance to the nearest MRT "
    "station)** (importance ≈ 0.5663). Random‑Forest importance reflects how "
    "much the model relies on a feature, not a causal effect, and the "
    "linear‑regression coefficients are not directly comparable because "
    "they have different units."
)
EXAMPLE_QUESTIONS = {
    "dataset": {
        "question": "How many rows and features does the housing dataset have?",
        "calls": [["dataset_summary"]],
        "answer": REAL_GROQ_ROWS,
    },
    "models": {
        "question": (
            "Which model performs better on the test set, Linear Regression "
            "or Random Forest?"
        ),
        "calls": [["compare_models"]],
        "answer": REAL_GROQ_COMPARE,
    },
    "features": {
        "question": "Which feature has the biggest effect on price?",
        "calls": [["compare_models"], ["explain_models"]],
        "answer": REAL_GROQ_FEATURES,
    },
}


# #############################################################################
# Example notebook: Cell 1.2
# #############################################################################


def example_cell1_2_validation_frame(report: dict) -> pd.DataFrame:
    """
    Flatten the report of `housing_data.validate_housing_data()`.

    :param report: validation report, with nested dictionaries
    :return: one row per entry, e.g., `duplicates: duplicate_records`
    """
    frame = pd.json_normalize(report, sep=": ").T.rename(columns={0: "value"})
    # Shorten the per-feature labels so that pandas does not truncate them.
    frame.index = frame.index.str.replace(
        "missing_values: feature_missing: ", "missing: "
    )
    return frame


# #############################################################################
# Example notebook: Cell 7.1
# #############################################################################


def example_cell7_1_create_service(
    key: str, run_live: bool
) -> tuple[ChatCompletionClientBase, str]:
    """
    Return the chat service that answers one example question.

    :param key: key of the question in `EXAMPLE_QUESTIONS`
    :param run_live: use the model configured in `.env` instead of the
        offline replay
    :return: chat service and a label of where the answer comes from
    :raises RuntimeError: if the live model cannot be reached
    """
    if run_live:
        config = housing_llm.load_llm_config()
        if not cell5_4_is_llm_available(config):
            raise RuntimeError(f"No chat model is reachable: {config.provider}")
        service = housing_llm.create_chat_service(config)
        return service, f"live answer from {config.provider} {config.model}"
    example = EXAMPLE_QUESTIONS[key]
    answer = example["answer"]
    if callable(answer):
        # The answer is written by code from the function results.
        turns = [*example["calls"], answer]
        source = (
            "scripted summary written by code from the function results "
            "(no language model)"
        )
    else:
        turns = [*example["calls"], lambda chat_history: answer]
        source = "recorded answer from a live Groq run (openai/gpt-oss-120b)"
    return ScriptedChatService(turns), source


# #############################################################################
# Example notebook: Cell 7.4
# #############################################################################


def example_cell7_4_summarize_results(chat_history: ChatHistory) -> str:
    """
    Write a complete-analysis answer from the function results.

    The offline replay of the complete analysis uses this function instead
    of a language model, so every number comes from a function result.

    :param chat_history: conversation with the results of the six functions
        in `COMPLETE_ANALYSIS_CALLS` order
    :return: answer text
    """
    results = [json.loads(result) for result in tool_results(chat_history)]
    summary, exploration, correlations, scores, evaluation, explanation = (
        results
    )
    negative = correlations["strongest_negative"]
    positive = correlations["strongest_positive"]
    forest, linear = scores["Random Forest"], scores["Linear Regression"]
    cv = evaluation["cross_validation"]["scores"]
    stability = evaluation["split_stability"]
    top = explanation["random_forest"]["feature_importances"][0]
    permutation = explanation["random_forest"]["permutation_importances"][0]
    price = exploration["overview"]["target_summary"]
    return "\n".join([
        f"- Data: {summary['rows']} rows, {len(summary['features'])}"
        f" features, {summary['missing_values']} missing values. The median"
        f" price is {price['median']:.4f}.",
        f"- Correlations (Pearson): strongest negative {negative['feature']}"
        f" ({negative['pearson']:.4f}), strongest positive"
        f" {positive['feature']} ({positive['pearson']:.4f}). Correlation is"
        " not causation.",
        f"- Test set: Random Forest has an RMSE of {forest['RMSE']:.4f} and"
        f" R² of {forest['R2']:.4f}; Linear Regression has an RMSE of"
        f" {linear['RMSE']:.4f} and R² of {linear['R2']:.4f}.",
        "- Reliability: 5-fold cross-validation R² is"
        f" {cv['Random Forest']['R2_mean']:.4f} for Random Forest and"
        f" {cv['Linear Regression']['R2_mean']:.4f} for Linear Regression."
        " Random Forest has the lower test RMSE in"
        f" {stability['random_forest_lower_RMSE_splits']} of"
        f" {stability['splits']} train/test splits.",
        f"- Features: {top['feature']} has the highest importance,"
        f" {top['importance']:.4f}. {permutation['feature']} has the highest"
        f" permutation importance, {permutation['mean_r2_decrease']:.4f}."
        " Importance shows what the model relies on, not causation.",
    ])


COMPLETE_ANALYSIS_CALLS = [
    ["dataset_summary"],
    ["explore_data"],
    ["analyze_correlations"],
    ["compare_models"],
    ["evaluate_models"],
    ["explain_models"],
]
EXAMPLE_QUESTIONS["complete"] = {
    "question": "Give me a complete housing analysis.",
    "calls": COMPLETE_ANALYSIS_CALLS,
    "answer": example_cell7_4_summarize_results,
}


def example_cell7_4_trace_order(trace: housing_trace.ExecutionTrace) -> str:
    """Return the invoked functions as `a -> b -> c`."""
    return " -> ".join(record.function for record in trace.records)


# #############################################################################
# Example notebook: Cell 8.2
# #############################################################################


def example_cell8_2_plot_importances(explanation: str) -> None:
    """
    Plot the Random Forest importances as horizontal bars.

    :param explanation: JSON returned by `explain_models`
    """
    import matplotlib.pyplot as plt

    frame = cell2_3_importances_frame(explanation).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.barh(frame["feature"], frame["importance"], height=0.6, color="#2a78d6")
    ax.set_title(
        "Random Forest feature importance (mean decrease in impurity)",
        loc="left",
        color="#0b0b0b",
    )
    ax.set_xlabel("Importance (sums to 1)", color="#52514e")
    ax.tick_params(colors="#52514e")
    ax.grid(axis="x", color="#e6e5e0")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    plt.show()


# #############################################################################
# Example notebook: Part 9
# #############################################################################


def example_cell9_1_metric_check_frame(report: Any) -> pd.DataFrame:
    """
    Convert a `housing_verify.MetricCheckReport` into a table.

    :param report: result of `housing_verify.check_reported_metrics()`
    :return: one row per expected value, plus one row per issue
    """
    rows = [
        {
            "metric": check.metric,
            "expected": round(check.expected, 4),
            "reported": ", ".join(check.reported),
            "status": check.status,
        }
        for check in report.checks
    ]
    rows += [
        {"metric": issue, "expected": "", "reported": "", "status": "issue"}
        for issue in report.issues
    ]
    return pd.DataFrame(rows)


def example_cell9_5_check_importance_claims(
    answer: str, forest: Any
) -> pd.DataFrame:
    """
    Check the importance values quoted in an answer against a forest.

    A quoted value matches a feature when the feature's importance, rounded
    to the decimals of the quote, equals the quote.

    :param answer: agent answer
    :param forest: fitted `RandomForestRegressor`
    :return: one row per quoted importance with the matching features and
        whether the top-ranked feature is named in the answer
    """
    importances = dict(
        zip(forest.feature_names_in_, forest.feature_importances_)
    )
    top_feature = max(importances, key=importances.get)
    top_code = top_feature.split()[0]
    rows = []
    for quote in re.findall(r"importance[^0-9]{0,15}(\d+\.\d+)", answer):
        decimals = len(quote.split(".")[1])
        matches = [
            feature
            for feature, value in importances.items()
            if round(value, decimals) == float(quote)
        ]
        rows.append({
            "reported": quote,
            "matching features": ", ".join(matches) or "none",
            "status": "verified" if matches else "mismatch",
        })
    rows.append({
        "reported": f"top feature named ({top_code})",
        "matching features": top_feature,
        "status": "verified" if top_code in answer else "not_reported",
    })
    return pd.DataFrame(rows)
