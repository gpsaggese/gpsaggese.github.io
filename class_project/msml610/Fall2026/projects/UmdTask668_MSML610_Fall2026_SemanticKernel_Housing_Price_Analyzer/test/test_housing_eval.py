"""
Offline evaluation of the agent on recorded live answers.

Each case replays an answer that Groq `openai/gpt-oss-120b` gave in a live
run on the UCI dataset. `ScriptedChatService` makes the same function calls
that Groq made and then returns the recorded answer. Everything else is the
real pipeline: `run_agent`, Semantic Kernel's automatic function invocation,
the execution trace, and the answer check.

This is a replay, not a live evaluation: no model is called, and the
answers do not change between runs. Live runs use `housing_agent.py` with a
configured model.

To keep the expected values fixed, the plugin returns the UCI results stored
in `test_housing_verify.py` instead of downloading the data and training the
models. The plugin's own computations are tested in `test_housing_agent.py`.
"""

import asyncio
import json

import pytest
from semantic_kernel.functions import kernel_function

import housing_agent
import housing_kernel
from test_housing_verify import EXPLANATION, REAL_GROQ_EXPLAIN, SCORES, SUMMARY
from UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils import (
    EXAMPLE_QUESTIONS,
    ScriptedChatService,
)

PLUGIN = housing_kernel.PLUGIN_NAME
X3 = "X3 distance to the nearest MRT station"
METRICS = [
    f"{model} {metric}"
    for model in SCORES
    for metric in ("MAE", "RMSE", "R²")
]


class RecordedHousingPlugin:
    """Plugin with the real function names that returns stored UCI results."""

    @kernel_function(name="dataset_summary", description="Dataset summary.")
    def dataset_summary(self) -> str:
        return json.dumps(SUMMARY)

    @kernel_function(name="compare_models", description="Model test scores.")
    def compare_models(self) -> str:
        return json.dumps(SCORES)

    @kernel_function(name="explain_models", description="Model explanations.")
    def explain_models(self) -> str:
        return json.dumps(EXPLANATION)


def _replay(question: str, calls: list, answer: str):
    """Run the agent with a scripted model that returns a recorded answer."""
    service = ScriptedChatService([*calls, lambda history: answer])
    kernel = housing_kernel.create_kernel(RecordedHousingPlugin())
    return asyncio.run(
        housing_agent.run_agent(question, service=service, kernel=kernel)
    )


def _case(key: str, answer: str | None = None) -> tuple:
    example = EXAMPLE_QUESTIONS[key]
    return example["question"], example["calls"], answer or example["answer"]


def _wrong(key: str, old: str, new: str) -> tuple:
    question, calls, answer = _case(key)
    assert old in answer
    return question, calls, answer.replace(old, new)


# Each case: (question, scripted calls, answer), the functions expected in
# the trace, the expected statuses of some checks, and the expected issues.
CASES = {
    "dataset": (
        _case("dataset"),
        ["dataset_summary"],
        {"rows": "verified", "features": "verified",
         "missing_values": "not_reported"},
        [],
    ),
    "dataset, wrong rows": (
        _wrong("dataset", "414 rows", "400 rows"),
        ["dataset_summary"],
        {"rows": "mismatch", "features": "verified"},
        [],
    ),
    "models": (
        _case("models"),
        ["compare_models"],
        dict.fromkeys(METRICS, "verified"),
        [],
    ),
    # The sentence names both models. In "RMSE (5.1705 vs 7.3148)" the first
    # value belongs to Random Forest, the subject of the sentence, and the
    # value after "vs" to Linear Regression, so the wrong RMSE is a mismatch.
    "models, wrong RMSE": (
        _wrong("models", "5.6705", "5.1705"),
        ["compare_models"],
        {"Random Forest RMSE": "mismatch",
         "Linear Regression RMSE": "verified"},
        [],
    ),
    "features": (
        _case("features"),
        ["compare_models", "explain_models"],
        {f"Random Forest importance: {X3}": "verified"},
        [],
    ),
    "features, wrong importance": (
        _wrong("features", "0.5663", "0.4663"),
        ["compare_models", "explain_models"],
        {f"Random Forest importance: {X3}": "mismatch"},
        [],
    ),
    # Groq truncated the X5 importance 0.12495 to 0.1249 in this answer.
    "explain": (
        (
            "Explain the models.",
            [["compare_models"], ["explain_models"]],
            REAL_GROQ_EXPLAIN,
        ),
        ["compare_models", "explain_models"],
        {
            "Random Forest importance: X5 latitude": "mismatch",
            f"Random Forest importance: {X3}": "verified",
            f"Linear Regression coefficient: {X3}": "verified",
        },
        [],
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_recorded_answer_evaluation(name):
    (question, calls, answer), functions, expected, issues = CASES[name]

    result = _replay(question, calls, answer)

    assert result.answer == answer
    assert result.trace.function_names == [f"{PLUGIN}.{f}" for f in functions]
    assert all(record.status == "ok" for record in result.trace.records)
    statuses = {c.metric: c.status for c in result.metric_check.checks}
    assert {metric: statuses.get(metric) for metric in expected} == expected
    assert result.metric_check.issues == issues
    # The check fails exactly for the cases with a wrong value.
    assert result.metric_check.ok is (name in ("dataset", "models", "features"))
