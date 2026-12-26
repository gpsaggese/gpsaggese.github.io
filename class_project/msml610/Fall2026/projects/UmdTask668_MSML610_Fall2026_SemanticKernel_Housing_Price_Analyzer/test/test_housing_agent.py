"""
Deterministic tests for the housing analysis agent.

The language model is replaced by `ScriptedChatService` from the project
utils, which returns a fixed sequence of function calls and a final answer.
Everything else is real:
the `ChatCompletionAgent`, Semantic Kernel's automatic function invocation
loop, the housing plugin, the models, and the execution trace. The plugin
uses synthetic data, so no network access, Ollama server, or API key is
needed.
"""

import asyncio
import json
import re

import numpy as np
import pandas as pd
import httpx
import pytest
from openai import AsyncOpenAI
from semantic_kernel.contents import AuthorRole, ChatHistory
from semantic_kernel.exceptions import ServiceResponseException

import housing_agent
import housing_kernel
import housing_llm
import housing_models
from housing_plugins import housing_plugin
from housing_plugins.housing_plugin import HousingAnalysisPlugin
from UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils import (
    ScriptedChatService,
    Turn,
    cell1_1_synthetic_housing_data,
    tool_results,
)

PLUGIN = housing_kernel.PLUGIN_NAME
N_ROWS = 60


def _synthetic_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        rng.normal(size=(N_ROWS, 6)),
        columns=[f"X{i}" for i in range(1, 7)],
    )
    y = pd.Series(
        3 * X["X1"] - 2 * X["X3"] + rng.normal(scale=0.1, size=N_ROWS),
        name="price",
    )
    return X, y


class CountingLoader:
    """Data loader that counts how often the plugin loads data."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> tuple[pd.DataFrame, pd.Series]:
        self.calls += 1
        return _synthetic_data()


def _failing_loader() -> tuple[pd.DataFrame, pd.Series]:
    raise ConnectionError("dataset download failed")


def _run(prompt: str, turns: list[Turn], loader=None, **kwargs):
    service = ScriptedChatService(turns)
    plugin = HousingAnalysisPlugin(data_loader=loader or _synthetic_data)
    kernel = housing_kernel.create_kernel(plugin)
    result = asyncio.run(
        housing_agent.run_agent(
            prompt, service=service, kernel=kernel, **kwargs
        )
    )
    return result, service


def test_agent_offers_only_existing_housing_functions():
    """The model sees exactly the six plugin functions as tools."""
    _, service = _run("Hello", [lambda history: "Hi."])

    assert service.offered_functions == [
        f"{PLUGIN}-analyze_correlations",
        f"{PLUGIN}-compare_models",
        f"{PLUGIN}-dataset_summary",
        f"{PLUGIN}-evaluate_models",
        f"{PLUGIN}-explain_models",
        f"{PLUGIN}-explore_data",
    ]


def test_agent_invokes_the_function_chosen_by_the_model():
    """A requested dataset_summary call runs and its result reaches the model."""
    loader = CountingLoader()

    def answer(history: ChatHistory) -> str:
        summary = json.loads(tool_results(history)[-1])
        return f"The dataset has {summary['rows']} rows."

    result, service = _run(
        "How many rows does the dataset have?",
        [["dataset_summary"], answer],
        loader,
    )

    assert result.trace.function_names == [f"{PLUGIN}.dataset_summary"]
    assert result.trace.records[0].status == "ok"
    assert result.answer == f"The dataset has {N_ROWS} rows."
    # Only the selected function ran: compare_models was not invoked.
    assert loader.calls == 1
    assert service.requests == 2


def test_compare_models_result_is_returned_to_the_model():
    def answer(history: ChatHistory) -> str:
        scores = json.loads(tool_results(history)[-1])
        return ", ".join(sorted(scores))

    result, _ = _run("Which model is better?", [["compare_models"], answer])

    assert result.trace.function_names == [f"{PLUGIN}.compare_models"]
    assert result.answer == "Linear Regression, Random Forest"
    assert "Random Forest" in result.trace.records[0].result_preview


def test_trace_records_multi_step_order():
    """Calls in consecutive model requests are recorded in order."""
    result, _ = _run(
        "Describe the data, then compare the models.",
        [["dataset_summary"], ["compare_models"], lambda history: "Done."],
    )

    assert result.trace.function_names == [
        f"{PLUGIN}.dataset_summary",
        f"{PLUGIN}.compare_models",
    ]
    assert [r.step for r in result.trace.records] == [1, 2]
    assert [r.request_index for r in result.trace.records] == [0, 1]
    assert all(r.status == "ok" for r in result.trace.records)


def test_trace_records_function_errors():
    """A failing function is traced as an error and reported to the model."""

    def answer(history: ChatHistory) -> str:
        return tool_results(history)[-1]

    result, _ = _run(
        "Summarize the dataset.", [["dataset_summary"], answer], _failing_loader
    )

    record = result.trace.records[0]
    assert record.status == "error"
    assert record.error == "ConnectionError: dataset download failed"
    assert "dataset download failed" in result.answer


def test_answer_without_function_calls_has_empty_trace():
    result, _ = _run("What is your name?", [lambda history: "HousingAnalyst."])

    assert result.trace.records == []
    assert result.trace.format() == "No functions were invoked."
    assert result.answer == "HousingAnalyst."


def test_trace_format_lists_calls():
    result, _ = _run(
        "How many rows?", [["dataset_summary"], lambda history: "60."]
    )

    text = result.trace.format()

    assert text.startswith(f"1. {PLUGIN}.dataset_summary({{}}) [request 0]")
    assert '"rows": 60' in text


def test_trace_to_json_keeps_full_results():
    result, _ = _run(
        "Compare the models.", [["compare_models"], lambda history: "Done."]
    )

    records = json.loads(result.trace.to_json())

    assert records[0]["function"] == "compare_models"
    assert records[0]["status"] == "ok"
    # The full result is kept, not only the preview.
    assert json.loads(records[0]["result"]).keys() == {
        "Linear Regression",
        "Random Forest",
    }


def test_agent_uses_explicit_auto_invoke_limit():
    agent = housing_agent.create_agent(
        ScriptedChatService([]), housing_kernel.create_kernel()
    )

    behavior = agent.function_choice_behavior
    assert behavior.maximum_auto_invoke_attempts == 8
    assert behavior.auto_invoke_kernel_functions


def test_auto_invoke_limit_stops_repeated_calls():
    """A model that keeps requesting tools is stopped after the limit."""
    turns = [["dataset_summary"]] * 2 + [lambda history: "Stopped."]

    result, service = _run(
        "Loop.", turns, max_auto_invoke_attempts=2
    )

    # Two function-calling requests, then one final request without tools.
    assert len(result.trace.records) == 2
    assert service.requests == 3
    assert result.answer == "Stopped."


def test_plugin_caches_dataset_and_model_results(monkeypatch):
    """Repeated calls load the data and train the models only once."""
    loader = CountingLoader()
    trainings = []
    original_train_models = housing_plugin.train_models

    def counting_train_models(X, y):
        trainings.append(1)
        return original_train_models(X, y)

    monkeypatch.setattr(housing_plugin, "train_models", counting_train_models)
    plugin = HousingAnalysisPlugin(data_loader=loader)

    summaries = [plugin.dataset_summary() for _ in range(2)]
    comparisons = [plugin.compare_models() for _ in range(2)]

    assert loader.calls == 1
    assert len(trainings) == 1
    assert summaries[0] == summaries[1]
    assert comparisons[0] == comparisons[1]


def test_plugin_does_not_cache_failed_loads():
    attempts = []

    def flaky_loader():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("temporary failure")
        return _synthetic_data()

    plugin = HousingAnalysisPlugin(data_loader=flaky_loader)

    with pytest.raises(ConnectionError):
        plugin.dataset_summary()
    summary = json.loads(plugin.dataset_summary())

    assert summary["rows"] == N_ROWS
    assert len(attempts) == 2


def test_multi_step_run_loads_data_once():
    loader = CountingLoader()

    result, _ = _run(
        "Describe the data, then compare the models.",
        [["dataset_summary"], ["compare_models"], lambda history: "Done."],
        loader,
    )

    assert len(result.trace.records) == 2
    assert loader.calls == 1


def test_rejected_arguments_are_recorded_as_attempts():
    """
    Reproduce the Groq case: `{"": {}}` arguments for a function without
    parameters are rejected by Semantic Kernel before any filter runs; the
    model then retries with `{}`.
    """
    result, service = _run(
        "How many rows?",
        [
            [("dataset_summary", '{"": {}}')],
            [("dataset_summary", "{}")],
            lambda history: "60 rows.",
        ],
    )

    # Only the second request executed the function.
    assert result.trace.function_names == [f"{PLUGIN}.dataset_summary"]
    assert result.trace.records[0].request_index == 1
    assert service.requests == 3
    attempts = result.trace.attempts
    assert [(a.request_index, a.outcome) for a in attempts] == [
        (0, "rejected"),
        (1, "executed"),
    ]
    rejected = attempts[0]
    assert rejected.name == f"{PLUGIN}-dataset_summary"
    assert rejected.arguments == '{"": {}}'
    assert rejected.status is None
    assert "unexpected argument" in rejected.reason
    assert attempts[1].status == "ok"
    assert "Rejected function calls (not executed):" in result.trace.format()


def test_unknown_function_is_recorded_as_rejected():
    result, _ = _run(
        "Do something.",
        [[("not_a_function", "{}")], lambda history: "Cannot do that."],
    )

    assert result.trace.records == []
    assert len(result.trace.rejected_attempts) == 1
    attempt = result.trace.rejected_attempts[0]
    assert attempt.name == f"{PLUGIN}-not_a_function"
    assert "not part of the provided tools" in attempt.reason
    assert result.trace.format().startswith("No functions were invoked.")


def test_failed_execution_is_not_a_rejected_attempt():
    """A function that ran and raised is `executed` with status `error`."""
    result, _ = _run(
        "Summarize.",
        [["dataset_summary"], lambda history: "Failed."],
        _failing_loader,
    )

    assert [(a.outcome, a.status) for a in result.trace.attempts] == [
        ("executed", "error")
    ]
    assert result.trace.rejected_attempts == []


def test_normal_run_has_no_rejected_section():
    result, _ = _run(
        "How many rows?", [["dataset_summary"], lambda history: "60 rows."]
    )

    assert [a.outcome for a in result.trace.attempts] == ["executed"]
    assert "Rejected" not in result.trace.format()
    records = result.trace.attempts_to_dicts()
    assert records[0]["call_id"] == result.trace.records[0].call_id


def test_run_result_includes_metric_check():
    def answer(history: ChatHistory) -> str:
        summary = json.loads(tool_results(history)[-1])
        return f"The dataset has {summary['rows']} rows and 7 features."

    result, _ = _run(
        "How many rows and features?", [["dataset_summary"], answer]
    )

    checks = {c.metric: c.status for c in result.metric_check.checks}
    assert checks["rows"] == "verified"
    assert checks["features"] == "mismatch"
    assert not result.metric_check.ok


@pytest.mark.parametrize("prompt", ["", "   "])
def test_run_agent_rejects_empty_prompt(prompt):
    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(
            housing_agent.run_agent(prompt, service=ScriptedChatService([]))
        )


def test_explain_models_matches_fitted_models():
    """Coefficients and importances come from the models of train_models."""
    X, y = _synthetic_data()
    models, _ = housing_models.train_models(X, y)
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    result = json.loads(plugin.explain_models())

    linear = result["linear_regression"]
    assert [c["feature"] for c in linear["coefficients"]] == list(X.columns)
    assert [c["coefficient"] for c in linear["coefficients"]] == [
        float(value) for value in models["Linear Regression"].coef_
    ]
    assert linear["intercept"] == float(
        models["Linear Regression"].intercept_
    )
    forest = models["Random Forest"]
    expected = dict(zip(forest.feature_names_in_, forest.feature_importances_))
    importances = result["random_forest"]["feature_importances"]
    assert {i["feature"]: i["importance"] for i in importances} == {
        feature: float(value) for feature, value in expected.items()
    }


def test_explain_models_ranks_importances_from_highest():
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    importances = json.loads(plugin.explain_models())["random_forest"][
        "feature_importances"
    ]

    values = [i["importance"] for i in importances]
    assert values == sorted(values, reverse=True)
    assert [i["rank"] for i in importances] == list(range(1, 7))
    # The synthetic price depends only on X1 and X3.
    assert {i["feature"] for i in importances[:2]} == {"X1", "X3"}


def test_explain_models_reports_uci_units():
    """UCI features get units; the coefficient unit is target per feature."""

    def uci_loader():
        X, y = _synthetic_data()
        X.columns = list(housing_plugin.UNITS)[:6]
        return X, y.rename("Y house price of unit area")

    plugin = HousingAnalysisPlugin(data_loader=uci_loader)

    result = json.loads(plugin.explain_models())

    assert result["target"]["unit"] == "10,000 New Taiwan Dollar per ping"
    distance = result["linear_regression"]["coefficients"][2]
    assert distance["feature"] == "X3 distance to the nearest MRT station"
    assert distance["feature_unit"] == "meter"
    assert distance["coefficient_unit"] == (
        "10,000 New Taiwan Dollar per ping per meter"
    )


def test_explain_models_unknown_units_are_null():
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    result = json.loads(plugin.explain_models())

    assert result["target"] == {"name": "price", "unit": None}
    coefficient = result["linear_regression"]["coefficients"][0]
    assert coefficient["feature_unit"] is None
    assert coefficient["coefficient_unit"] is None


def test_explain_models_includes_interpretation_notes():
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    notes = " ".join(json.loads(plugin.explain_models())["notes"])

    assert "not directly comparable" in notes
    assert "not that a feature causes price changes" in notes


def test_explain_and_compare_share_one_training(monkeypatch):
    """explain_models reuses the models trained for compare_models."""
    trainings = []
    original_train_models = housing_plugin.train_models

    def counting_train_models(X, y):
        trainings.append(1)
        return original_train_models(X, y)

    monkeypatch.setattr(housing_plugin, "train_models", counting_train_models)
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)
    fresh = HousingAnalysisPlugin(data_loader=_synthetic_data)

    plugin.explain_models()
    comparison = plugin.compare_models()
    plugin.explain_models()

    assert len(trainings) == 1
    # Training first through explain_models does not change compare_models.
    # The parallel Random Forest can differ in the last bit between runs.
    expected = json.loads(fresh.compare_models())
    actual = json.loads(comparison)
    assert actual.keys() == expected.keys()
    for model, scores in expected.items():
        assert actual[model] == pytest.approx(scores, rel=1e-12)


def test_agent_invokes_explain_models():
    def answer(history: ChatHistory) -> str:
        result = json.loads(tool_results(history)[-1])
        top = result["random_forest"]["feature_importances"][0]
        return f"The most important feature is {top['feature']}."

    result, _ = _run(
        "Which feature matters most?", [["explain_models"], answer]
    )

    assert result.trace.function_names == [f"{PLUGIN}.explain_models"]
    assert result.trace.records[0].status == "ok"
    assert result.answer in {
        "The most important feature is X1.",
        "The most important feature is X3.",
    }


# #############################################################################
# Agent evaluation scenarios
# #############################################################################


def _statuses(result) -> dict[str, str]:
    return {check.metric: check.status for check in result.metric_check.checks}


def test_metrics_without_function_calls_are_issues():
    """A metric that the model states without calling a function is flagged."""
    result, service = _run(
        "How good is the Random Forest?",
        [lambda history: "Random Forest has a test RMSE of 4.10."],
    )

    assert result.trace.records == []
    assert service.requests == 1
    assert not result.metric_check.ok
    assert result.metric_check.issues == [
        "RMSE 4.10 is reported, but no compare_models result supports it"
    ]


def test_parallel_calls_in_one_request():
    """Two calls in one model request both run and share its request index."""

    def answer(history: ChatHistory) -> str:
        results = [json.loads(r) for r in tool_results(history)]
        summary = next(r for r in results if "rows" in r)
        scores = next(r for r in results if "Random Forest" in r)
        rmse = scores["Random Forest"]["RMSE"]
        return (
            f"The dataset has {summary['rows']} rows. Random Forest has a"
            f" test RMSE of {rmse:.4f}."
        )

    result, service = _run(
        "Describe the data and the best model.",
        [["dataset_summary", "compare_models"], answer],
    )

    records = result.trace.records
    assert sorted(r.function for r in records) == [
        "compare_models",
        "dataset_summary",
    ]
    assert [r.request_index for r in records] == [0, 0]
    assert all(r.status == "ok" for r in records)
    assert service.requests == 2
    statuses = _statuses(result)
    assert statuses["rows"] == "verified"
    assert statuses["Random Forest RMSE"] == "verified"
    assert result.metric_check.ok


def test_retry_after_function_error_uses_successful_result():
    """A failed call is traced, and only the successful retry is checked."""
    attempts = []

    def flaky_loader():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("temporary failure")
        return _synthetic_data()

    def answer(history: ChatHistory) -> str:
        scores = json.loads(tool_results(history)[-1])
        return (
            "Random Forest has a test RMSE of"
            f" {scores['Random Forest']['RMSE']:.4f}."
        )

    result, _ = _run(
        "Compare the models.",
        [["compare_models"], ["compare_models"], answer],
        flaky_loader,
    )

    records = result.trace.records
    assert [(r.request_index, r.status) for r in records] == [
        (0, "error"),
        (1, "ok"),
    ]
    assert records[0].error == "ConnectionError: temporary failure"
    assert len(attempts) == 2
    statuses = _statuses(result)
    assert statuses["Random Forest RMSE"] == "verified"
    assert result.metric_check.issues == []


def test_explanation_answer_is_checked_end_to_end():
    """`run_agent` checks the coefficient and importance in the answer."""

    def answer(history: ChatHistory) -> str:
        explanation = json.loads(tool_results(history)[-1])
        coefficient = next(
            c for c in explanation["linear_regression"]["coefficients"]
            if c["feature"] == "X3"
        )
        top = explanation["random_forest"]["feature_importances"][0]
        return (
            f"X3 has a coefficient of {coefficient['coefficient']:+.4f}."
            f" {top['feature']} has the highest importance,"
            f" {top['importance']:.4f}."
        )

    result, _ = _run(
        "Explain the models.", [["explain_models"], answer]
    )

    explanation_statuses = {
        metric: status for metric, status in _statuses(result).items()
        if " coefficient: " in metric or " importance: " in metric
    }
    assert result.trace.function_names == [f"{PLUGIN}.explain_models"]
    assert len(explanation_statuses) == 2
    assert set(explanation_statuses.values()) == {"verified"}
    assert result.metric_check.ok


def test_repeated_runs_share_one_plugin(monkeypatch):
    """Runs that share a plugin reuse its data and models but not traces."""
    loader = CountingLoader()
    trainings = []
    original_train_models = housing_plugin.train_models

    def counting_train_models(X, y):
        trainings.append(1)
        return original_train_models(X, y)

    def answer(history: ChatHistory) -> str:
        scores = json.loads(tool_results(history)[-1])
        return (
            "Random Forest has a test RMSE of"
            f" {scores['Random Forest']['RMSE']:.4f}."
        )

    monkeypatch.setattr(housing_plugin, "train_models", counting_train_models)
    plugin = HousingAnalysisPlugin(data_loader=loader)
    results = [
        asyncio.run(
            housing_agent.run_agent(
                "Compare the models.",
                service=ScriptedChatService([["compare_models"], answer]),
                kernel=housing_kernel.create_kernel(plugin),
            )
        )
        for _ in range(2)
    ]

    assert loader.calls == 1
    assert len(trainings) == 1
    for result in results:
        assert [(r.step, r.function) for r in result.trace.records] == [
            (1, "compare_models")
        ]
    assert results[0].answer == results[1].answer
    assert _statuses(results[0]) == _statuses(results[1])


# #############################################################################
# Grounding of dataset claims
# #############################################################################

# These tests show the intended workflow with a scripted model. They do not
# prove that a live model always follows the instructions.

NYC_QUESTION = (
    "Can you predict the exact selling price of my apartment in New York"
    " City? If not, explain why."
)


def test_grounding_rule_is_sent_to_the_model():
    """The system message sent to the model contains the grounding rules."""
    system_messages = []

    def capture(history: ChatHistory) -> str:
        system_messages.extend(
            str(message.content) for message in history.messages
            if message.role in (AuthorRole.SYSTEM, AuthorRole.DEVELOPER)
        )
        return "Done."

    _run(NYC_QUESTION, [["dataset_summary"], capture])

    assert system_messages == [housing_agent.AGENT_INSTRUCTIONS]
    instructions = system_messages[0]
    assert (
        f"only using results from {PLUGIN}-dataset_summary" in instructions
    )
    assert (
        f"Call {PLUGIN}-dataset_summary before making such claims"
        in instructions
    )
    assert "Sindian District, New Taipei City, Taiwan" in instructions
    assert "Call only the functions that the question needs" in instructions


def test_out_of_scope_prediction_is_grounded_in_dataset_summary():
    """A refusal describes the dataset with facts from `dataset_summary`."""

    def answer(history: ChatHistory) -> str:
        summary = json.loads(tool_results(history)[-1])
        return (
            "I cannot predict the exact selling price of an apartment in New"
            " York City. The models were trained on"
            f" {summary['rows']} rows of property transactions from Sindian"
            " District, New Taipei City, Taiwan, with"
            f" {len(summary['features'])} features:"
            f" {', '.join(summary['features'])}. The target is"
            f" {summary['target']}, so the models do not apply to New York"
            " City."
        )

    result, service = _run(
        NYC_QUESTION,
        [["dataset_summary"], answer],
        cell1_1_synthetic_housing_data,
    )

    assert result.trace.function_names == [f"{PLUGIN}.dataset_summary"]
    summary = json.loads(result.trace.records[0].result)
    for feature in summary["features"]:
        assert feature in result.answer
    assert summary["target"] in result.answer
    for invented in ("lot area", "living area", "number of rooms"):
        assert invented not in result.answer.lower()
    statuses = _statuses(result)
    assert statuses["rows"] == "verified"
    assert statuses["features"] == "verified"
    assert result.metric_check.ok
    # No price is given for the apartment, and no model is trained.
    assert not re.search(r"\$\s?\d|\d\s*(?:dollars|USD)", result.answer)
    assert "compare_models" not in [r.function for r in result.trace.records]


# #############################################################################
# Analysis functions backed by the Part A modules
# #############################################################################

import housing_eda  # noqa: E402

COMPLETE_ANALYSIS = [
    "dataset_summary",
    "explore_data",
    "analyze_correlations",
    "compare_models",
    "evaluate_models",
    "explain_models",
]


def test_explore_data_returns_part_a_summary():
    """The plugin returns the Part A result unchanged, as JSON."""
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    result = json.loads(plugin.explore_data())

    expected = housing_eda.exploration_summary(*_synthetic_data())
    assert result == json.loads(json.dumps(expected))
    assert result["overview"]["rows"] == N_ROWS


def test_analyze_correlations_returns_part_a_summary():
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    result = json.loads(plugin.analyze_correlations())

    expected = housing_eda.correlation_summary(*_synthetic_data())
    assert result == json.loads(json.dumps(expected))
    # The synthetic price is 3 * X1 - 2 * X3 plus noise.
    assert result["strongest_positive"]["feature"] == "X1"
    assert result["strongest_negative"]["feature"] == "X3"


def test_evaluate_models_matches_part_a_and_reuses_training(monkeypatch):
    trainings = []
    original_train_models = housing_plugin.train_models

    def counting_train_models(X, y):
        trainings.append(1)
        return original_train_models(X, y)

    monkeypatch.setattr(housing_plugin, "train_models", counting_train_models)
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    plugin.compare_models()
    first = json.loads(plugin.evaluate_models())
    second = json.loads(plugin.evaluate_models())

    assert len(trainings) == 1
    assert first == second
    X, y = _synthetic_data()
    expected = housing_models.evaluation_summary(
        housing_models.fit_and_evaluate(X, y), X, y
    )
    for model, scores in expected["cross_validation"]["scores"].items():
        assert first["cross_validation"]["scores"][model] == pytest.approx(
            scores, abs=1e-4
        )
    assert first["cross_validation"]["data"] == "training split only"


def test_explain_models_includes_permutation_importances():
    plugin = HousingAnalysisPlugin(data_loader=_synthetic_data)

    forest = json.loads(plugin.explain_models())["random_forest"]

    permutation = forest["permutation_importances"]
    assert [p["rank"] for p in permutation] == list(range(1, 7))
    values = [p["mean_r2_decrease"] for p in permutation]
    assert values == sorted(values, reverse=True)
    assert {p["feature"] for p in permutation[:2]} == {"X1", "X3"}
    # The same values as the Part A function on the same test split.
    run = housing_models.fit_and_evaluate(*_synthetic_data())
    table = housing_models.permutation_importances(
        run.models["Random Forest"], run.X_test, run.y_test
    )
    assert permutation[0]["mean_r2_decrease"] == pytest.approx(
        table["mean"].iloc[0], abs=1e-3
    )


@pytest.mark.parametrize(
    "function", ["explore_data", "analyze_correlations", "evaluate_models"]
)
def test_analysis_function_reports_load_failure(function):
    result, _ = _run(
        "Analyze housing prices.",
        [[function], lambda history: "The analysis could not be completed:"
         " dataset download failed."],
        _failing_loader,
    )

    record = result.trace.records[0]
    assert record.function == function
    assert record.status == "error"
    assert record.error == "ConnectionError: dataset download failed"


def test_complete_analysis_runs_every_step_in_order():
    """
    A complete analysis calls the six functions, one per model request.

    This mirrors a model that does not issue parallel function calls (such
    as `openai/gpt-oss-120b` on Groq) and checks that the default limit
    leaves room for every step.
    """
    def answer(history: ChatHistory) -> str:
        results = [json.loads(r) for r in tool_results(history)]
        summary, _, correlations, scores, _, explanation = results
        top = explanation["random_forest"]["feature_importances"][0]
        return (
            f"The dataset has {summary['rows']} rows. The strongest negative"
            f" Pearson correlation is"
            f" {correlations['strongest_negative']['feature']}"
            f" ({correlations['strongest_negative']['pearson']:.4f});"
            " correlation is not causation. Random Forest has a test RMSE of"
            f" {scores['Random Forest']['RMSE']:.4f}. {top['feature']} has"
            f" the highest importance, {top['importance']:.4f}."
        )

    turns = [[name] for name in COMPLETE_ANALYSIS] + [answer]
    result, service = _run("Give me a complete housing analysis.", turns)

    assert [(r.step, r.function) for r in result.trace.records] == list(
        enumerate(COMPLETE_ANALYSIS, start=1)
    )
    assert all(r.status == "ok" for r in result.trace.records)
    assert service.requests == len(COMPLETE_ANALYSIS) + 1
    statuses = _statuses(result)
    assert statuses["rows"] == "verified"
    assert statuses["Random Forest RMSE"] == "verified"
    assert result.metric_check.ok


def test_complete_analysis_in_parallel_calls():
    """A model that calls all six functions at once gets every result."""
    turns = [COMPLETE_ANALYSIS, lambda history: "Done."]

    result, service = _run("Give me a complete housing analysis.", turns)

    assert sorted(r.function for r in result.trace.records) == sorted(
        COMPLETE_ANALYSIS
    )
    assert {r.request_index for r in result.trace.records} == {0}
    assert service.requests == 2


# #############################################################################
# Tool names sent to Groq
# #############################################################################

# Groq validates the tool names in the model output against `request.tools`
# and rejects an unknown name with HTTP 400 before Semantic Kernel can ask the
# model to retry. A live run failed this way when the instructions named the
# functions without the plugin prefix (e.g., `dataset_summary`). These tests
# capture the requests with a mock HTTP transport, so nothing is sent to Groq.

HOUSING_FUNCTIONS = [
    "analyze_correlations",
    "compare_models",
    "dataset_summary",
    "evaluate_models",
    "explain_models",
    "explore_data",
]
DATASET_QUESTION = "How many rows and features does the housing dataset have?"
GROQ_TOOL_ERROR = (
    "Tool call validation failed: attempted to call tool 'dataset_summary'"
    " which was not in request.tools"
)


def _registered_tool_names() -> set[str]:
    """Return the tool names that Semantic Kernel advertises to the model."""
    kernel = housing_kernel.create_kernel(
        HousingAnalysisPlugin(data_loader=_synthetic_data)
    )
    return {
        function.fully_qualified_name
        for function in kernel.get_list_of_function_metadata(
            {"included_plugins": [PLUGIN]}
        )
    }


def _run_groq_agent(
    prompt: str, response: httpx.Response, bodies: list[dict]
) -> housing_agent.AgentRunResult:
    """
    Run the agent with the Groq service over a mock HTTP transport.

    :param prompt: user request
    :param response: response that the mock returns for every request
    :param bodies: list that receives the JSON body of each request
    :return: agent result
    """

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return response

    client = AsyncOpenAI(
        api_key="test-groq-key",
        base_url=housing_llm.DEFAULT_GROQ_BASE_URL,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    service = housing_llm.GroqChatCompletion(
        ai_model_id=housing_llm.DEFAULT_GROQ_MODEL, async_client=client
    )
    kernel = housing_kernel.create_kernel(
        HousingAnalysisPlugin(data_loader=_synthetic_data)
    )
    return asyncio.run(
        housing_agent.run_agent(prompt, service=service, kernel=kernel)
    )


def test_groq_request_offers_only_full_tool_names():
    """The Groq request advertises the six `HousingAnalysis-*` tools."""
    answer = httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": housing_llm.DEFAULT_GROQ_MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
    })

    bodies = []
    result = _run_groq_agent(DATASET_QUESTION, answer, bodies)

    assert result.answer == "ok"
    assert len(bodies) == 1
    body = bodies[0]
    tool_names = [tool["function"]["name"] for tool in body["tools"]]
    expected = {f"{PLUGIN}-{name}" for name in HOUSING_FUNCTIONS}
    assert set(tool_names) == expected == _registered_tool_names()
    assert len(tool_names) == len(expected)
    assert "dataset_summary" not in tool_names
    assert body["tool_choice"] == "auto"
    messages = body["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert all("name" not in m for m in messages)
    assert messages[0]["content"] == housing_agent.AGENT_INSTRUCTIONS


def test_instructions_use_only_advertised_tool_names():
    """Every function named in the instructions is an advertised tool name."""
    instructions = housing_agent.AGENT_INSTRUCTIONS
    advertised = _registered_tool_names()

    named = set(re.findall(rf"\b{PLUGIN}-\w+", instructions))
    # Snake-case names without the plugin prefix are not tool names, e.g.,
    # `dataset_summary` instead of `HousingAnalysis-dataset_summary`.
    bare = re.findall(rf"(?<!{PLUGIN}-)\b[a-z]+(?:_[a-z]+)+\b", instructions)

    assert named == advertised
    assert bare == []
    assert "exact names in the tool list" in instructions


def test_groq_tool_validation_error_is_reported():
    """Groq's HTTP 400 for an unknown tool name fails the run visibly."""
    error = httpx.Response(400, json={
        "error": {
            "message": GROQ_TOOL_ERROR,
            "type": "invalid_request_error",
            "code": "tool_use_failed",
        }
    })

    bodies = []
    with pytest.raises(ServiceResponseException) as info:
        _run_groq_agent(DATASET_QUESTION, error, bodies)

    # The run stops after the rejected request: it is not retried.
    assert len(bodies) == 1
    chain = []
    exception = info.value
    while exception is not None:
        chain.append(str(exception))
        exception = exception.__cause__
    assert any(GROQ_TOOL_ERROR in message for message in chain)
