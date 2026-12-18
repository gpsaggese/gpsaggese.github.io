"""
Tests for the labeled-metric check of agent answers.

The answers in the `REAL_*` constants were produced by the agent in live
runs (Groq `openai/gpt-oss-120b` and Ollama `qwen3:4b`); the tool results are
the values returned by the plugin on the UCI dataset. The Groq answers that
the example notebook replays are imported from the project utils.
"""

import json

import pytest

import housing_trace
import housing_verify
from housing_plugins.housing_plugin import HousingAnalysisPlugin
from UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils import (
    REAL_GROQ_COMPARE,
    REAL_GROQ_FEATURES,
    REAL_GROQ_ROWS,
    cell1_1_synthetic_housing_data,
)

SUMMARY = {
    "rows": 414,
    "features": [
        "X1 transaction date",
        "X2 house age",
        "X3 distance to the nearest MRT station",
        "X4 number of convenience stores",
        "X5 latitude",
        "X6 longitude",
    ],
    "target": "Y house price of unit area",
    "missing_values": 0,
}
SCORES = {
    "Linear Regression": {
        "MAE": 5.3053556900741405,
        "RMSE": 7.3147535245216915,
        "R2": 0.681058055509592,
    },
    "Random Forest": {
        "MAE": 3.9651934308663237,
        "RMSE": 5.670520379199749,
        "R2": 0.8083282645495542,
    },
}

# `explain_models` values on the UCI dataset (intercept and units omitted).
COEFFICIENTS = {
    "X1 transaction date": 5.440741856695832,
    "X2 house age": -0.2707914899624978,
    "X3 distance to the nearest MRT station": -0.00475863891729394,
    "X4 number of convenience stores": 1.0914252676919687,
    "X5 latitude": 229.04305381550003,
    "X6 longitude": -29.49259077619822,
}
IMPORTANCES = {
    "X3 distance to the nearest MRT station": 0.5662583016484389,
    "X2 house age": 0.1691077927571805,
    "X5 latitude": 0.12495325198421754,
    "X6 longitude": 0.07027734910701094,
    "X1 transaction date": 0.04269781599543256,
    "X4 number of convenience stores": 0.02670548850771946,
}
EXPLANATION = {
    "linear_regression": {
        "coefficients": [
            {"feature": f, "coefficient": c} for f, c in COEFFICIENTS.items()
        ],
    },
    "random_forest": {
        "feature_importances": [
            {"rank": rank, "feature": f, "importance": i}
            for rank, (f, i) in enumerate(IMPORTANCES.items(), start=1)
        ],
    },
}
X3 = "X3 distance to the nearest MRT station"

# Live Groq answer to "Explain the models." (Dec 3 2026): explanation labels
# appear only in the section headings.
REAL_GROQ_EXPLAIN = """**Linear Regression (units shown for each coefficient)**
- Intercept: ‑13 044.2319 (10 000 NTD/ping)
- X1 transaction date: +5.4407 × (year) → 10 000 NTD/ping per year
- X2 house age: ‑0.2708 × (year) → 10 000 NTD/ping per year
- X3 distance to nearest MRT: ‑0.0047586 × (meter) → 10 000 NTD/ping per meter
- X4 number of convenience stores: +1.0914 × (store) → 10 000 NTD/ping per store
- X5 latitude: +229.0431 × (degree) → 10 000 NTD/ping per degree
- X6 longitude: ‑29.4926 × (degree) → 10 000 NTD/ping per degree

**Random Forest feature importances (ranked)**
1. X3 distance to nearest MRT – 0.5663
2. X2 house age – 0.1691
3. X5 latitude – 0.1249
4. X6 longitude – 0.0703
5. X1 transaction date – 0.0427
6. X4 number of convenience stores – 0.0267

*Note:* Coefficients are in different units, so they cannot be compared for importance. Random‑forest importances reflect how much the model relies on each feature, not causation."""

REAL_GROQ_BOTH = """**Dataset overview**
- Rows: 414
- Features: X1 transaction date, X2 house age, X3 distance to the nearest MRT station, X4 number of convenience stores, X5 latitude, X6 longitude
- Target: Y house price of unit area
- Missing values: 0

**Model comparison (test set)**

| Model            | MAE   | RMSE  | R² |
|------------------|------|-------|-----|
| Linear Regression| 5.3054 | 7.3148 | 0.6811 |
| Random Forest    | 3.9652 | 5.6705 | 0.8083 |

The Random Forest model outperforms Linear Regression on all three metrics, showing lower errors and a higher R²."""
REAL_OLLAMA_COMPARE = (
    "Random Forest performs better on the test set with MAE: 3.9652, "
    "RMSE: 5.6705, R2: 0.8083."
)
REAL_OLLAMA_BOTH = """Dataset overview: 414 rows, features ["X1 transaction date", "X2 house age", "X3 distance to nearest MRT", "X4 number of convenience stores", "X5 latitude", "X6 longitude"], target: "Y house price of unit area", 0 missing values.

Model comparison:
- Linear Regression: MAE 5.3054, RMSE 7.3148, R² 0.6811
- Random Forest: MAE 3.9652, RMSE 5.6705, R² 0.8083"""

MODEL_METRICS = [
    f"{model} {metric}"
    for model in SCORES
    for metric in ("MAE", "RMSE", "R²")
]


def _trace(
    summary=True,
    scores=True,
    scores_status="ok",
    explanation=False,
    explanation_status="ok",
):
    trace = housing_trace.ExecutionTrace()
    if summary:
        trace.records.append(housing_trace.FunctionCallRecord(
            step=1, request_index=0, plugin="HousingAnalysis",
            function="dataset_summary", arguments={}, status="ok",
            result=json.dumps(SUMMARY),
        ))
    if scores:
        trace.records.append(housing_trace.FunctionCallRecord(
            step=2, request_index=0, plugin="HousingAnalysis",
            function="compare_models", arguments={}, status=scores_status,
            result=json.dumps(SCORES) if scores_status == "ok" else "error",
        ))
    if explanation:
        trace.records.append(housing_trace.FunctionCallRecord(
            step=3, request_index=1, plugin="HousingAnalysis",
            function="explain_models", arguments={},
            status=explanation_status,
            result=(
                json.dumps(EXPLANATION)
                if explanation_status == "ok" else "error"
            ),
        ))
    return trace


def _statuses(report):
    return {check.metric: check.status for check in report.checks}


def test_real_groq_dataset_answer():
    report = housing_verify.check_reported_metrics(
        REAL_GROQ_ROWS, _trace(scores=False)
    )

    assert _statuses(report) == {
        "rows": "verified",
        "features": "verified",
        "missing_values": "not_reported",
    }
    assert report.ok


def test_real_groq_comparison_sentence():
    """Values in a sentence naming both models are checked per metric."""
    report = housing_verify.check_reported_metrics(
        REAL_GROQ_COMPARE, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert all(statuses[m] == "verified" for m in MODEL_METRICS)
    assert report.issues == []
    assert report.ok


def test_real_groq_table_answer():
    report = housing_verify.check_reported_metrics(REAL_GROQ_BOTH, _trace())

    statuses = _statuses(report)
    assert statuses["rows"] == "verified"
    assert statuses["missing_values"] == "verified"
    # The features are listed by name, not counted.
    assert statuses["features"] == "not_reported"
    assert all(statuses[m] == "verified" for m in MODEL_METRICS)
    assert report.ok


@pytest.mark.parametrize("answer", [REAL_OLLAMA_COMPARE, REAL_OLLAMA_BOTH])
def test_real_ollama_answers(answer):
    report = housing_verify.check_reported_metrics(answer, _trace())

    assert report.ok
    assert _statuses(report)["Random Forest R²"] == "verified"


def test_rounded_and_percentage_values_match():
    answer = "Random Forest: MAE 3.97, RMSE 5.7, R² 0.81 (81%)."

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    statuses = _statuses(report)
    assert statuses["Random Forest MAE"] == "verified"
    assert statuses["Random Forest RMSE"] == "verified"
    assert statuses["Random Forest R²"] == "verified"
    assert report.ok


def test_wrong_value_is_a_mismatch():
    answer = "Random Forest: MAE 4.2000, RMSE 5.6705, R² 0.8083."

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    assert _statuses(report)["Random Forest MAE"] == "mismatch"
    assert not report.ok


def test_swapped_model_values_are_mismatches():
    answer = (
        "- Linear Regression: MAE 3.9652, RMSE 5.6705, R² 0.8083\n"
        "- Random Forest: MAE 5.3054, RMSE 7.3148, R² 0.6811"
    )

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    statuses = _statuses(report)
    assert all(statuses[m] == "mismatch" for m in MODEL_METRICS)
    assert not report.ok


def test_swapped_values_in_table_are_mismatches():
    answer = (
        "| Model | MAE | RMSE | R² |\n"
        "|---|---|---|---|\n"
        "| Linear Regression | 3.9652 | 5.6705 | 0.8083 |\n"
        "| Random Forest | 5.3054 | 7.3148 | 0.6811 |"
    )

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    assert all(_statuses(report)[m] == "mismatch" for m in MODEL_METRICS)


def test_transposed_table():
    answer = (
        "| Metric | Linear Regression | Random Forest |\n"
        "|---|---|---|\n"
        "| MAE | 5.3054 | 3.9652 |\n"
        "| RMSE | 7.3148 | 5.6705 |\n"
        "| R² | 0.6811 | 0.8083 |"
    )

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    assert all(_statuses(report)[m] == "verified" for m in MODEL_METRICS)


def test_unattributed_wrong_value_is_an_issue():
    answer = "The two models reach an MAE of 3.9652 and 4.5000."

    report = housing_verify.check_reported_metrics(answer, _trace(summary=False))

    assert report.issues == ["MAE 4.5000 matches no model's MAE"]
    assert not report.ok


def test_metrics_without_supporting_result_are_issues():
    """Metrics reported when compare_models did not run are flagged."""
    answer = "The dataset has 414 rows. Random Forest has an R² of 0.81."

    report = housing_verify.check_reported_metrics(answer, _trace(scores=False))

    assert report.issues == [
        "R² 0.81 is reported, but no compare_models result supports it"
    ]
    assert not report.ok


def test_failed_function_results_are_not_used():
    answer = "Random Forest has an R² of 0.81."

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False, scores_status="error")
    )

    assert report.checks == []
    assert len(report.issues) == 1


@pytest.mark.parametrize(
    "answer, metric, status",
    [
        ("The dataset has 400 rows.", "rows", "mismatch"),
        ("There are no missing values.", "missing_values", "verified"),
        ("It has 3 missing values.", "missing_values", "mismatch"),
        ("It has 6 input features.", "features", "verified"),
        ("Number of features: 5", "features", "mismatch"),
    ],
)
def test_dataset_facts(answer, metric, status):
    report = housing_verify.check_reported_metrics(answer, _trace(scores=False))

    assert _statuses(report)[metric] == status


def test_feature_names_are_not_counts():
    """Digits inside feature names such as `X6` are not feature counts."""
    report = housing_verify.check_reported_metrics(
        "Features: X1 transaction date, X6 longitude", _trace(scores=False)
    )

    assert _statuses(report)["features"] == "not_reported"


def test_no_results_and_no_metrics():
    report = housing_verify.check_reported_metrics(
        "Hello.", housing_trace.ExecutionTrace()
    )

    assert report.checks == []
    assert report.ok
    assert report.format() == "No labeled metrics to check."


# #############################################################################
# Explanation values from `explain_models`
# #############################################################################


def _explanation_report(answer, **kwargs):
    kwargs.setdefault("summary", False)
    kwargs.setdefault("scores", False)
    return housing_verify.check_reported_metrics(
        answer, _trace(explanation=True, **kwargs)
    )


def _explanation_statuses(report):
    """Return the statuses of the explanation checks only."""
    return {
        check.metric: check.status
        for check in report.checks
        if " coefficient: " in check.metric or " importance: " in check.metric
    }


@pytest.mark.parametrize("value", ["-0.0048", "\u22120.0048", "\u20130.0048"])
def test_signed_coefficient_is_verified(value):
    """ASCII, Unicode minus, and en dash signs are read as negative."""
    report = _explanation_report(f"The coefficient of X3 is {value}.")

    assert _explanation_statuses(report) == {
        f"Linear Regression coefficient: {X3}": "verified"
    }
    assert report.ok


def test_wrong_coefficient_is_a_mismatch():
    report = _explanation_report("X2 house age has a coefficient of -0.35.")

    assert _explanation_statuses(report) == {
        "Linear Regression coefficient: X2 house age": "mismatch"
    }
    assert not report.ok


def test_wrong_explicit_sign_is_a_mismatch():
    report = _explanation_report("The coefficient of X3 is +0.0048.")

    assert _explanation_statuses(report) == {
        f"Linear Regression coefficient: {X3}": "mismatch"
    }


def test_unsigned_negative_coefficient_is_magnitude_only():
    """Only the magnitude is checked, so the status is not `verified`."""
    report = _explanation_report(
        "Price falls with distance to the nearest MRT station, with a"
        " coefficient of 0.0048 per meter."
    )

    assert _explanation_statuses(report) == {
        f"Linear Regression coefficient: {X3}": "magnitude_only"
    }
    assert report.ok


def test_unsigned_positive_coefficient_is_verified():
    report = _explanation_report("X4 has a coefficient of 1.0914.")

    assert _explanation_statuses(report) == {
        "Linear Regression coefficient: X4 number of convenience stores":
            "verified"
    }


@pytest.mark.parametrize(
    ("value", "status"),
    [("0.5663", "verified"), ("57%", "verified"), ("0.62", "mismatch")],
)
def test_importance_values(value, status):
    report = _explanation_report(f"X3 has an importance of {value}.")

    assert _explanation_statuses(report) == {
        f"Random Forest importance: {X3}": status
    }


def test_rounded_values_are_verified():
    report = _explanation_report(
        "The X5 latitude coefficient is 229.04. The X6 longitude coefficient"
        " is -29.49. The importance of X3 is 0.57."
    )

    assert set(_explanation_statuses(report).values()) == {"verified"}
    assert len(report.checks) == 3


def test_feature_found_by_description_or_after_the_value():
    report = _explanation_report(
        "The importance of house age is 0.1691. An importance of 0.5663"
        " belongs to X3."
    )

    assert _explanation_statuses(report) == {
        "Random Forest importance: X2 house age": "verified",
        f"Random Forest importance: {X3}": "verified",
    }


def test_two_features_in_one_sentence():
    """Each value belongs to the feature named just before it."""
    report = _explanation_report(
        "X5 latitude has an importance of 0.1250 and X6 longitude has an"
        " importance of 0.0703."
    )

    assert _explanation_statuses(report) == {
        "Random Forest importance: X5 latitude": "verified",
        "Random Forest importance: X6 longitude": "verified",
    }


def test_value_without_feature():
    """A value without a feature is only an issue if no feature has it."""
    matching = _explanation_report("The highest importance is 0.5663.")
    wrong = _explanation_report("The highest importance is 0.9123.")

    assert matching.checks == [] and matching.issues == []
    assert wrong.issues == ["Importance 0.9123 matches no feature's importance"]


def test_unrelated_numbers_are_not_checked():
    """Integers, ranks, and numbers far from a label are ignored."""
    report = _explanation_report(
        "Feature importance matters: X3 ranks 1 of 6. The dataset was"
        " collected over several years and the average price is 37.98."
    )

    assert report.checks == []
    assert report.issues == []


def test_metrics_and_explanations_in_one_sentence():
    report = _explanation_report(
        "Random Forest (R² 0.8083) relies most on X3 (importance 0.5663).",
        scores=True,
    )

    statuses = _statuses(report)
    assert statuses["Random Forest R²"] == "verified"
    assert statuses[f"Random Forest importance: {X3}"] == "verified"
    assert report.issues == []


def test_coefficient_table_skips_unit_columns():
    answer = """| Feature | Coefficient | Feature unit | Coefficient unit |
|---|---|---|---|
| X1 transaction date | 5.4407 | year | 10 000 NTD per ping per year |
| X3 distance to the nearest MRT station | \u20130.0048 | meter | 10 000 NTD \
per ping per meter |"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        "Linear Regression coefficient: X1 transaction date": "verified",
        f"Linear Regression coefficient: {X3}": "verified",
    }
    assert report.issues == []


def test_importance_table_with_rank_column():
    answer = """| Rank | Feature | Importance |
|---|---|---|
| 1 | X3 distance to the nearest MRT station | 0.5663 |
| 2 | X2 house age | 0.2000 |"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        f"Random Forest importance: {X3}": "verified",
        "Random Forest importance: X2 house age": "mismatch",
    }


@pytest.mark.parametrize("status", [None, "error"])
def test_explanation_without_supporting_result_is_an_issue(status):
    trace = _trace(
        summary=False,
        scores=False,
        explanation=status is not None,
        explanation_status=status or "ok",
    )

    report = housing_verify.check_reported_metrics(
        "X3 has an importance of 0.5663.", trace
    )

    assert report.issues == [
        "Importance 0.5663 is reported, but no explain_models result"
        " supports it"
    ]


def test_answers_without_explanations_are_unchanged():
    report = _explanation_report(REAL_GROQ_COMPARE, scores=True)

    assert _explanation_statuses(report) == {}
    assert all(_statuses(report)[m] == "verified" for m in MODEL_METRICS)
    assert report.ok


def test_real_groq_features_answer():
    report = _explanation_report(REAL_GROQ_FEATURES, scores=True)

    assert _explanation_statuses(report) == {
        f"Random Forest importance: {X3}": "verified"
    }
    assert report.issues == []


def test_plugin_explanation_on_synthetic_data():
    """Values rounded from a real `explain_models` result are verified."""
    plugin = HousingAnalysisPlugin(data_loader=cell1_1_synthetic_housing_data)
    explanation = json.loads(plugin.explain_models())
    coefficient = explanation["linear_regression"]["coefficients"][1]
    importance = explanation["random_forest"]["feature_importances"][0]
    trace = housing_trace.ExecutionTrace()
    trace.records.append(housing_trace.FunctionCallRecord(
        step=1, request_index=0, plugin="HousingAnalysis",
        function="explain_models", arguments={}, status="ok",
        result=json.dumps(explanation),
    ))
    answer = (
        f"{coefficient['feature']} has a coefficient of"
        f" {coefficient['coefficient']:+.4f}. {importance['feature']} has the"
        f" highest importance, {importance['importance']:.4f}."
    )

    report = housing_verify.check_reported_metrics(answer, trace)

    assert set(_explanation_statuses(report).values()) == {"verified"}
    assert len(report.checks) == 2
    assert report.ok


# #############################################################################
# Explanation values in lists under a section heading
# #############################################################################


def test_section_lists_are_checked():
    """Bullet and numbered items take their kind from the heading above."""
    answer = """Linear Regression coefficients
- X2 house age: -0.2708
- X5 latitude: +229.0431

Random Forest feature importances (ranked)
1. X3 distance to the nearest MRT station \u2013 0.5663
2. X2 house age \u2013 0.1691"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        "Linear Regression coefficient: X2 house age": "verified",
        "Linear Regression coefficient: X5 latitude": "verified",
        f"Random Forest importance: {X3}": "verified",
        "Random Forest importance: X2 house age": "verified",
    }


def test_wrong_values_in_section_lists_are_mismatches():
    answer = """Feature importances:
1) X3 \u2013 0.4000
2) X2 house age \u2013 0.1691

Coefficients:
\u2022 X6 longitude: +29.4926"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        f"Random Forest importance: {X3}": "mismatch",
        "Random Forest importance: X2 house age": "verified",
        "Linear Regression coefficient: X6 longitude": "mismatch",
    }
    assert not report.ok


def test_section_items_ignore_units_ranks_and_intercept():
    """Only the first decimal value of an item that names a feature is read."""
    answer = """Linear Regression coefficients
- Intercept: -13044.2319
- X1 transaction date: +5.4407 \u00d7 (year) \u2192 10 000 NTD per ping \
per year"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        "Linear Regression coefficient: X1 transaction date": "verified"
    }
    assert report.issues == []


def test_section_ends_at_a_paragraph():
    answer = """Random Forest feature importances
1. X3 \u2013 0.5663

The model also uses the location.
- X2 house age: 0.9000"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        f"Random Forest importance: {X3}": "verified"
    }
    assert report.issues == []


def test_section_with_unsigned_coefficient_is_magnitude_only():
    answer = """Coefficients (per unit)
- X3 distance to the nearest MRT station: 0.0048
- X2 house age: \u20110.2708"""

    report = _explanation_report(answer)

    assert _explanation_statuses(report) == {
        f"Linear Regression coefficient: {X3}": "magnitude_only",
        "Linear Regression coefficient: X2 house age": "verified",
    }


def test_heading_with_both_kinds_starts_no_section():
    answer = """Coefficients and importances
- X3: 0.5663
- X2 house age: -0.2708"""

    report = _explanation_report(answer)

    assert report.checks == []
    assert report.issues == []


def test_real_groq_explain_answer():
    """
    All 12 values of the recorded heading-and-list answer are checked.

    Groq reported the X5 latitude importance 0.12495 as 0.1249. Rounded to 4
    decimals it is 0.1250, so the truncated value is a mismatch.
    """
    report = _explanation_report(REAL_GROQ_EXPLAIN)

    statuses = _explanation_statuses(report)
    assert len(statuses) == 12
    assert statuses.pop("Random Forest importance: X5 latitude") == "mismatch"
    assert set(statuses.values()) == {"verified"}
    assert report.issues == []


# #############################################################################
# Permutation importances
# #############################################################################

PERMUTATION = {
    "X3 distance to the nearest MRT station": 0.9223,
    "X2 house age": 0.1605,
}


def _permutation_trace():
    explanation = json.loads(json.dumps(EXPLANATION))
    explanation["random_forest"]["permutation_importances"] = [
        {"rank": rank, "feature": f, "mean_r2_decrease": v, "std": 0.01}
        for rank, (f, v) in enumerate(PERMUTATION.items(), start=1)
    ]
    trace = housing_trace.ExecutionTrace()
    trace.records.append(housing_trace.FunctionCallRecord(
        step=1, request_index=0, plugin="HousingAnalysis",
        function="explain_models", arguments={}, status="ok",
        result=json.dumps(explanation),
    ))
    return trace


def test_permutation_importance_is_checked_separately():
    """A permutation importance is not compared with the impurity value."""
    answer = (
        f"{X3} has an impurity importance of 0.5663 and a permutation"
        " importance of 0.9223."
    )

    report = housing_verify.check_reported_metrics(
        answer, _permutation_trace()
    )

    assert _statuses(report) == {
        f"Random Forest importance: {X3}": "verified",
        f"Random Forest permutation: {X3}": "verified",
    }
    assert report.ok


def test_wrong_permutation_importance_is_a_mismatch():
    answer = f"{X3} has a permutation importance of 0.5663."

    report = housing_verify.check_reported_metrics(
        answer, _permutation_trace()
    )

    assert _statuses(report) == {
        f"Random Forest permutation: {X3}": "mismatch"
    }
    assert not report.ok


def test_permutation_section_list_is_checked():
    answer = """Random Forest permutation importances
1. X3 distance to the nearest MRT station – 0.9223
2. X2 house age – 0.1605"""

    report = housing_verify.check_reported_metrics(
        answer, _permutation_trace()
    )

    assert set(_statuses(report).values()) == {"verified"}
    assert len(report.checks) == 2


# #############################################################################
# Cross-validation and split-stability scores
# #############################################################################


def test_cross_validation_scores_are_not_test_scores():
    """CV and split-stability values are skipped, not flagged."""
    answer = (
        "Random Forest has a test RMSE of 5.6705. In 5-fold"
        " cross-validation its mean R² is 0.6565. It has the lower RMSE in"
        " 9 of 10 train/test splits."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    assert _statuses(report)["Random Forest RMSE"] == "verified"
    assert _statuses(report)["Random Forest R²"] == "not_reported"
    assert report.issues == []
    assert report.ok


def test_wrong_test_score_next_to_cv_score_is_still_caught():
    answer = (
        "Random Forest has a test RMSE of 5.1705. Its cross-validated RMSE"
        " is 7.9242."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    assert _statuses(report)["Random Forest RMSE"] == "mismatch"
    assert not report.ok


def test_cross_validation_table_columns_are_skipped():
    answer = """| Model | Test RMSE | CV RMSE |
|---|---|---|
| Random Forest | 5.6705 | 7.9242 |
| Linear Regression | 7.3148 | 9.1109 |"""

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    assert _statuses(report)["Random Forest RMSE"] == "verified"
    assert _statuses(report)["Linear Regression RMSE"] == "verified"
    assert report.issues == []


# #############################################################################
# Sentences that name both models
# #############################################################################

# In a sentence that names both models, each value is attributed to one
# model, so swapped values are mismatches instead of matching either model.


def test_swapped_values_in_one_sentence_are_mismatches():
    answer = (
        "Linear Regression has RMSE 5.6705 and Random Forest has RMSE 7.3148."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Linear Regression RMSE"] == "mismatch"
    assert statuses["Random Forest RMSE"] == "mismatch"
    assert not report.ok


def test_swapped_values_in_comparison_pair_are_mismatches():
    """The recorded Groq sentence with the two MAE values swapped."""
    answer = REAL_GROQ_COMPARE.replace(
        "(3.9652 vs 5.3054)", "(5.3054 vs 3.9652)"
    )
    assert answer != REAL_GROQ_COMPARE

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Random Forest MAE"] == "mismatch"
    assert statuses["Linear Regression MAE"] == "mismatch"
    assert statuses["Random Forest RMSE"] == "verified"
    assert statuses["Linear Regression RMSE"] == "verified"
    assert not report.ok


def test_swapped_value_after_than_is_a_mismatch():
    """The value after "than" belongs to the other model."""
    answer = (
        "Random Forest's RMSE is 7.3148, higher than 5.6705 for Linear"
        " Regression."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Random Forest RMSE"] == "mismatch"
    assert statuses["Linear Regression RMSE"] == "mismatch"
    assert not report.ok


def test_unnamed_value_belongs_to_last_named_model():
    """R² without a model name belongs to the model named before it."""
    answer = (
        "Random Forest has an RMSE of 5.6705 and R² of 0.6811; Linear"
        " Regression has an RMSE of 7.3148 and R² of 0.8083."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Random Forest RMSE"] == "verified"
    assert statuses["Linear Regression RMSE"] == "verified"
    assert statuses["Random Forest R²"] == "mismatch"
    assert statuses["Linear Regression R²"] == "mismatch"
    assert not report.ok


@pytest.mark.parametrize(
    "answer",
    [
        "Linear Regression has RMSE 7.3148 and Random Forest has RMSE 5.6705.",
        "Random Forest's RMSE is 5.6705, lower than 7.3148 for Linear"
        " Regression.",
        "Linear Regression (RMSE 7.3148) is worse than Random Forest"
        " (RMSE 5.6705).",
        "RF has RMSE 5.6705 while LR has RMSE 7.3148.",
    ],
)
def test_correct_sentences_naming_both_models_are_verified(answer):
    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Random Forest RMSE"] == "verified"
    assert statuses["Linear Regression RMSE"] == "verified"
    assert report.issues == []
    assert report.ok


def test_values_for_models_named_together_are_verified():
    """Values stay unattributed and are checked against both models."""
    answer = (
        "Linear Regression and Random Forest have RMSE 7.3148 and 5.6705,"
        " respectively. Comparing Linear Regression and Random Forest, the"
        " MAE is 5.3054 and 3.9652."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    statuses = _statuses(report)
    assert statuses["Linear Regression MAE"] == "verified"
    assert statuses["Random Forest MAE"] == "verified"
    assert statuses["Linear Regression RMSE"] == "verified"
    assert statuses["Random Forest RMSE"] == "verified"
    assert report.ok


def test_swap_after_respectively_is_not_found():
    """Known limitation: values after "respectively" are not attributed."""
    answer = (
        "Linear Regression and Random Forest have RMSE 5.6705 and 7.3148,"
        " respectively."
    )

    report = housing_verify.check_reported_metrics(
        answer, _trace(summary=False)
    )

    assert report.ok


# #############################################################################
# Row counts of subsets
# #############################################################################

# Only the dataset size is compared with `dataset_summary`; counts of the
# test set or other subsets are skipped.


@pytest.mark.parametrize(
    "answer",
    [
        "The dataset has 414 rows and 6 features. The test set has 83 rows.",
        "The dataset has 414 rows; the training split has 331 rows and the"
        " test set has 83 rows.",
        "Of the 414 rows, 83 rows in the test set are used for scoring.",
        "Test rows: 83. Total rows: 414.",
        "The dataset (414 rows) is split 80/20, leaving 83 rows for testing.",
    ],
)
def test_subset_row_counts_are_not_the_dataset_size(answer):
    report = housing_verify.check_reported_metrics(
        answer, _trace(scores=False)
    )

    check = next(c for c in report.checks if c.metric == "rows")
    assert check.status == "verified"
    assert check.reported == ["414"]
    assert report.ok


@pytest.mark.parametrize(
    "answer",
    [
        "The dataset has 500 rows, and the test set has 83 rows.",
        "Of the 500 rows, 83 rows are in the test set.",
        "The dataset has 500 rows used for training and testing.",
    ],
)
def test_wrong_dataset_rows_next_to_subsets_are_mismatches(answer):
    report = housing_verify.check_reported_metrics(
        answer, _trace(scores=False)
    )

    check = next(c for c in report.checks if c.metric == "rows")
    assert check.status == "mismatch"
    assert check.reported == ["500"]
    assert not report.ok
