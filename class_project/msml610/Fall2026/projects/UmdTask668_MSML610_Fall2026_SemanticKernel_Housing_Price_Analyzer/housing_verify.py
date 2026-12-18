"""
Check the labeled metrics in an agent answer against the function results.

The check compares the numbers that the answer attaches to a known label
with the values returned by the executed functions:

- dataset facts from `dataset_summary`: number of rows, number of features,
  and missing-value count
- model metrics from `compare_models`: MAE, RMSE, and R² of each model
- model explanations from `explain_models`: Linear Regression coefficients
  and Random Forest importances that the answer reports; values labeled
  "permutation importance" are checked against the permutation importances

A reported value matches when it equals the function value after rounding
to the number of decimals used in the answer (e.g., `0.81` matches
`0.8083`); R² and importances may also be reported as percentages. Values
are attributed to a model when the sentence, line, or table row mentions
exactly one model. In a sentence that names both models, a value belongs to
the model named between it and the previous value; after a comparison word
such as "vs" or "than", to the other model; and otherwise to the model
named last. Values that stay unattributed (both models named together, or
"respectively") are checked against the values of all models.

The row count is the dataset size. Counts of a subset, such as "the test
set has 83 rows" or "83 rows in the test set", are not compared with it.

An explanation value is attributed to the closest feature mentioned before
it, or else after it. Features are found by full name (`X3 distance to the
nearest MRT station`), description (`distance to the nearest MRT station`),
or code (`X3`). A coefficient with an explicit sign must match in sign and
value. A coefficient without a sign is only compared by magnitude and gets
the status `magnitude_only`, because the direction of the effect is not
checked. A heading line that names one explanation kind (e.g., "Random
Forest feature importances") also applies to the list items (`-`, `•`,
`1.`) that follow it, until the next line that is not a list item; an item
is read only if it names a feature.

Values the check cannot read are skipped, never marked as verified.

Limitations:
- Only the labels above and the phrasings the check recognizes are read.
  Metrics in other phrasings are reported as `not_reported`
- Metrics in sentences or table cells about cross-validation, folds, or
  repeated splits come from `evaluate_models` and are skipped
- Correlations, exploration statistics, and residuals are not checked
- Matching values do not show that the explanations, comparisons, or
  conclusions in the answer are correct
- Swapped values are not found when both models are named together or the
  sentence says "respectively"
- Features and models named in other words (e.g., "MRT distance", "the
  forest") are not recognized
- Explanation values after the first one following a label or in a list
  item, values without a decimal point, and list items formatted with `*`
  are skipped
- A dataset size inside a clause about a subset (e.g., "the test set is
  drawn from 500 rows") is not checked

Import as:

import housing_verify
"""

import dataclasses
import json
import re

import housing_trace

DATASET_FUNCTION = "dataset_summary"
MODELS_FUNCTION = "compare_models"
EXPLAIN_FUNCTION = "explain_models"
METRICS = ("MAE", "RMSE", "R2")
METRIC_DISPLAY = {"MAE": "MAE", "RMSE": "RMSE", "R2": "R²"}

# Metric labels recognized in answers.
_METRIC_PATTERNS = {
    "RMSE": r"\bRMSE\b|root[- ]mean[- ]squared[- ]error",
    "MAE": r"\bMAE\b|mean[- ]absolute[- ]error",
    "R2": r"R²|R\^2|\bR2\b|R-squared|\bR squared\b|coefficient of determination",
}
_METRIC_RE = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in _METRIC_PATTERNS.items()),
    re.IGNORECASE,
)
# A number that is not part of a word such as `X1` or `R2`.
_NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(\s*%)?(?![\w])")
# Metrics from `evaluate_models` (cross-validation, repeated splits) are
# labeled like test metrics; sentences and table cells that mention these
# contexts are skipped instead of being checked against `compare_models`.
_EVALUATION_CONTEXT_RE = re.compile(
    r"cross[- ]?validat|\bCV\b|\bfolds?\b|\bsplits\b|training split",
    re.IGNORECASE,
)
# Maximum distance between a metric label and its value, in characters.
_MAX_LABEL_DISTANCE = 40
# Words between two values that compare them, e.g., `3.9652 vs 5.3054` or
# `lower than 7.3148`.
_COMPARISON_RE = re.compile(
    r"\bvs\b\.?|\bversus\b|\bcompared\s+(?:to|with)\b|\bagainst\b|\bthan\b",
    re.IGNORECASE,
)

_ROWS_PATTERNS = (
    r"(\d[\d,]*)\s+(?:rows|records|observations|samples|transactions)\b",
    r"\b(?:rows|records|observations|samples)\s*[:=]\s*(\d[\d,]*)",
)
_FEATURES_PATTERNS = (
    r"(\d+)\s+(?:input\s+|numeric\s+)?(?:features|predictors)\b",
    r"\b(?:number of features|features)\s*[:=]\s*(\d+)\b",
)
_MISSING_PATTERNS = (
    r"(\d+)\s+missing\b",
    r"\bmissing(?:[- ]values?)?\s*[:=]\s*(\d+)",
)
_NO_MISSING_RE = re.compile(r"\bno missing values?\b", re.IGNORECASE)
# A row count that describes a subset of the dataset, such as the test set,
# is not the dataset size: "the test set has 83 rows", "83 rows in the test
# set", or "test rows: 83".
_SUBSET_WORDS = (
    r"test(?:ing)?|train(?:ing)?|held[- ]?out|hold[- ]?out|validation"
)
_SUBSET_RE = re.compile(
    rf"\b(?:{_SUBSET_WORDS}|folds?|splits?|subsets?)\b", re.IGNORECASE
)
_SUBSET_AFTER_RE = re.compile(
    r"\s+(?:(?:are|were|is)\s+)?(?:in|of|from|for)\s+(?:the\s+|each\s+)?"
    rf"(?:{_SUBSET_WORDS})\b",
    re.IGNORECASE,
)
# The end of a clause: a sentence end, `;`, `:`, a parenthesis, a line break,
# or a comma that is not part of a number such as `1,234`.
_CLAUSE_END_RE = re.compile(r"[;:()\n]|(?<!\d),|,(?!\d)|[.!?](?=\s|$)")

# Explanation labels. "Coefficient of determination" is R², not a coefficient.
# "Permutation importance" comes first so that it is not read as an
# impurity importance.
_EXPLANATION_RE = re.compile(
    r"(?P<coefficient>\bcoef(?:ficient)?s?\b(?!\s+of\s+determination))"
    r"|(?P<permutation>\bpermutation[- ]importances?\b)"
    r"|(?P<importance>\bimportances?\b)",
    re.IGNORECASE,
)
# Model and display name of each explanation value.
_EXPLANATION_MODELS = {
    "coefficient": "Linear Regression",
    "importance": "Random Forest",
    "permutation": "Random Forest",
}
# An explanation value: it has a decimal point or a percent sign, and it may
# have an explicit sign.
_EXPLANATION_NUMBER_RE = re.compile(
    r"(?<![\w.])([+-]?\d+\.\d+|[+-]?\d+(?=\s*%))(\s*%)?(?![\w])"
)
# Unicode minus, en dash, and non-breaking hyphen used as a minus sign.
_MINUS_RE = re.compile(r"[\u2212\u2013\u2011](?=\d)")
# A bullet or numbered list item, e.g., `- `, `• `, `1. `, or `1) `.
_LIST_ITEM_RE = re.compile(r"\s*(?:[-\u2022]|\d+[.)])\s")


@dataclasses.dataclass
class MetricCheck:
    """
    Result of checking one expected value.

    :param metric: name of the checked value, e.g., `rows` or
        `Random Forest MAE`
    :param expected: value returned by the function
    :param reported: values the answer reports for this metric
    :param status: `verified` (all reported values match), `mismatch` (a
        reported value differs), `magnitude_only` (an unsigned coefficient
        matches in magnitude, but its sign was not checked), or
        `not_reported`
    """

    metric: str
    expected: float
    reported: list[str] = dataclasses.field(default_factory=list)
    status: str = "not_reported"


@dataclasses.dataclass
class MetricCheckReport:
    """
    Result of checking an answer.

    :param checks: one check per expected value
    :param issues: reported values that contradict the function results or
        have no supporting function result
    """

    checks: list[MetricCheck]
    issues: list[str]

    @property
    def ok(self) -> bool:
        """Return True if no reported value contradicts the results."""
        return not self.issues and all(
            check.status != "mismatch" for check in self.checks
        )

    def format(self) -> str:
        """Return a human-readable summary of the check."""
        if not self.checks and not self.issues:
            return "No labeled metrics to check."
        lines = []
        for check in self.checks:
            reported = ", ".join(check.reported) if check.reported else "-"
            lines.append(
                f"{check.status:12s} {check.metric}: expected"
                f" {check.expected:g}, reported {reported}"
            )
        lines.extend(f"issue        {issue}" for issue in self.issues)
        return "\n".join(lines)


def _matches(reported: str, is_percent: bool, expected: float) -> bool:
    """Return True if `reported` equals `expected` up to its rounding."""
    value = float(reported.replace(",", ""))
    decimals = len(reported.split(".")[1]) if "." in reported else 0
    if is_percent:
        value /= 100
        decimals += 2
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    return abs(value - expected) <= tolerance


def _latest_result(trace: housing_trace.ExecutionTrace, function: str):
    """Return the parsed result of the last successful call of a function."""
    for record in reversed(trace.records):
        if record.function == function and record.status == "ok":
            try:
                return json.loads(record.result)
            except (json.JSONDecodeError, TypeError):
                return None
    return None


def _model_patterns(models: list[str]) -> dict[str, re.Pattern]:
    patterns = {}
    for model in models:
        initials = "".join(word[0] for word in model.split())
        patterns[model] = re.compile(
            rf"{re.escape(model)}|\b{re.escape(initials)}\b", re.IGNORECASE
        )
    return patterns


def _mentioned_models(text: str, patterns: dict[str, re.Pattern]) -> list[str]:
    return [model for model, pattern in patterns.items() if pattern.search(text)]


def _segments(text: str) -> list[str]:
    """Split non-table text into lines and sentences."""
    segments = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            continue
        segments.extend(
            part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if part
        )
    return segments


def _tables(text: str):
    """Yield (header, body rows) for each markdown table, as lists of cells."""
    # Group consecutive table lines into separate tables.
    tables: list[list[list[str]]] = []
    previous_was_table = False
    for line in text.splitlines():
        is_table = line.strip().startswith("|")
        if is_table:
            if not previous_was_table:
                tables.append([])
            tables[-1].append(
                [cell.strip() for cell in line.strip().strip("|").split("|")]
            )
        previous_was_table = is_table
    for table in tables:
        rows = [
            cells for cells in table
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c)
        ]
        if len(rows) >= 2:
            yield rows[0], rows[1:]


def _table_values(text: str, patterns: dict[str, re.Pattern]):
    """
    Yield (model, metric, number, is_percent) from markdown tables.

    Supports tables with models as rows and metrics as columns, and tables
    with metrics as rows and models as columns.
    """
    for header, body in _tables(text):
        # Columns and rows about cross-validation or repeated splits are
        # skipped: they are not test scores from compare_models.
        header_metrics = [
            None if _EVALUATION_CONTEXT_RE.search(cell) else _metric_of(cell)
            for cell in header
        ]
        header_models = [
            (_mentioned_models(cell, patterns) or [None])[0] for cell in header
        ]
        for cells in body:
            if _EVALUATION_CONTEXT_RE.search(cells[0]):
                continue
            row_models = _mentioned_models(cells[0], patterns)
            row_metric = _metric_of(cells[0])
            for index, cell in enumerate(cells[1:], start=1):
                match = _NUMBER_RE.search(cell)
                if match is None or index >= len(header):
                    continue
                number, is_percent = match.group(1), bool(match.group(2))
                if header_metrics[index] and len(row_models) == 1:
                    yield row_models[0], header_metrics[index], number, is_percent
                elif row_metric and header_models[index]:
                    yield header_models[index], row_metric, number, is_percent


def _metric_of(text: str) -> str | None:
    match = _METRIC_RE.search(text)
    return match.lastgroup if match else None


def _text_values(text: str, patterns: dict[str, re.Pattern]):
    """Yield (model or None, metric, number, is_percent) from sentences."""
    for segment in _segments(text):
        labels = list(_METRIC_RE.finditer(segment))
        if not labels:
            continue
        if _EVALUATION_CONTEXT_RE.search(segment):
            # Cross-validation and split-stability scores are not test
            # scores from compare_models.
            continue
        models = _mentioned_models(segment, patterns)
        model = models[0] if len(models) == 1 else None
        explanation_ends = [m.end() for m in _EXPLANATION_RE.finditer(segment)]
        owners = _ModelOwners(segment, models, patterns)
        for number in _NUMBER_RE.finditer(segment):
            preceding = [m for m in labels if m.end() <= number.start()]
            if not preceding:
                continue
            label = preceding[-1]
            if number.start() - label.end() > _MAX_LABEL_DISTANCE:
                continue
            # Skip values that belong to a closer explanation label.
            if any(
                label.end() < end <= number.start() for end in explanation_ends
            ):
                continue
            owner = model if len(models) < 2 else owners.owner(number)
            yield owner, label.lastgroup, number.group(1), bool(number.group(2))


class _ModelOwners:
    """
    Attribute the values in a sentence that names several models.

    A value belongs to:
    - the only model named between the previous value and this one, as in
      "Linear Regression has RMSE 7.3148 and Random Forest has RMSE 5.6705"
    - else, after a comparison word such as "vs" or "than", the model other
      than the previous value's model, as in "MAE (3.9652 vs 5.3054)"
    - else, the model of the last value attributed by name, as in "Random
      Forest has an RMSE of 5.6705 and R² of 0.8083"
    - else, no model: the value is checked against the values of all models

    A value stays unattributed when both models are named between two values
    (e.g., "Linear Regression and Random Forest have RMSE 7.3148 and 5.6705"),
    or when the sentence says "respectively".
    """

    def __init__(
        self, segment: str, models: list[str], patterns: dict[str, re.Pattern]
    ) -> None:
        self._segment = segment
        self._models = models
        self._mentions = [
            (match.start(), match.end(), model)
            for model in models
            for match in patterns[model].finditer(segment)
        ]
        self._respectively = bool(
            re.search(r"\brespectively\b", segment, re.IGNORECASE)
        )
        self._previous_end = 0
        self._previous: str | None = None
        self._last_named: str | None = None

    def owner(self, number: re.Match) -> str | None:
        """Return the model of `number`, or None if it is ambiguous."""
        if self._respectively:
            return None
        start = number.start()
        named = {
            model for begin, end, model in self._mentions
            if begin >= self._previous_end and end <= start
        }
        if len(named) == 1:
            owner = self._last_named = named.pop()
        elif named:
            owner = self._last_named = None
        elif (
            self._previous is not None
            and len(self._models) == 2
            and _COMPARISON_RE.search(self._segment, self._previous_end, start)
        ):
            owner = next(m for m in self._models if m != self._previous)
        else:
            owner = self._last_named
        self._previous_end = number.end()
        self._previous = owner
        return owner


def _feature_pattern(feature: str) -> re.Pattern:
    """
    Return a pattern for a feature's full name, description, or code.

    E.g., `X3 distance to the nearest MRT station` is also found as
    `distance to the nearest MRT station`, `distance to nearest MRT station`,
    or `X3`. Codes match whole words only, so `X1` does not match `X10`.
    """
    code, _, description = feature.partition(" ")
    alternatives = [re.escape(feature)]
    if re.fullmatch(r"X\d+", code):
        alternatives.append(rf"\b{re.escape(code)}\b")
    if description:
        # Make "the" optional and allow any whitespace between words.
        words = [
            r"(?:the\s+)?" if word.lower() == "the" else re.escape(word) + r"\s+"
            for word in description.split()
        ]
        alternatives.append("".join(words).removesuffix(r"\s+"))
    return re.compile("|".join(alternatives), re.IGNORECASE)


def _nearest_feature(
    text: str, position: tuple[int, int], patterns: dict[str, re.Pattern]
) -> str | None:
    """
    Return the feature that a value in `text` belongs to, if any.

    This is the closest feature mentioned before the value, as in "X3 has an
    importance of 0.5663", or else the closest one after it, as in "an
    importance of 0.5663 for X3".
    """
    start, end = position
    before, after = [], []
    for feature, pattern in patterns.items():
        for match in pattern.finditer(text):
            if match.end() <= start:
                before.append((start - match.end(), feature))
            elif match.start() >= end:
                after.append((match.start() - end, feature))
    for candidates in (before, after):
        if candidates:
            return min(candidates)[1]
    return None


def _explanation_values(text: str, patterns: dict[str, re.Pattern]):
    """
    Yield (kind, feature or None, number, is_percent) for explanation values.

    In sentences, only the first value within `_MAX_LABEL_DISTANCE`
    characters after a coefficient or importance label is read, so that
    units and other numbers are not mistaken for values. In tables, columns
    whose header names a coefficient or importance are read, except unit
    columns. In list items under a heading that names one kind, the first
    value is read if the item names a feature.
    """
    text = _MINUS_RE.sub("-", text)
    for header, body in _tables(text):
        kinds = [
            None if "unit" in cell.lower() or not _EXPLANATION_RE.search(cell)
            else _EXPLANATION_RE.search(cell).lastgroup
            for cell in header
        ]
        for cells in body:
            row = " | ".join(cells)
            features = {f for f, p in patterns.items() if p.search(row)}
            feature = features.pop() if len(features) == 1 else None
            for index, cell in enumerate(cells):
                if index >= len(kinds) or kinds[index] is None:
                    continue
                match = _EXPLANATION_NUMBER_RE.search(cell)
                if match:
                    number, is_percent = match.group(1), bool(match.group(2))
                    yield kinds[index], feature, number, is_percent
    # List items under a heading that names one explanation kind.
    section = None
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("|"):
            continue
        kinds = {m.lastgroup for m in _EXPLANATION_RE.finditer(line)}
        if not _LIST_ITEM_RE.match(line):
            # Any other line starts a new section or ends the current one.
            section = kinds.pop() if len(kinds) == 1 else None
            continue
        if section is None or kinds:
            # Items with their own label are read sentence by sentence below.
            continue
        number = _EXPLANATION_NUMBER_RE.search(line)
        if number is None:
            continue
        feature = _nearest_feature(line, number.span(), patterns)
        if feature is not None:
            is_percent = bool(number.group(2))
            yield section, feature, number.group(1), is_percent
    for segment in _segments(text):
        metric_ends = [m.end() for m in _METRIC_RE.finditer(segment)]
        for label in _EXPLANATION_RE.finditer(segment):
            number = _EXPLANATION_NUMBER_RE.search(segment, label.end())
            if number is None:
                continue
            if number.start() - label.end() > _MAX_LABEL_DISTANCE:
                continue
            # Skip values that belong to a closer metric label.
            if any(label.end() < end <= number.start() for end in metric_ends):
                continue
            feature = _nearest_feature(segment, number.span(), patterns)
            is_percent = bool(number.group(2))
            yield label.lastgroup, feature, number.group(1), is_percent


def _explanation_status(
    kind: str, number: str, is_percent: bool, expected: float
) -> str:
    """Return `verified`, `magnitude_only`, or `mismatch` for one value."""
    if kind == "coefficient" and number[0] not in "+-":
        if _matches(number, is_percent, abs(expected)):
            return "magnitude_only" if expected < 0 else "verified"
        return "mismatch"
    return "verified" if _matches(number, is_percent, expected) else "mismatch"


def _check_explanations(
    text: str, explanation: object
) -> tuple[list[MetricCheck], list[str]]:
    """
    Check the coefficients and importances reported in an answer.

    :param text: answer without markdown emphasis
    :param explanation: parsed `explain_models` result, or None
    :return: one check per reported feature value, and the issues
    """
    expected: dict[tuple[str, str], float] = {}
    if isinstance(explanation, dict):
        for entry in explanation.get("linear_regression", {}).get(
            "coefficients", []
        ):
            expected["coefficient", entry["feature"]] = entry["coefficient"]
        for entry in explanation.get("random_forest", {}).get(
            "feature_importances", []
        ):
            expected["importance", entry["feature"]] = entry["importance"]
        for entry in explanation.get("random_forest", {}).get(
            "permutation_importances", []
        ):
            expected["permutation", entry["feature"]] = entry[
                "mean_r2_decrease"
            ]
    patterns = {feature: _feature_pattern(feature) for _, feature in expected}
    checks: dict[tuple[str, str], MetricCheck] = {}
    statuses: dict[tuple[str, str], list[str]] = {}
    issues = []
    for kind, feature, number, is_percent in _explanation_values(text, patterns):
        label = f"{number}{'%' if is_percent else ''}"
        candidates = {
            key: value for key, value in expected.items()
            if key[0] == kind and (feature is None or key[1] == feature)
        }
        if not candidates:
            issues.append(
                f"{kind.capitalize()} {label} is reported, but no"
                f" {EXPLAIN_FUNCTION} result supports it"
            )
        elif feature is None:
            # Without a feature, only flag values that match no feature.
            statuses_any = [
                _explanation_status(kind, number, is_percent, value)
                for value in candidates.values()
            ]
            if all(status == "mismatch" for status in statuses_any):
                issues.append(
                    f"{kind.capitalize()} {label} matches no feature's {kind}"
                )
        else:
            key = (kind, feature)
            if key not in checks:
                checks[key] = MetricCheck(
                    metric=f"{_EXPLANATION_MODELS[kind]} {kind}: {feature}",
                    expected=float(expected[key]),
                )
                statuses[key] = []
            checks[key].reported.append(label)
            statuses[key].append(
                _explanation_status(kind, number, is_percent, expected[key])
            )
    for key, check in checks.items():
        if "mismatch" in statuses[key]:
            check.status = "mismatch"
        elif "verified" in statuses[key]:
            check.status = "verified"
        else:
            check.status = "magnitude_only"
    return list(checks.values()), issues


def _find_counts(text: str, patterns: tuple[str, ...]) -> list[str]:
    values = []
    for pattern in patterns:
        values.extend(re.findall(pattern, text, re.IGNORECASE))
    return values


def _find_dataset_rows(text: str) -> list[str]:
    """
    Return the reported dataset sizes, skipping sizes of subsets.

    A row count is skipped when a subset word (e.g., "test", "training",
    "fold") appears earlier in the same clause, or right after the count
    ("83 rows in the test set", "83 rows for testing"). Other counts are
    checked, so a wrong dataset size in another clause of the same sentence
    is still found.
    """
    values = []
    for pattern in _ROWS_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            clause_start = 0
            for end in _CLAUSE_END_RE.finditer(text, 0, match.start()):
                clause_start = end.end()
            if _SUBSET_RE.search(text, clause_start, match.start()):
                continue
            if _SUBSET_AFTER_RE.match(text, match.end()):
                continue
            values.append(match.group(1))
    return values


def _check_count(name: str, expected: float, reported: list[str]) -> MetricCheck:
    check = MetricCheck(metric=name, expected=expected, reported=reported)
    if reported:
        check.status = (
            "verified"
            if all(_matches(value, False, expected) for value in reported)
            else "mismatch"
        )
    return check


def check_reported_metrics(
    answer: str, trace: housing_trace.ExecutionTrace
) -> MetricCheckReport:
    """
    Compare the labeled metrics in an answer with the function results.

    :param answer: final answer of the agent
    :param trace: execution trace of the run that produced the answer
    :return: one check per expected dataset fact and model metric, one
        check per reported explanation value, plus issues for reported
        values that contradict the results or have no supporting result
    """
    # Remove markdown emphasis so that `**414 rows**` reads as `414 rows`.
    text = re.sub(r"[*_`]", "", answer)
    checks: list[MetricCheck] = []
    issues: list[str] = []
    summary = _latest_result(trace, DATASET_FUNCTION)
    if isinstance(summary, dict):
        if "rows" in summary:
            checks.append(_check_count(
                "rows", summary["rows"], _find_dataset_rows(text)))
        if isinstance(summary.get("features"), list):
            checks.append(_check_count(
                "features", len(summary["features"]),
                _find_counts(text, _FEATURES_PATTERNS)))
        if "missing_values" in summary:
            missing = _find_counts(text, _MISSING_PATTERNS)
            if _NO_MISSING_RE.search(text):
                missing.append("0")
            checks.append(_check_count(
                "missing_values", summary["missing_values"], missing))
    scores = _latest_result(trace, MODELS_FUNCTION)
    if not isinstance(scores, dict):
        scores = {}
    patterns = _model_patterns(list(scores))
    model_checks = {
        (model, metric): MetricCheck(
            metric=f"{model} {METRIC_DISPLAY[metric]}",
            expected=float(values[metric]),
        )
        for model, values in scores.items()
        for metric in METRICS
        if metric in values
    }
    found = list(_table_values(text, patterns)) + list(_text_values(text, patterns))
    for model, metric, number, is_percent in found:
        label = f"{number}{'%' if is_percent else ''}"
        candidates = {
            key: check for key, check in model_checks.items()
            if key[1] == metric and (model is None or key[0] == model)
        }
        if not candidates:
            issues.append(
                f"{METRIC_DISPLAY[metric]} {label} is reported, but no"
                f" {MODELS_FUNCTION} result supports it"
            )
            continue
        matching = [
            check for check in candidates.values()
            if _matches(number, is_percent, check.expected)
        ]
        if matching:
            for check in matching:
                check.reported.append(label)
                if check.status == "not_reported":
                    check.status = "verified"
        elif model is not None:
            check = candidates[(model, metric)]
            check.reported.append(label)
            check.status = "mismatch"
        else:
            issues.append(
                f"{METRIC_DISPLAY[metric]} {label} matches no model's"
                f" {METRIC_DISPLAY[metric]}"
            )
    checks.extend(model_checks.values())
    explanation_checks, explanation_issues = _check_explanations(
        text, _latest_result(trace, EXPLAIN_FUNCTION)
    )
    checks.extend(explanation_checks)
    issues.extend(explanation_issues)
    return MetricCheckReport(checks=checks, issues=issues)
