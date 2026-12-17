"""
Leave-one-position-out surrogate for the repair gain `G`, in numpy only.

The loader joins the frozen M2 feature and label files on `decision_id`, keeps
only the schema's allowlisted features and refuses to open any file whose name
contains `NOT_FEATURES`. Models: ridge regression with alpha chosen by an inner
leave-one-position-out, a depth-2 regression tree, and three baselines (predict
0, predict the training mean, a least-squares line in `step_before`). Metrics:
Spearman correlation with average ranks for ties, mean absolute error, and a
percentile bootstrap that resamples whole runs.

Import as:

import m4_runtime.surrogate as m4surr
"""

import csv
import dataclasses
import json
import logging
import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_LOG = logging.getLogger(__name__)

# Marker in the names of oracle and audit files that must never be inputs.
FORBIDDEN_MARK = "NOT_FEATURES"
SCHEMA_FILE = "m4_dataset_schema.json"
FEATURE_FILE = "m4_predecision_features.csv"
LABEL_COLUMN = "repair_gain"
# Numerical tolerance for split gains and for ties between alphas.
_TOL = 1e-12

# A fitted model: its fold-level description and a prediction function.
FitPredict = Callable[
    [np.ndarray, np.ndarray, List[str], np.ndarray],
    Tuple[np.ndarray, Dict[str, Any]],
]


# #############################################################################
# Data loading
# #############################################################################


def guarded_path(path: pathlib.Path) -> pathlib.Path:
    """
    Return `path` unchanged, refusing any file marked as not a feature.

    :param path: file the caller is about to open
    :return: the same path
    :raises PermissionError: if the file name contains `NOT_FEATURES`
    """
    if FORBIDDEN_MARK in path.name:
        raise PermissionError(f"Refusing to open oracle or audit file '{path}'")
    return path


def read_csv(path: pathlib.Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Read a CSV file through the guard.

    :param path: CSV file
    :return: header and rows
    """
    with guarded_path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    return header, rows


@dataclasses.dataclass(frozen=True)
class Dataset:
    """
    Decisions with features, labels and grouping metadata, in a fixed order.
    """

    decision_ids: List[str]
    task_ids: List[str]
    run_ids: List[str]
    trials: List[int]
    steps: List[int]
    feature_names: List[str]
    X: np.ndarray
    y: np.ndarray
    keep_wins: np.ndarray
    keep_n: np.ndarray
    redecide_wins: np.ndarray
    redecide_n: np.ndarray
    holm_p: np.ndarray

    def resolved(self) -> np.ndarray:
        """
        Return the mask of decisions with a Holm-resolved harmful reply.

        :return: boolean mask, `holm_p < 0.05` and `G > 0`
        """
        mask = (self.holm_p < 0.05) & (self.y > 0)
        return mask

    def informative(self) -> np.ndarray:
        """
        Return the mask of decisions that are not at the floor or ceiling.

        :return: boolean mask; floor is 0 wins in both arms, ceiling is all wins
            in both arms
        """
        floor = (self.keep_wins == 0) & (self.redecide_wins == 0)
        ceiling = (self.keep_wins == self.keep_n) & (
            self.redecide_wins == self.redecide_n
        )
        mask = ~(floor | ceiling)
        return mask

    def with_features(
        self, names: Sequence[str], columns: np.ndarray
    ) -> "Dataset":
        """
        Return a copy with extra feature columns appended.

        :param names: names of the new columns
        :param columns: array of shape (rows, len(names)), in this dataset's
            row order
        :return: new dataset
        """
        if columns.shape != (len(self.decision_ids), len(names)):
            raise ValueError(f"Bad shape {columns.shape} for {list(names)}")
        clash = set(names) & set(self.feature_names)
        if clash:
            raise ValueError(f"Duplicate feature names {sorted(clash)}")
        out = dataclasses.replace(
            self,
            feature_names=self.feature_names + list(names),
            X=np.hstack([self.X, columns.astype(float)]),
        )
        return out


def load_dataset(m2_direct: pathlib.Path) -> Dataset:
    """
    Load and join the frozen M2 surrogate dataset, allowlisted features only.

    :param m2_direct: folder `milestone2/experiments/m2_direct_v2`
    :return: dataset in the feature file's row order
    """
    schema = json.loads(guarded_path(m2_direct / SCHEMA_FILE).read_text())
    allow = list(schema["feature_allowlist"])
    meta = list(schema["metadata_columns"])
    key = schema["join_key"]
    excluded = {schema["excluded_file"], schema["additional_excluded_file"]}
    if FEATURE_FILE in excluded or schema["label_file"] in excluded:
        raise ValueError("The schema excludes a file the loader reads")
    # Features: exactly the metadata columns plus the allowlist.
    header, feature_rows = read_csv(m2_direct / FEATURE_FILE)
    if sorted(header) != sorted(meta + allow):
        raise ValueError(f"Unexpected feature columns {sorted(header)}")
    if LABEL_COLUMN in allow:
        raise ValueError("The label is in the feature allowlist")
    _, label_rows = read_csv(m2_direct / schema["label_file"])
    labels = {row[key]: row for row in label_rows}
    ids = [row[key] for row in feature_rows]
    if len(set(ids)) != len(ids) or set(ids) != set(labels):
        raise ValueError("Feature and label files do not join one-to-one")
    if len(ids) != schema["rows"]:
        raise ValueError(f"Expected {schema['rows']} rows, got {len(ids)}")
    # Metadata must agree between the two files.
    for row in feature_rows:
        lab = labels[row[key]]
        for col_f, col_l in (
            ("task_id", "task_id"),
            ("trial", "trial"),
            ("step", "step"),
            ("source_run_id", "source_run_id"),
        ):
            if row[col_f] != lab[col_l]:
                raise ValueError(f"Metadata '{col_f}' differs for {row[key]}")
    task_ids = [row["task_id"] for row in feature_rows]
    run_ids = [row["source_run_id"] for row in feature_rows]
    if len(set(task_ids)) != schema["task_groups"]:
        raise ValueError("Unexpected number of starting positions")
    if len(set(run_ids)) != schema["source_failed_runs"]:
        raise ValueError("Unexpected number of failed runs")
    X = np.array(
        [[float(row[name]) for name in allow] for row in feature_rows]
    )

    def _label(col: str, cast: Callable[[str], Any]) -> np.ndarray:
        return np.array([cast(labels[i][col]) for i in ids])

    dataset = Dataset(
        decision_ids=ids,
        task_ids=task_ids,
        run_ids=run_ids,
        trials=[int(row["trial"]) for row in feature_rows],
        steps=[int(row["step"]) for row in feature_rows],
        feature_names=allow,
        X=X,
        y=_label(LABEL_COLUMN, float),
        keep_wins=_label("keep_wins", int),
        keep_n=_label("keep_n", int),
        redecide_wins=_label("redecide_wins", int),
        redecide_n=_label("redecide_n", int),
        holm_p=_label("holm_p", float),
    )
    _LOG.debug("Loaded %s decisions, %s features", len(ids), len(allow))
    return dataset


# #############################################################################
# Ridge regression
# #############################################################################


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Dict[str, Any]:
    """
    Fit ridge regression on standardized features with an unpenalized intercept.

    Columns with zero variance in `X` are dropped. Standardization uses the
    mean and population standard deviation of `X`.

    :param X: training features, shape (n, p)
    :param y: training labels, shape (n,)
    :param alpha: L2 penalty on the standardized coefficients
    :return: model with `mean`, `scale`, `keep`, `coef`, `intercept`
    """
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    keep = scale > _TOL
    Z = (X[:, keep] - mean[keep]) / scale[keep]
    intercept = float(y.mean())
    k = int(keep.sum())
    if k == 0:
        coef = np.zeros(0)
    else:
        coef = np.linalg.solve(
            Z.T @ Z + alpha * np.eye(k), Z.T @ (y - intercept)
        )
    model = {
        "mean": mean,
        "scale": scale,
        "keep": keep,
        "coef": coef,
        "intercept": intercept,
    }
    return model


def predict_ridge(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """
    Predict with a model from `fit_ridge()`.

    :param model: fitted model
    :param X: features, shape (m, p)
    :return: predictions, shape (m,)
    """
    keep = model["keep"]
    Z = (X[:, keep] - model["mean"][keep]) / model["scale"][keep]
    pred = model["intercept"] + Z @ model["coef"]
    return pred


def select_alpha(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    alphas: Sequence[float],
) -> Tuple[float, Dict[str, float]]:
    """
    Choose alpha by leave-one-group-out mean squared error.

    Each candidate is scored by the MSE pooled over all held-out rows. Ties
    within 1e-12 go to the larger alpha (more shrinkage).

    :param X: training features
    :param y: training labels
    :param groups: group of each row; one fold per group
    :param alphas: candidate penalties
    :return: chosen alpha and the inner MSE of each candidate
    """
    groups = list(groups)
    pred = {alpha: np.zeros(len(y)) for alpha in alphas}
    for group in sorted(set(groups)):
        test = np.array([g == group for g in groups])
        for alpha in alphas:
            model = fit_ridge(X[~test], y[~test], alpha)
            pred[alpha][test] = predict_ridge(model, X[test])
    mse = {alpha: float(np.mean((pred[alpha] - y) ** 2)) for alpha in alphas}
    # Scan from the largest alpha; a smaller one wins only if strictly better.
    best = max(alphas)
    for alpha in sorted(alphas, reverse=True):
        if mse[alpha] < mse[best] - _TOL:
            best = alpha
    scores = {repr(float(alpha)): mse[alpha] for alpha in alphas}
    return float(best), scores


# #############################################################################
# Regression tree
# #############################################################################


def _best_split(
    X: np.ndarray, y: np.ndarray, min_leaf: int
) -> Optional[Tuple[int, float, float]]:
    """
    Find the split that most reduces the sum of squared errors.

    Thresholds are midpoints between consecutive distinct values. Ties go to
    the first feature, then the lowest threshold.

    :param X: node features
    :param y: node labels
    :param min_leaf: minimum rows on each side
    :return: feature index, threshold and SSE reduction, or None
    """
    n = len(y)
    base = float(np.sum((y - y.mean()) ** 2))
    best: Optional[Tuple[int, float, float]] = None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        csum, csq = np.cumsum(ys), np.cumsum(ys**2)
        for i in range(min_leaf, n - min_leaf + 1):
            if xs[i - 1] == xs[i]:
                continue
            left = csq[i - 1] - csum[i - 1] ** 2 / i
            right = (csq[-1] - csq[i - 1]) - (csum[-1] - csum[i - 1]) ** 2 / (
                n - i
            )
            gain = base - float(left + right)
            if gain > _TOL and (best is None or gain > best[2] + _TOL):
                best = (j, float((xs[i - 1] + xs[i]) / 2), gain)
    return best


def fit_tree(
    X: np.ndarray, y: np.ndarray, *, max_depth: int, min_leaf: int
) -> Dict[str, Any]:
    """
    Fit a regression tree that splits on the largest SSE reduction.

    :param X: training features
    :param y: training labels
    :param max_depth: maximum depth; 0 gives a single leaf
    :param min_leaf: minimum rows in each leaf
    :return: nested node dicts with `value`, `n` and, for splits, `feature`,
        `threshold`, `left` (feature <= threshold), `right`
    """
    node: Dict[str, Any] = {"value": float(y.mean()), "n": int(len(y))}
    if max_depth > 0 and len(y) >= 2 * min_leaf:
        split = _best_split(X, y, min_leaf)
        if split is not None:
            j, threshold, _ = split
            left = X[:, j] <= threshold
            node["feature"] = j
            node["threshold"] = threshold
            node["left"] = fit_tree(
                X[left], y[left], max_depth=max_depth - 1, min_leaf=min_leaf
            )
            node["right"] = fit_tree(
                X[~left], y[~left], max_depth=max_depth - 1, min_leaf=min_leaf
            )
    return node


def predict_tree(node: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """
    Predict with a tree from `fit_tree()`.

    :param node: root node
    :param X: features
    :return: predictions
    """
    pred = np.empty(len(X))
    for r, row in enumerate(X):
        cur = node
        while "feature" in cur:
            go_left = row[cur["feature"]] <= cur["threshold"]
            cur = cur["left"] if go_left else cur["right"]
        pred[r] = cur["value"]
    return pred


def describe_tree(node: Dict[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """
    Replace feature indices with names, for the report.

    :param node: root node
    :param names: feature names by column
    :return: tree with `feature` as a name and rounded numbers
    """
    out: Dict[str, Any] = {"value": round(node["value"], 6), "n": node["n"]}
    if "feature" in node:
        out["feature"] = names[node["feature"]]
        out["threshold"] = round(node["threshold"], 6)
        out["left"] = describe_tree(node["left"], names)
        out["right"] = describe_tree(node["right"], names)
    return out


# #############################################################################
# Models and leave-one-position-out
# #############################################################################


def zero_model(
    X: np.ndarray, y: np.ndarray, groups: List[str], X_test: np.ndarray
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Predict 0 for every decision.
    """
    _ = X, y, groups
    return np.zeros(len(X_test)), {}


def mean_model(
    X: np.ndarray, y: np.ndarray, groups: List[str], X_test: np.ndarray
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Predict the training mean for every decision.
    """
    _ = X, groups
    mean = float(y.mean())
    return np.full(len(X_test), mean), {"mean": round(mean, 6)}


def make_line_model(column: int) -> FitPredict:
    """
    Build a least-squares line in one feature, for the `step_before` baseline.

    :param column: index of the feature
    :return: fit-and-predict function
    """

    def _line(
        X: np.ndarray, y: np.ndarray, groups: List[str], X_test: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        _ = groups
        x = X[:, column]
        dx, dy = x - x.mean(), y - y.mean()
        if float(x.std()) <= _TOL:
            slope = 0.0
        else:
            slope = float(np.sum(dx * dy) / np.sum(dx**2))
        intercept = float(y.mean() - slope * x.mean())
        pred = intercept + slope * X_test[:, column]
        info = {"intercept": round(intercept, 6), "slope": round(slope, 6)}
        return pred, info

    return _line


def make_ridge_model(alphas: Sequence[float]) -> FitPredict:
    """
    Build ridge regression with alpha chosen by inner leave-one-group-out.

    :param alphas: candidate penalties
    :return: fit-and-predict function
    """

    def _ridge(
        X: np.ndarray, y: np.ndarray, groups: List[str], X_test: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        alpha, inner = select_alpha(X, y, groups, alphas)
        model = fit_ridge(X, y, alpha)
        info = {
            "alpha": alpha,
            "inner_mse": {k: round(v, 6) for k, v in inner.items()},
            "kept_columns": [int(i) for i in np.flatnonzero(model["keep"])],
            "standardized_coef": [round(float(c), 6) for c in model["coef"]],
            "intercept": round(model["intercept"], 6),
        }
        return predict_ridge(model, X_test), info

    return _ridge


def make_tree_model(*, max_depth: int, min_leaf: int) -> FitPredict:
    """
    Build a regression tree model.

    :param max_depth: maximum depth
    :param min_leaf: minimum rows in each leaf
    :return: fit-and-predict function
    """

    def _tree(
        X: np.ndarray, y: np.ndarray, groups: List[str], X_test: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        _ = groups
        tree = fit_tree(X, y, max_depth=max_depth, min_leaf=min_leaf)
        return predict_tree(tree, X_test), {"tree": tree}

    return _tree


def lopo_predict(
    dataset: Dataset, X: np.ndarray, fit_predict: FitPredict
) -> Tuple[np.ndarray, Dict[str, Dict[str, Any]]]:
    """
    Predict every decision from a model trained on the other positions.

    :param dataset: decisions with `task_ids` and `y`
    :param X: feature matrix to use, rows in the dataset's order
    :param fit_predict: model
    :return: held-out predictions and the fold information by held-out position
    """
    pred = np.full(len(dataset.y), np.nan)
    folds: Dict[str, Dict[str, Any]] = {}
    tasks = np.array(dataset.task_ids)
    for task in sorted(set(dataset.task_ids)):
        test = tasks == task
        train_groups = [t for t in dataset.task_ids if t != task]
        pred[test], folds[task] = fit_predict(
            X[~test], dataset.y[~test], train_groups, X[test]
        )
    if np.isnan(pred).any():
        raise RuntimeError("A decision has no held-out prediction")
    return pred, folds


# #############################################################################
# Metrics
# #############################################################################


def average_ranks(x: np.ndarray) -> np.ndarray:
    """
    Rank values from 1 (smallest), giving ties their average rank.

    E.g., `[5, 1, 5, 2]` -> `[3.5, 1, 3.5, 2]`.

    :param x: values
    :return: ranks
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """
    Compute the Spearman correlation with average ranks for ties.

    :param x: first values
    :param y: second values
    :return: correlation, or None if either input is constant
    """
    rx, ry = average_ranks(x), average_ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx**2) * np.sum(ry**2)))
    if denom <= _TOL:
        return None
    return float(np.sum(rx * ry) / denom)


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    """
    Compute the mean absolute error.

    :param pred: predictions
    :param y: labels
    :return: mean of `|pred - y|`
    """
    return float(np.mean(np.abs(pred - y)))


def descending_ranks(x: np.ndarray) -> np.ndarray:
    """
    Rank values from 1 (largest), giving ties their average rank.

    :param x: values
    :return: ranks
    """
    return average_ranks(-np.asarray(x, dtype=float))


def cluster_draws(
    clusters: Sequence[str], *, n_boot: int, seed: int
) -> List[np.ndarray]:
    """
    Draw bootstrap resamples of whole clusters, as row indices.

    Each resample draws as many clusters as there are, with replacement, and
    keeps every row of each drawn cluster.

    :param clusters: cluster of each row
    :param n_boot: number of resamples
    :param seed: seed of `numpy.random.default_rng`
    :return: one index array per resample
    """
    names = sorted(set(clusters))
    rows = {
        c: np.array([i for i, x in enumerate(clusters) if x == c]) for c in names
    }
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), size=(n_boot, len(names)))
    draws = [np.concatenate([rows[names[k]] for k in pick]) for pick in picks]
    return draws


def percentile_interval(
    stat: Callable[[np.ndarray], Optional[float]],
    draws: Sequence[np.ndarray],
    *,
    level: float,
) -> Dict[str, Any]:
    """
    Compute a percentile bootstrap interval, skipping undefined resamples.

    :param stat: statistic of a row-index array; None when undefined
    :param draws: resamples from `cluster_draws()`
    :param level: coverage, e.g. 0.95
    :return: `low`, `high`, number of `valid` and `skipped` resamples
    """
    values = [v for v in (stat(idx) for idx in draws) if v is not None]
    out: Dict[str, Any] = {
        "valid": len(values),
        "skipped": len(draws) - len(values),
    }
    if values:
        tail = (1 - level) / 2
        low, high = np.quantile(np.array(values), [tail, 1 - tail])
        out["low"], out["high"] = float(low), float(high)
    else:
        out["low"] = out["high"] = None
    return out
