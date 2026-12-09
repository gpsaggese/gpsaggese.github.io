"""
Surrogate loader guards, models and metrics; synthetic data, no network.
"""

import pathlib
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.surrogate as m4surr  # noqa: E402

# Paths opened while `_OPENED` is not None; an audit hook cannot be removed.
_OPENED = {"paths": None}


def _audit(event: str, args: tuple) -> None:
    if event == "open" and _OPENED["paths"] is not None:
        _OPENED["paths"].append(str(args[0]))


sys.addaudithook(_audit)


# #############################################################################
# Loader
# #############################################################################


def test_loader_never_opens_not_features_files() -> None:
    _OPENED["paths"] = []
    data = m4surr.load_dataset(m4offl.M2_DIRECT)
    opened, _OPENED["paths"] = _OPENED["paths"], None
    assert opened, "the audit hook saw no file"
    assert not [p for p in opened if m4surr.FORBIDDEN_MARK in p]
    assert data.X.shape == (48, 28)
    assert data.feature_names[0] == "step_before"
    assert len(set(data.task_ids)) == 4 and len(set(data.run_ids)) == 7


def test_loader_resolved_and_informative_counts() -> None:
    data = m4surr.load_dataset(m4offl.M2_DIRECT)
    resolved = [d for d, r in zip(data.decision_ids, data.resolved()) if r]
    assert resolved == [
        "krk-m4-1_trial0_step003",
        "krk-m4-1_trial0_step005",
        "krk-m4-1_trial1_step001",
    ]
    assert int(data.informative().sum()) == 17


def test_guarded_path_refuses_not_features() -> None:
    bad = m4offl.M2_DIRECT / "decision_diagnostics_NOT_FEATURES.csv"
    with pytest.raises(PermissionError):
        m4surr.guarded_path(bad)


def test_loader_rejects_a_column_outside_the_allowlist(
    tmp_path: pathlib.Path,
) -> None:
    for name in ("m4_dataset_schema.json", "m4_primary_labels.csv"):
        shutil.copy(m4offl.M2_DIRECT / name, tmp_path / name)
    lines = (m4offl.M2_DIRECT / m4surr.FEATURE_FILE).read_text().splitlines()
    lines = [lines[0] + ",oracle_after_win"] + [x + ",1" for x in lines[1:]]
    (tmp_path / m4surr.FEATURE_FILE).write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Unexpected feature columns"):
        m4surr.load_dataset(tmp_path)


def test_with_features_appends_columns() -> None:
    data = m4surr.load_dataset(m4offl.M2_DIRECT)
    extra = np.arange(48).reshape(48, 1)
    out = data.with_features(["extra"], extra)
    assert out.X.shape == (48, 29) and out.feature_names[-1] == "extra"
    assert data.X.shape == (48, 28)
    with pytest.raises(ValueError):
        data.with_features(["step_before"], extra)


# #############################################################################
# Ridge and tree
# #############################################################################


def test_ridge_matches_closed_form() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    X[:, 2] = 5.0
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=30)
    model = m4surr.fit_ridge(X, y, 1.0)
    assert list(model["keep"]) == [True, True, False]
    Z = (X[:, :2] - X[:, :2].mean(0)) / X[:, :2].std(0)
    coef = np.linalg.solve(Z.T @ Z + np.eye(2), Z.T @ (y - y.mean()))
    np.testing.assert_allclose(model["coef"], coef)
    np.testing.assert_allclose(m4surr.predict_ridge(model, X), y.mean() + Z @ coef)


def test_ridge_large_alpha_predicts_the_mean() -> None:
    X = np.arange(10.0).reshape(10, 1)
    y = X[:, 0] * 3
    pred = m4surr.predict_ridge(m4surr.fit_ridge(X, y, 1e12), X)
    np.testing.assert_allclose(pred, y.mean(), atol=1e-6)


def test_ridge_with_only_constant_columns_predicts_the_mean() -> None:
    X = np.ones((5, 2))
    y = np.array([1.0, 2, 3, 4, 5])
    pred = m4surr.predict_ridge(m4surr.fit_ridge(X, y, 1.0), X)
    np.testing.assert_allclose(pred, 3.0)


def test_select_alpha_tie_goes_to_the_larger_alpha() -> None:
    X = np.arange(12.0).reshape(12, 1)
    y = np.full(12, 0.5)
    groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    alpha, scores = m4surr.select_alpha(X, y, groups, [0.1, 1.0, 10.0])
    assert alpha == 10.0 and len(scores) == 3


def test_select_alpha_prefers_small_alpha_on_a_clean_signal() -> None:
    X = np.arange(12.0).reshape(12, 1)
    y = X[:, 0] * 0.1
    groups = ["a", "b", "c"] * 4
    alpha, _ = m4surr.select_alpha(X, y, groups, [0.1, 1000.0])
    assert alpha == 0.1


def test_tree_finds_the_step_split_and_respects_min_leaf() -> None:
    X = np.array([[0, 9], [1, 9], [2, 9], [3, 9], [4, 9], [5, 9], [6, 9], [7, 9]], float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
    tree = m4surr.fit_tree(X, y, max_depth=2, min_leaf=4)
    assert tree["feature"] == 0 and tree["threshold"] == 3.5
    assert "feature" not in tree["left"] and "feature" not in tree["right"]
    np.testing.assert_allclose(m4surr.predict_tree(tree, X), y)
    stump = m4surr.fit_tree(X, y, max_depth=2, min_leaf=5)
    assert "feature" not in stump and stump["value"] == 0.5


def test_tree_names_features_in_the_description() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    tree = m4surr.fit_tree(X, np.array([0.0, 0, 1, 1]), max_depth=1, min_leaf=2)
    desc = m4surr.describe_tree(tree, ["step_before"])
    assert desc["feature"] == "step_before" and desc["threshold"] == 1.5


# #############################################################################
# Baselines and leave-one-position-out
# #############################################################################


def test_baselines() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 0.5, 0.0])
    pred, _ = m4surr.zero_model(X, y, [], X)
    assert list(pred) == [0, 0, 0]
    pred, info = m4surr.mean_model(X, y, [], X[:1])
    assert list(pred) == [0.5] and info["mean"] == 0.5
    pred, info = m4surr.make_line_model(0)(X, y, [], np.array([[4.0]]))
    np.testing.assert_allclose(pred, [-1.0])
    assert info["slope"] == -0.5


def test_lopo_never_trains_on_the_held_out_position() -> None:
    data = m4surr.load_dataset(m4offl.M2_DIRECT)
    seen = []

    def _spy(X, y, groups, X_test):
        seen.append(set(groups))
        return np.full(len(X_test), float(len(y))), {}

    pred, folds = m4surr.lopo_predict(data, data.X, _spy)
    assert sorted(folds) == sorted(set(data.task_ids))
    for held_out, groups in zip(sorted(folds), seen):
        assert held_out not in groups and len(groups) == 3
    tasks = np.array(data.task_ids)
    for task in folds:
        assert np.all(pred[tasks == task] == 48 - np.sum(tasks == task))


# #############################################################################
# Metrics
# #############################################################################


def test_ranks_and_spearman() -> None:
    assert list(m4surr.average_ranks(np.array([5, 1, 5, 2]))) == [3.5, 1, 3.5, 2]
    assert list(m4surr.descending_ranks(np.array([5, 1, 5, 2]))) == [1.5, 4, 1.5, 3]
    assert m4surr.spearman(np.array([1, 2, 3]), np.array([10, 20, 30])) == pytest.approx(1)
    assert m4surr.spearman(np.array([1, 2, 3]), np.array([3, 2, 1])) == pytest.approx(-1)
    assert m4surr.spearman(np.zeros(3), np.array([1, 2, 3])) is None
    assert m4surr.mae(np.array([1.0, 2]), np.array([0.0, 4])) == 1.5


def test_cluster_draws_keep_whole_runs_and_are_seeded() -> None:
    clusters = ["a", "a", "b", "c", "c", "c"]
    draws = m4surr.cluster_draws(clusters, n_boot=50, seed=1)
    again = m4surr.cluster_draws(clusters, n_boot=50, seed=1)
    assert all(np.array_equal(x, z) for x, z in zip(draws, again))
    sizes = {"a": 2, "b": 1, "c": 3}
    for idx in draws:
        picked = [clusters[i] for i in idx]
        for name, size in sizes.items():
            assert picked.count(name) % size == 0


def test_percentile_interval_skips_undefined_resamples() -> None:
    draws = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    values = [None, 1.0, 2.0, 3.0]
    out = m4surr.percentile_interval(lambda idx: values[idx[0]], draws, level=0.5)
    assert out["valid"] == 3 and out["skipped"] == 1
    assert out["low"] == pytest.approx(1.5) and out["high"] == pytest.approx(2.5)
