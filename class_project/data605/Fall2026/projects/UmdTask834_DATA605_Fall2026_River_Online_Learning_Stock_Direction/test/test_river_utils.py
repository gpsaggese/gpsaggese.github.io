"""
Fast unit tests for `river_utils`, run on synthetic data (no network).

Import as:

import test.test_river_utils as ttrivut
"""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from river import compose, linear_model, preprocessing

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import river_utils as rivutil  # noqa: E402


def _make_model():
    return compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(),
    )


def _panel(**kwargs) -> pd.DataFrame:
    raw = rivutil.make_synthetic_ohlcv(**kwargs)
    feats = rivutil.build_features(rivutil.clean_ohlcv(raw))
    return rivutil.add_direction_label(feats)


# #############################################################################
# Test_features
# #############################################################################


class Test_features:
    def test_no_lookahead(self) -> None:
        """
        Features up to day `t` must not change when data after `t` is deleted.
        """
        raw = rivutil.make_synthetic_ohlcv(n_days=300, seed=1)
        cutoff = raw["date"].unique()[200]
        full = rivutil.build_features(raw)
        trunc = rivutil.build_features(raw[raw["date"] <= cutoff])
        cols = rivutil.feature_columns(full)
        # The truncated panel loses its last row per ticker (no label), so
        # compare on the dates both panels share.
        merged = full.merge(trunc, on=["date", "ticker"], suffixes=("", "_t"))
        assert len(merged) > 100
        for c in cols:
            np.testing.assert_allclose(merged[c], merged[f"{c}_t"], err_msg=c)

    def test_target_is_next_day_return(self) -> None:
        raw = rivutil.make_synthetic_ohlcv(n_days=120, seed=2)
        feats = rivutil.build_features(raw)
        g = feats[feats["ticker"] == "AAA"].reset_index(drop=True)
        # Tomorrow's `ret_lag0` is today's `target_ret`.
        np.testing.assert_allclose(
            g["target_ret"].iloc[:-1].to_numpy(), g["ret_lag0"].iloc[1:].to_numpy()
        )

    def test_dead_zone_removes_small_moves(self) -> None:
        feats = rivutil.build_features(rivutil.make_synthetic_ohlcv(seed=3))
        out = rivutil.add_direction_label(feats, dead_zone=0.005)
        assert (out["target_ret"].abs() > 0.005).all()


# #############################################################################
# Test_prequential
# #############################################################################


class Test_prequential:
    def test_noise_is_unpredictable(self) -> None:
        """
        On a pure random walk, accuracy must stay near chance. A large edge
        here would indicate leakage.
        """
        panel = _panel(n_days=1500, seed=4, momentum=0.0)
        preds = rivutil.run_prequential(
            _make_model(), panel, rivutil.feature_columns(panel), warmup_days=50
        )
        ci = rivutil.block_bootstrap_accuracy(preds, n_boot=300)
        assert ci["ci_low"] < 0.5 + 0.03
        assert abs(ci["accuracy"] - 0.5) < 0.04

    def test_momentum_is_learned(self) -> None:
        """
        With strong AR(1) returns the model must find the signal.
        """
        panel = _panel(n_days=1500, seed=5, momentum=0.4)
        preds = rivutil.run_prequential(
            _make_model(), panel, rivutil.feature_columns(panel), warmup_days=50
        )
        assert rivutil.summarize_predictions(preds)["accuracy"] > 0.58

    def test_labels_are_delayed_one_day(self) -> None:
        """
        On each day, the model must not have seen that day's labels.
        """

        class Spy:
            def __init__(self) -> None:
                self.learned = 0
                self.seen_at_predict = []

            def learn_one(self, x, y) -> None:
                self.learned += 1

            def predict_proba_one(self, x):
                self.seen_at_predict.append(self.learned)
                return {True: 0.5, False: 0.5}

        panel = _panel(n_days=200, seed=6)
        spy = Spy()
        rivutil.run_prequential(spy, panel, rivutil.feature_columns(panel))
        n_tickers = panel["ticker"].nunique()
        # Day k: k * n_tickers labels learned, for every ticker on that day.
        n_days = len(spy.seen_at_predict) // n_tickers
        expected = np.repeat(np.arange(n_days) * n_tickers, n_tickers)
        np.testing.assert_array_equal(spy.seen_at_predict, expected)


# #############################################################################
# Test_stats
# #############################################################################


class Test_stats:
    def test_mcnemar_identical_models(self) -> None:
        panel = _panel(n_days=300, seed=7)
        cols = rivutil.feature_columns(panel)
        a = rivutil.run_prequential(_make_model(), panel, cols)
        b = rivutil.run_prequential(_make_model(), panel, cols)
        res = rivutil.mcnemar_test(a, b)
        assert res["p_value"] == pytest.approx(1.0)


# #############################################################################
# Test_baselines
# #############################################################################


class Test_baselines:
    def test_walk_forward_trains_only_on_past(self) -> None:
        """
        At every refit, all training dates must precede all scored dates.
        """
        from sklearn.linear_model import LogisticRegression

        fits = []

        class SpyModel(LogisticRegression):
            def fit(self, X, y):
                fits.append(len(X))
                return super().fit(X, y)

        panel = _panel(n_days=400, seed=8)
        cols = rivutil.feature_columns(panel)
        preds = rivutil.run_walk_forward(
            SpyModel, panel, cols, warmup_days=100
        )
        # Training sets only grow (expanding window), one fit per month.
        assert fits == sorted(fits)
        n_months = preds["date"].dt.to_period("M").nunique()
        assert len(fits) == n_months
        # The first fit uses exactly the warm-up days.
        n_tickers = panel["ticker"].nunique()
        assert fits[0] == 100 * n_tickers

    def test_walk_forward_scores_same_rows_as_prequential(self) -> None:
        from sklearn.linear_model import LogisticRegression

        panel = _panel(n_days=400, seed=9)
        cols = rivutil.feature_columns(panel)
        wf = rivutil.run_walk_forward(
            LogisticRegression, panel, cols, warmup_days=100
        )
        pq = rivutil.run_prequential(
            _make_model(), panel, cols, warmup_days=100
        )
        key = ["date", "ticker"]
        pd.testing.assert_frame_equal(
            wf[key].reset_index(drop=True), pq[key].reset_index(drop=True)
        )

    def test_persistence_repeats_today(self) -> None:
        model = rivutil.PersistenceClassifier()
        assert model.predict_proba_one({"ret_lag0": 0.01})[True] > 0.5
        assert model.predict_proba_one({"ret_lag0": -0.01})[True] < 0.5


# #############################################################################
# Test_model_comparison
# #############################################################################


class Test_model_comparison:
    def test_down_call_accuracy(self) -> None:
        preds = pd.DataFrame(
            {
                "y_true": [True, False, False, True],
                "y_pred": [True, False, False, False],
            }
        )
        # Three "down" calls, two of them correct.
        assert rivutil.down_call_accuracy(preds) == pytest.approx(2 / 3)

    def test_down_call_accuracy_never_down(self) -> None:
        preds = pd.DataFrame({"y_true": [True, False], "y_pred": [True, True]})
        assert np.isnan(rivutil.down_call_accuracy(preds))

    def test_split_preds_partitions_dates(self) -> None:
        panel = _panel(n_days=300, seed=10)
        cols = rivutil.feature_columns(panel)
        preds, _ = rivutil.run_models(
            {"logreg": rivutil.make_river_logreg}, panel, cols, warmup_days=50
        )
        split = str(preds["logreg"]["date"].iloc[len(preds["logreg"]) // 2].date())
        early, late = rivutil.split_preds(preds, split)
        assert early["logreg"]["date"].max() < pd.Timestamp(split)
        assert late["logreg"]["date"].min() >= pd.Timestamp(split)
        assert len(early["logreg"]) + len(late["logreg"]) == len(preds["logreg"])

    def test_river_models_run(self) -> None:
        """
        Every model in the zoo trains and predicts on a short stream.
        """
        panel = _panel(n_days=150, seed=11)
        cols = rivutil.feature_columns(panel)
        preds, seconds = rivutil.run_models(
            rivutil.make_river_models(), panel, cols, warmup_days=50
        )
        assert set(preds) == set(seconds.index)
        for p in preds.values():
            assert p["p_up"].between(0, 1).all()


# tests for the drift tools.


class Test_drift:
    def test_detect_drift_finds_a_jump(self) -> None:
        """
        A clear shift in the mean is detected after it happens, not before.
        """
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2020-01-01", periods=1000)
        # the mean drops from 0.6 to 0.4 halfway through.
        values = np.r_[rng.normal(0.6, 0.1, 500), rng.normal(0.4, 0.1, 500)]
        series = pd.Series(values, index=dates)
        found = rivutil.detect_drift(series)
        # ADWIN must fire at least once...
        assert len(found) >= 1
        # ...and never before the change actually happens.
        assert all(d >= dates[500] for d in found)

    def test_detect_drift_quiet_on_constant_mean(self) -> None:
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2020-01-01", periods=1000)
        # no change at all, so at most one false alarm is acceptable.
        series = pd.Series(rng.normal(0.5, 0.1, 1000), index=dates)
        assert len(rivutil.detect_drift(series)) <= 1

    def test_edge_by_period_reference_is_zero(self) -> None:
        panel = _panel(n_days=400, seed=12)
        cols = rivutil.feature_columns(panel)
        preds, _ = rivutil.run_models(
            {"a": _make_model, "b": rivutil.make_river_logreg},
            panel, cols, warmup_days=50,
        )
        edge = rivutil.edge_by_period(preds, "a")
        # a model compared with itself has zero edge in every period.
        assert (edge.loc["a"] == 0).all()

    def test_frozen_classifier_stops_learning(self) -> None:
        # a stand-in model that only counts how often it learns.
        class Counter:
            def __init__(self) -> None:
                self.n = 0

            def learn_one(self, x, y) -> None:
                self.n += 1

            def predict_proba_one(self, x):
                return {True: 0.5, False: 0.5}

        inner = Counter()
        frozen = rivutil.FrozenClassifier(inner, n_updates=3)
        # offer 10 labels; only the first 3 may reach the model.
        for _ in range(10):
            frozen.learn_one({}, True)
        assert inner.n == 3


# tests for the feature ablation and move-size tools.


class Test_ablation:
    def test_feature_groups_cover_every_feature_once(self) -> None:
        panel = _panel(n_days=100, seed=13)
        grouped = [c for cols in rivutil.FEATURE_GROUPS.values() for c in cols]
        # no feature appears in two groups...
        assert len(grouped) == len(set(grouped))
        # ...and together the groups are exactly the model inputs.
        assert set(grouped) == set(rivutil.feature_columns(panel))

    def test_feature_sets_are_nested(self) -> None:
        sets = list(rivutil.feature_sets().values())
        # each set keeps everything from the one before and adds more.
        for smaller, larger in zip(sets[:-1], sets[1:]):
            assert set(smaller) < set(larger)

    def test_accuracy_by_move_size(self) -> None:
        panel = _panel(n_days=300, seed=14)
        cols = rivutil.feature_columns(panel)
        preds = rivutil.run_prequential(
            _make_model(), panel, cols, warmup_days=50
        )
        table = rivutil.accuracy_by_move_size(preds, panel, n_bins=4)
        # one row per group, and every prediction lands in one group.
        assert len(table) == 4
        assert table["n"].sum() == len(preds)
        # groups are ordered from small moves to large moves.
        assert table["abs_move_max_pct"].is_monotonic_increasing


# tests for the trading backtest.


class Test_backtest:
    def test_always_long_without_costs_matches_equal_weight(self) -> None:
        panel = _panel(n_days=200, seed=15)
        preds = panel[["date", "ticker"]].assign(
            y_true=panel["target_up"], y_pred=True, p_up=1.0
        )
        daily = rivutil.strategy_returns(preds, panel, cost_bps=0.0)
        # holding every stock every day earns the average simple return.
        expected = np.expm1(panel["target_ret"]).groupby(panel["date"]).mean()
        np.testing.assert_allclose(daily["net"], expected.loc[daily.index])
        assert (daily["exposure"] == 1).all()

    def test_always_flat_earns_nothing(self) -> None:
        panel = _panel(n_days=200, seed=16)
        preds = panel[["date", "ticker"]].assign(
            y_true=panel["target_up"], y_pred=False, p_up=0.0
        )
        daily = rivutil.strategy_returns(preds, panel, cost_bps=10.0)
        # never buying means no return and no trading costs.
        assert (daily["net"] == 0).all()

    def test_costs_charged_on_every_switch(self) -> None:
        panel = _panel(n_days=200, seed=17)
        days = np.sort(panel["date"].unique())
        # switch every stock between long and flat every day.
        long_days = set(days[::2])
        preds = panel[["date", "ticker"]].assign(
            y_true=panel["target_up"],
            y_pred=panel["date"].isin(long_days),
            p_up=0.5,
        )
        daily = rivutil.strategy_returns(preds, panel, cost_bps=10.0)
        # every day is one trade per stock, so the cost is 10 bp every day.
        np.testing.assert_allclose(daily["cost"], 10 / 1e4)

    def test_max_drawdown(self) -> None:
        # +10%, then -50%, then +10%: the worst fall from a peak is 50%.
        daily = pd.DataFrame(
            {"net": [0.10, -0.50, 0.10], "exposure": 1.0, "turnover": 0.0}
        )
        summary = rivutil.performance_summary(daily)
        assert summary["max_drawdown"] == pytest.approx(-0.5)

    def test_random_timing_is_reproducible(self) -> None:
        panel = _panel(n_days=200, seed=18)
        cols = rivutil.feature_columns(panel)
        preds = rivutil.run_prequential(_make_model(), panel, cols, warmup_days=50)
        a = rivutil.random_timing_sharpes(preds, panel, n_sims=5, seed=1)
        b = rivutil.random_timing_sharpes(preds, panel, n_sims=5, seed=1)
        assert len(a) == 5
        np.testing.assert_array_equal(a, b)
