"""Deterministic checks for the causal-estimation layer.

These exercise horizon alignment, the cumulative-return construction, the
backdoor-adjusted OLS slope and the Newey-West HAC interval on synthetic data
with a known effect. They require only numpy, pandas and statsmodels, so they
run outside the DoWhy container. DoWhy's identified estimator is cross-checked
against this same slope in dowhy_oil.API.ipynb inside the project image.
"""

import unittest
from statistics import NormalDist

import numpy as np
import statsmodels.api as sm

from dowhy_oil_utils import (
    ESTIMATES_COLUMNS,
    _horizon_design,
    build_causal_graph,
    cumulative_return_pct,
    estimate_effects,
    estimation_config,
    make_synthetic_panel,
    validate_dataset,
)


class CumulativeReturnTest(unittest.TestCase):
    def test_compounds_forward_window_inclusive(self):
        returns = np.array([10.0, 10.0, 0.0])
        # horizon 0 is the month's own return
        np.testing.assert_allclose(cumulative_return_pct(returns, 0), returns)
        # horizon 1 at t=0 is 100*((1.1*1.1)-1) = 21.0; last position is incomplete
        h1 = cumulative_return_pct(returns, 1)
        self.assertAlmostEqual(h1[0], 21.0, places=9)
        self.assertAlmostEqual(h1[1], 10.0, places=9)
        self.assertTrue(np.isnan(h1[2]))

    def test_negative_horizon_rejected(self):
        with self.assertRaises(ValueError):
            cumulative_return_pct(np.array([1.0]), -1)


class HorizonCountTest(unittest.TestCase):
    def test_incomplete_forward_windows_are_dropped(self):
        panel, _, scale = make_synthetic_panel(n_months=216, seed=3)
        est = estimate_effects(
            panel, estimation_config(horizons=(0, 1, 3), controls=("macro_state",))
        )
        counts = {int(h): int(n) for h, n in zip(est["horizon_months"], est["n_months"])}
        self.assertEqual(counts, {0: 216, 1: 215, 3: 213})

    def test_excluded_months_break_forward_windows(self):
        panel, _, _ = make_synthetic_panel(n_months=18, seed=3)
        restricted = panel.drop(index=[2, 3])
        design = _horizon_design(restricted, "shock_sd", "portfolio_return_pct", (), 1)
        self.assertEqual(len(design), 14)
        self.assertNotIn(panel.loc[1, "month"], set(design["_month"]))
        returns = panel.loc[[4, 5], "portfolio_return_pct"].to_numpy()
        expected = 100 * (np.prod(1 + returns / 100) - 1)
        actual = design.loc[design["_month"] == panel.loc[4, "month"], "_outcome"].iloc[0]
        self.assertAlmostEqual(actual, expected)


class EffectRecoveryTest(unittest.TestCase):
    def test_adjusted_estimate_recovers_known_cumulative_effect(self):
        panel, cumulative, _ = make_synthetic_panel(n_months=4000, seed=610)
        est = estimate_effects(
            panel, estimation_config(controls=("macro_state",))
        )
        for horizon, truth in cumulative.items():
            row = est[est["horizon_months"] == horizon].iloc[0]
            self.assertAlmostEqual(float(row["estimate"]), truth, delta=0.35)
            self.assertLessEqual(float(row["ci_lower"]), truth)
            self.assertGreaterEqual(float(row["ci_upper"]), truth)

    def test_unadjusted_slope_is_biased_by_confounding(self):
        panel, cumulative, _ = make_synthetic_panel(n_months=4000, seed=610)
        adjusted = estimate_effects(panel, estimation_config(controls=("macro_state",)))
        naive = estimate_effects(panel, estimation_config(controls=()))
        adj0 = float(adjusted[adjusted["horizon_months"] == 0]["estimate"].iloc[0])
        naive0 = float(naive[naive["horizon_months"] == 0]["estimate"].iloc[0])
        self.assertAlmostEqual(adj0, cumulative[0], delta=0.35)
        # dropping the observed confounder pulls the slope well off the truth
        self.assertGreater(abs(naive0 - cumulative[0]), 0.4)

    def test_point_equals_plain_ols_slope(self):
        panel, _, _ = make_synthetic_panel(n_months=300, seed=12)
        est = estimate_effects(panel, estimation_config(controls=("macro_state",), horizons=(0,)))
        point = float(est["estimate"].iloc[0])
        # OLS of the month-0 return on [const, shock_sd, macro_state]
        design = np.column_stack([
            np.ones(len(panel)),
            panel["shock_sd"].to_numpy(dtype=float),
            panel["macro_state"].to_numpy(dtype=float),
        ])
        beta = np.linalg.lstsq(design, panel["portfolio_return_pct"].to_numpy(dtype=float), rcond=None)[0]
        self.assertAlmostEqual(point, float(beta[1]), places=8)

    def test_hac_does_not_treat_the_exclusion_gap_as_one_month(self):
        panel, _, _ = make_synthetic_panel(n_months=48, seed=12)
        sample = panel.drop(index=range(15, 22))
        row = estimate_effects(sample, estimation_config(horizons=(0,), hac_maxlags=1)).iloc[0]
        regressors = sm.add_constant(sample["shock_sd"].to_numpy())
        fit = sm.OLS(sample["portfolio_return_pct"].to_numpy(), regressors).fit()
        scores = regressors * fit.resid[:, None]
        adjacent = np.diff(sample.index) == 1
        lag_covariance = scores[1:][adjacent].T @ scores[:-1][adjacent]
        weighted = scores.T @ scores + 0.5 * (lag_covariance + lag_covariance.T)
        bread = fit.normalized_cov_params
        covariance = bread @ weighted @ bread * fit.nobs / fit.df_resid
        margin = NormalDist().inv_cdf(0.95) * np.sqrt(covariance[1, 1])
        self.assertEqual(row["n_months"], len(sample))
        self.assertAlmostEqual(row["ci_lower"], fit.params[1] - margin)
        self.assertAlmostEqual(row["ci_upper"], fit.params[1] + margin)


class ContractTest(unittest.TestCase):
    def test_estimates_frame_matches_output_contract(self):
        panel, _, _ = make_synthetic_panel(n_months=120, seed=4)
        est = estimate_effects(
            panel,
            estimation_config(
                outcomes=("portfolio_return_pct", "dal_return_pct"),
                controls=("macro_state",),
            ),
        )
        self.assertEqual(tuple(est.columns), ESTIMATES_COLUMNS)
        # one HAC row per (outcome, horizon)
        self.assertEqual(len(est), 2 * len(estimation_config()["horizons"]))
        self.assertEqual(set(est["method"]), {"backdoor.linear_regression"})

    def test_sample_window_reflects_dropped_rows(self):
        panel, _, _ = make_synthetic_panel(n_months=120, seed=5)
        est = estimate_effects(panel, estimation_config(controls=("macro_state",)))
        row0 = est[est["horizon_months"] == 0].iloc[0]
        row3 = est[est["horizon_months"] == 3].iloc[0]
        self.assertEqual(row0["sample_start"], panel["month"].iloc[0])
        self.assertEqual(row0["sample_end"], panel["month"].iloc[-1])
        # the h=3 cumulative window drops the last three months
        self.assertLess(row3["sample_end"], row0["sample_end"])


class GraphAndFixtureTest(unittest.TestCase):
    def test_graph_encodes_backdoor_edges(self):
        graph = build_causal_graph(estimation_config(controls=("macro_state",)))
        self.assertIn('"shock_sd" -> "portfolio_return_pct";', graph)
        self.assertIn('"macro_state" -> "shock_sd";', graph)
        self.assertIn('"macro_state" -> "portfolio_return_pct";', graph)

    def test_synthetic_panel_satisfies_data_contract(self):
        panel, _, scale = make_synthetic_panel(n_months=240, seed=7)
        summary = validate_dataset(panel, scale)
        self.assertEqual(summary["rows"], 240)
        self.assertEqual(summary["calendar_gaps"], 0)


if __name__ == "__main__":
    unittest.main()
