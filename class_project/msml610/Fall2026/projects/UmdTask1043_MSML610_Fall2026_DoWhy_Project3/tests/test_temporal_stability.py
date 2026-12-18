"""Period boundaries, common units, and direct tests of coefficient changes."""

import unittest
from statistics import NormalDist

import numpy as np
import pandas as pd

from dowhy_oil_temporal import temporal_stability
from dowhy_oil_utils import AIRLINE_RETURNS, estimation_config, make_synthetic_panel


class TemporalStabilityTest(unittest.TestCase):
    def setUp(self):
        self.panel, _, scale = make_synthetic_panel(n_months=216, seed=610)
        self.config = {**estimation_config(), **scale}
        self.split = self.panel.loc[144, "month"]

    def test_counts_and_dates_keep_forward_windows_within_period(self):
        estimates, changes = temporal_stability(self.panel, self.config, split_month=self.split)
        counts = estimates.pivot(index="period", columns="horizon_months", values="n_months")
        self.assertEqual(counts.loc["full"].tolist(), [216, 215, 213])
        self.assertEqual(counts.loc["earlier"].tolist(), [144, 143, 141])
        self.assertEqual(counts.loc["later"].tolist(), [72, 71, 69])
        self.assertEqual(changes.boundary_windows_omitted.tolist(), [0, 1, 3])
        self.assertTrue((estimates.loc[estimates.period == "earlier", "sample_end"] < self.split).all())
        self.assertTrue((estimates.loc[estimates.period == "later", "sample_start"] >= self.split).all())

    def test_later_returns_cannot_change_earlier_estimates(self):
        before, _ = temporal_stability(self.panel, self.config, split_month=self.split)
        altered = self.panel.copy()
        for column in (*AIRLINE_RETURNS, "portfolio_return_pct"):
            altered.loc[altered.month >= self.split, column] += 30
        after, _ = temporal_stability(altered, self.config, split_month=self.split)
        pd.testing.assert_frame_equal(
            before.loc[before.period == "earlier"], after.loc[after.period == "earlier"]
        )

    def test_rejects_a_subsample_rescaling_of_the_shock(self):
        altered = self.panel.copy()
        later = altered.month >= self.split
        raw = altered.loc[later, "supply_news_shock"]
        altered.loc[later, "shock_sd"] = (raw - raw.mean()) / raw.std(ddof=1)
        with self.assertRaisesRegex(ValueError, "frozen shock scale"):
            temporal_stability(altered, self.config, split_month=self.split)

    def test_known_change_is_recovered(self):
        panel, _, scale = make_synthetic_panel(n_months=1200, seed=17)
        split = panel.loc[600, "month"]
        later = (panel.month >= split).astype(float)
        rng = np.random.default_rng(99)
        y = (2 + (1.5 - 3.5 * later) * panel.shock_sd
             + 1.2 * panel.macro_state + rng.normal(0, .3, len(panel)))
        for name in (*AIRLINE_RETURNS, "portfolio_return_pct"):
            panel[name] = y
        config = {**estimation_config(horizons=(0,), controls=("macro_state",)), **scale}
        _, changes = temporal_stability(panel, config, split_month=split)
        row = changes.iloc[0]
        self.assertAlmostEqual(row.later_minus_earlier, -3.5, delta=.06)
        self.assertLess(row.ci_upper, 0)

    def test_change_hac_matches_independent_calendar_distance_calculation(self):
        config = {**self.config, "horizons": (3,), "controls": ("macro_state",)}
        _, changes = temporal_stability(self.panel, config, split_month=self.split)
        # Build four-month outcomes independently and omit any crossing the cut.
        times, rows, y = [], [], []
        for t in range(len(self.panel) - 3):
            if t < 144 <= t + 3:
                continue
            row = self.panel.iloc[t]
            post = float(t >= 144)
            rows.append([1, row.shock_sd, post, row.shock_sd * post,
                         row.macro_state, row.macro_state * post])
            window = self.panel.portfolio_return_pct.iloc[t:t + 4].to_numpy()
            y.append(100 * (np.prod(1 + window / 100) - 1))
            times.append(t)
        x, y = np.asarray(rows), np.asarray(y)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        scores = x * (y - x @ beta)[:, None]
        meat = scores.T @ scores
        for i in range(len(y)):
            for j in range(i + 1, len(y)):
                lag = times[j] - times[i]
                if lag > 4:
                    break
                meat += (1 - lag / 5) * (np.outer(scores[i], scores[j]) + np.outer(scores[j], scores[i]))
        bread = np.linalg.inv(x.T @ x)
        covariance = bread @ meat @ bread * len(y) / (len(y) - x.shape[1])
        margin = NormalDist().inv_cdf(.95) * np.sqrt(covariance[3, 3])
        row = changes.iloc[0]
        np.testing.assert_allclose(
            [row.later_minus_earlier, row.ci_lower, row.ci_upper],
            [beta[3], beta[3] - margin, beta[3] + margin], rtol=0, atol=1e-9,
        )

    def test_requires_frozen_scale_and_a_valid_interior_split(self):
        with self.assertRaisesRegex(ValueError, "frozen full-panel"):
            temporal_stability(self.panel, estimation_config(), split_month=self.split)
        for split in ("not-a-month", "2012-02-15", "1990-01-01", "2090-01-01"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                temporal_stability(self.panel, self.config, split_month=split)


if __name__ == "__main__":
    unittest.main()
