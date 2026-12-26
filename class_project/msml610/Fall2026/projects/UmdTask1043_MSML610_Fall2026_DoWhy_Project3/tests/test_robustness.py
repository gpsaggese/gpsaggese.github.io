"""Check calendar handling and output contracts on synthetic monthly data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from dowhy_oil_robustness import ROBUSTNESS_COLUMNS, _block_indices, plot_hidden_confounding, run_robustness
from dowhy_oil_utils import estimate_effects, make_synthetic_panel


class RobustnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, _, scale = make_synthetic_panel(n_months=216, seed=23)
        cls.panel["month"] = pd.date_range("2008-01-01", periods=216, freq="MS").strftime("%Y-%m-%d")
        cls.config = {**scale, "data_manifest_id": "synthetic", "bootstrap_draws": 20, "refutation_draws": 4}
        cls.table, cls.grid = run_robustness(cls.panel, cls.config)

    def test_blocks_do_not_cross_calendar_gaps(self):
        months = pd.Series(["2020-01-01", "2020-02-01", "2020-04-01", "2020-05-01"])
        np.testing.assert_array_equal(_block_indices(months, 2), [[0, 1], [2, 3]])
        with self.assertRaisesRegex(ValueError, "no complete bootstrap block"):
            _block_indices(months, 3)

    def test_reports_each_check_on_the_same_panel(self):
        self.assertEqual(tuple(self.table.columns), ROBUSTNESS_COLUMNS)
        self.assertEqual(set(self.table["data_manifest_id"]), {"synthetic"})
        self.assertEqual(self.table.groupby("check_name").size().to_dict(), {
            "baseline_hac": 3, "moving_block_bootstrap": 6, "pandemic_exclusion": 3,
            "united_transition_exclusion": 6, "individual_airline": 9, "hac_bandwidth": 6,
            "circular_shift_placebo": 18, "random_common_cause": 3,
        })

    def test_pandemic_exclusion_preserves_shock_scale_and_calendar(self):
        restricted = self.panel.loc[~self.panel["month"].between("2020-03-01", "2021-12-01")]
        expected = estimate_effects(restricted, self.config)
        actual = self.table.loc[self.table["check_name"] == "pandemic_exclusion"]
        self.assertEqual(actual["n_months"].tolist(), [194, 192, 188])
        np.testing.assert_allclose(actual["estimate"], expected["estimate"])

    def test_same_seed_repeats_the_bootstrap_and_refuter(self):
        again, grid = run_robustness(self.panel, self.config)
        pd.testing.assert_frame_equal(self.table, again)
        pd.testing.assert_frame_equal(self.grid, grid)

    def test_sensitivity_grid_anchors_at_the_original_estimate_and_plots(self):
        zero_bias = self.grid.loc[self.grid["shock_partial_r2"] == 0]
        np.testing.assert_allclose(zero_bias["effect_lower_pp"], zero_bias["baseline_estimate"])
        np.testing.assert_allclose(zero_bias["effect_upper_pp"], zero_bias["baseline_estimate"])
        self.assertGreater(self.grid["bias_magnitude_pp"].max(), 0)
        with TemporaryDirectory() as directory:
            figure = Path(directory) / "sensitivity.png"
            plot_hidden_confounding(self.grid, figure)
            self.assertEqual(figure.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
