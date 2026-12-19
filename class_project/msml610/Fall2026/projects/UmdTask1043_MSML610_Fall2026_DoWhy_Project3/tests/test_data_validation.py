"""Checks for calendar alignment, return arithmetic, and the frozen data scale."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from dowhy_oil_utils import validate_dataset
from scripts.prepare_airline_prices import monthly_prices, prepare as prepare_prices
from scripts.prepare_airline_panel import prepare as prepare_panel


def sample_data():
    return pd.DataFrame({
        "month": ["2020-01-01", "2020-02-01", "2020-03-01"],
        "supply_news_shock": [0.0, 1.0, -1.0], "shock_sd": [0.0, 1.0, -1.0],
        "dal_return_pct": [10.0, -2.0, 1.0], "ual_return_pct": [0.0, -1.0, 2.0],
        "luv_return_pct": [-10.0, 0.0, 3.0], "portfolio_return_pct": [0.0, -1.0, 2.0],
        "wti_price_usd": [58.0, 53.0, -2.0],
    })


class ValidateDatasetTest(unittest.TestCase):
    def test_accepts_frozen_scale_and_negative_wti(self):
        report = validate_dataset(sample_data(), {"shock_mean": 0, "shock_sd": 1})
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["source_zero_shocks"], 1)

    def test_rejects_duplicate_month(self):
        data = sample_data()
        data.loc[1, "month"] = data.loc[0, "month"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_dataset(data)

    def test_rejects_unsorted_months(self):
        with self.assertRaisesRegex(ValueError, "sorted"):
            validate_dataset(sample_data().iloc[::-1])

    def test_rejects_calendar_gap(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            validate_dataset(sample_data().iloc[[0, 2]])

    def test_allows_declared_exclusion_with_original_scale(self):
        data = sample_data().iloc[[0, 2]]
        report = validate_dataset(data, {"consecutive": False, "shock_mean": 0, "shock_sd": 1})
        self.assertEqual(report["calendar_gaps"], 1)

    def test_rejects_changed_subsample_scale(self):
        data = sample_data().iloc[[0, 2]].copy()
        data["shock_sd"] = (data.supply_news_shock - data.supply_news_shock.mean()) / data.supply_news_shock.std()
        with self.assertRaisesRegex(ValueError, "frozen shock scale"):
            validate_dataset(data, {"consecutive": False, "shock_mean": 0, "shock_sd": 1})

    def test_rejects_missing_shock_instead_of_making_zero(self):
        data = sample_data()
        data.loc[0, "supply_news_shock"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_dataset(data)

    def test_rejects_nonfinite_return(self):
        data = sample_data()
        data.loc[0, "dal_return_pct"] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_dataset(data)

    def test_rejects_invalid_month_format_and_date(self):
        for value in ("2020-01", "2020-13-01", "2020-01-02"):
            data = sample_data()
            data.loc[0, "month"] = value
            with self.assertRaises(ValueError):
                validate_dataset(data)

    def test_rejects_wrong_portfolio_weights(self):
        data = sample_data()
        data.loc[0, "portfolio_return_pct"] = 10.0
        with self.assertRaisesRegex(ValueError, "mean of the three"):
            validate_dataset(data)

    def test_rejects_impossible_simple_return(self):
        data = sample_data()
        data.loc[0, "dal_return_pct"] = -101.0
        with self.assertRaisesRegex(ValueError, "below -100"):
            validate_dataset(data)

    def test_rejects_shortened_declared_sample(self):
        with self.assertRaisesRegex(ValueError, "n_months"):
            validate_dataset(sample_data(), {"n_months": 216})


class AirlinePricesTest(unittest.TestCase):
    def test_uses_last_observed_close_in_each_month(self):
        result = monthly_prices([
            {"date": "2019-12-30", "adjClose": 90},
            {"date": "2019-12-31", "adjClose": 100},
            {"date": "2020-01-30", "adjClose": 110},
            {"date": "2020-01-31", "adjClose": 120},
        ], "DAL")
        self.assertEqual(result.tolist(), [100, 120])

    def test_rejects_gap_before_calculating_returns(self):
        with self.assertRaisesRegex(ValueError, "missing calendar months"):
            monthly_prices([{"date": "2020-01-31", "adjClose": 100},
                            {"date": "2020-03-31", "adjClose": 120}], "DAL")

    def test_rejects_zero_negative_infinite_and_missing_equity_prices(self):
        for value in (0, -1, np.inf, None):
            with self.assertRaisesRegex(ValueError, "positive"):
                monthly_prices([{"date": "2020-01-31", "adjClose": value}], "DAL")

    def test_rejects_duplicate_dates(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            monthly_prices([{"date": "2020-01-31", "adjClose": 100}] * 2, "DAL")

    def test_prior_month_price_and_return_formula(self):
        rows = [{"date": "2019-12-31", "adjClose": 100},
                {"date": "2020-01-31", "adjClose": 110},
                {"date": "2020-02-28", "adjClose": 99}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.prepare_airline_prices.fetch_daily", return_value=rows):
                report = prepare_prices("2019-12-01", "2020-02-29", "test-token",
                                        root / "raw", root / "returns.csv")
            result = pd.read_csv(root / "returns.csv")
            self.assertEqual(result.month.tolist(), ["2020-01-01", "2020-02-01"])
            np.testing.assert_allclose(result.dal_return_pct, [10, -10])
            self.assertEqual(report["initial_price_month_excluded"], "2019-12")

    def test_missing_initial_price_month_is_an_error(self):
        rows = [{"date": "2020-01-31", "adjClose": 100}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.prepare_airline_prices.fetch_daily", return_value=rows):
                with self.assertRaisesRegex(ValueError, "prior price"):
                    prepare_prices("2019-12-01", "2020-01-31", "test-token", root / "raw", root / "out.csv")

    def test_cache_checksum_failure_stops_before_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tiingo_dal_daily.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_prices("2007-12-01", "2025-12-31", None, root,
                               root / "out.csv", from_cache=True)


class PanelJoinTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        data = sample_data()
        data[["month", "dal_return_pct", "ual_return_pct", "luv_return_pct"]].to_csv(self.root / "prices.csv", index=False)
        data[["month", "supply_news_shock", "wti_price_usd"]].to_csv(self.root / "context.csv", index=False)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"airline_price_source": {"analysis_panel": {
            "shock_sample_mean": 0.25, "shock_sample_standard_deviation_ddof_1": 2.0,
            "coverage": {"start": "2020-01", "end": "2020-03", "observations": 3},
        }}}))

    def build(self):
        return prepare_panel(self.root / "prices.csv", self.root / "context.csv",
                             self.root / "panel.csv", self.manifest)

    def test_uses_frozen_scale_and_hand_calculated_portfolio(self):
        self.build()
        panel = pd.read_csv(self.root / "panel.csv")
        np.testing.assert_allclose(panel.portfolio_return_pct, [0, -1, 2])
        np.testing.assert_allclose(panel.shock_sd, [-0.125, 0.375, -0.625])
        self.assertEqual(panel.wti_price_usd.iloc[-1], -2)

    def test_rejects_duplicate_join_keys(self):
        context = pd.read_csv(self.root / "context.csv")
        pd.concat([context, context.iloc[:1]]).to_csv(self.root / "context.csv", index=False)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.build()

    def test_rejects_missing_boundary_month_instead_of_shortening_sample(self):
        context = pd.read_csv(self.root / "context.csv").iloc[1:]
        context.to_csv(self.root / "context.csv", index=False)
        with self.assertRaisesRegex(ValueError, "sample_start"):
            self.build()


if __name__ == "__main__":
    unittest.main()
