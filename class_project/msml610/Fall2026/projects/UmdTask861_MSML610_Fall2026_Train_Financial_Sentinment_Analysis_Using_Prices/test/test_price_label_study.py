"""Tests for the recomputation of the 2026 price-label study."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import price_label_study as plst


class TestStatistics(unittest.TestCase):
    def _frame(self, score: np.ndarray, label: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {"session": "2026-07-01", "s_rank": score, "y_rank": label}
        )

    def test_perfect_and_reversed_order(self) -> None:
        x = np.arange(40.0)
        self.assertAlmostEqual(
            plst.daily_rank_ic(self._frame(x, x), "s", "y").iloc[0], 1
        )
        self.assertAlmostEqual(
            plst.daily_rank_ic(self._frame(x, -x), "s", "y").iloc[0], -1
        )

    def test_small_session_is_skipped(self) -> None:
        x = np.arange(10.0)
        self.assertTrue(plst.daily_rank_ic(self._frame(x, x), "s", "y").empty)

    def test_tstat_without_lag(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        expected = x.mean() / (x.std() / np.sqrt(len(x)))
        self.assertAlmostEqual(plst.newey_west_tstat(x), expected)

    def test_positive_autocorrelation_lowers_tstat(self) -> None:
        x = np.repeat([1.0, 3.0, 0.5, 2.0, 4.0], 4)
        self.assertLess(plst.newey_west_tstat(x, 3), plst.newey_west_tstat(x))

    def test_missing_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plst.newey_west_tstat([1.0, float("nan"), 2.0])


class TestPublishedData(unittest.TestCase):
    def test_recomputed_ic_matches_report(self) -> None:
        ranks = plst.load_ranks()
        table = plst.load_reported("price_label_study")["table"]
        for label in ("gap_ex", "o1_ex"):
            for score, key in (
                ("ridge_gap_ex", "ridge_gap_label"),
                ("finbert_headline", "finbert_headline"),
                ("lm", "lm"),
            ):
                ic = plst.daily_rank_ic(ranks, score, label)
                self.assertAlmostEqual(ic.mean(), table[label][key]["ic"], 4)

    def test_attribution_matches_report(self) -> None:
        rates = plst.attribution_rates(plst.load_attribution_counts())
        test = plst.load_reported("attribution_study")["test"]
        self.assertEqual(rates["large_moves"], test["big"])
        self.assertAlmostEqual(rates["explained"], test["explained"], 3)
        self.assertAlmostEqual(
            rates["false_attribution"], test["calm_flagged"], 3
        )

    def test_reversal_matches_report(self) -> None:
        summary = plst.reversal_summary(*plst.load_reversal())
        kpi = plst.load_reported("reversal_study")["kpi"]
        self.assertEqual(summary["trades"], kpi["trades"])
        for name, key in (
            ("total_return_pct", "total_pct"),
            ("max_drawdown_pct", "max_dd_pct"),
        ):
            self.assertAlmostEqual(summary[name], kpi[key], delta=0.06)
        self.assertAlmostEqual(
            summary["win_rate_pct"], kpi["win_pct"], delta=0.51
        )
        self.assertAlmostEqual(
            summary["mean_trade_pct"], kpi["avg_pct"], delta=0.01
        )

    def test_candidates_match_report(self) -> None:
        candidates = plst.load_candidates()
        selected = candidates[candidates["selected"] == 1]
        ablation = plst.load_reported("reversal_study")["ablation"]
        self.assertEqual(len(candidates), ablation[1]["signals"])
        self.assertEqual(len(selected), ablation[0]["signals"])
        self.assertTrue((selected["news"] == 1).all())
        self.assertAlmostEqual(
            selected["return_pct"].mean(),
            ablation[0]["mean_return_pct"],
            delta=0.06,
        )

    def test_random_selection_matches_report(self) -> None:
        result = plst.same_day_random_test(plst.load_candidates(), draws=2000)
        study = plst.load_reported("reversal_study")["robustness"]
        reported = study["same_day_random"]
        self.assertAlmostEqual(
            result["random_mean_pct"], reported["random_mean"], delta=0.1
        )
        self.assertAlmostEqual(
            result["p_one_sided"], reported["p_one_sided"], delta=0.05
        )


if __name__ == "__main__":
    unittest.main()
