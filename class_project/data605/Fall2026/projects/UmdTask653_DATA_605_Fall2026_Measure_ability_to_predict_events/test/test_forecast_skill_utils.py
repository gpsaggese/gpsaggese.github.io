"""
Unit tests for `forecast_skill_utils.py`.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import forecast_skill_utils as fsu


class Test_compute_brier_score(unittest.TestCase):
    """
    Test binary Brier score calculation and `[0, 1]` scale convention.
    """

    def test1(self) -> None:
        """
        Verify exact values for perfect, worst, and constant-0.5 forecasts.
        """
        self.assertAlmostEqual(fsu.compute_brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(fsu.compute_brier_score([0.0, 1.0], [1, 0]), 1.0)
        self.assertAlmostEqual(fsu.compute_brier_score([0.5, 0.5], [1, 0]), 0.25)


class Test_murphy_decomposition(unittest.TestCase):
    """
    Test exactness and diagnostic behavior of the Murphy (1973) decomposition.
    """

    def test1(self) -> None:
        """
        Verify exact identity `brier == reliability - resolution + uncertainty`.
        """
        rng = np.random.default_rng(123)
        p = rng.choice([0.1, 0.3, 0.7, 0.9], size=200)
        y = rng.binomial(1, p)
        exact = fsu.murphy_decomposition(p, y, n_bins=None)
        reconstructed = (
            exact["reliability"] - exact["resolution"] + exact["uncertainty"]
        )
        self.assertAlmostEqual(exact["brier"], reconstructed, places=12)
        self.assertAlmostEqual(exact["discretization_gap"], 0.0, places=12)
        # Binned decomposition must also satisfy the identity on `brier_binned`.
        p_cont = rng.uniform(0.05, 0.95, size=200)
        y_cont = rng.binomial(1, p_cont)
        binned = fsu.murphy_decomposition(p_cont, y_cont, n_bins=10)
        reconstructed_bin = (
            binned["reliability"] - binned["resolution"] + binned["uncertainty"]
        )
        self.assertAlmostEqual(binned["brier_binned"], reconstructed_bin, places=12)

    def test2(self) -> None:
        """
        Verify that a constant base-rate forecaster has zero reliability and resolution.
        """
        y = [0, 0, 0, 1] * 10
        p = [0.25] * len(y)
        res = fsu.murphy_decomposition(p, y, n_bins=10)
        self.assertAlmostEqual(res["reliability"], 0.0, places=12)
        self.assertAlmostEqual(res["resolution"], 0.0, places=12)
        self.assertAlmostEqual(res["brier"], res["uncertainty"], places=12)
        self.assertAlmostEqual(res["uncertainty"], 0.1875, places=12)

    def test3(self) -> None:
        """
        Verify that an overconfident 0/1 forecaster incurs a large reliability penalty.
        """
        y = [1, 0, 1, 0] * 10
        p_extreme = [1.0, 1.0, 0.0, 0.0] * 10
        p_cal = [0.5] * len(y)
        ext = fsu.murphy_decomposition(p_extreme, y, n_bins=10)
        cal = fsu.murphy_decomposition(p_cal, y, n_bins=10)
        self.assertGreater(ext["reliability"], 0.20)
        self.assertAlmostEqual(cal["reliability"], 0.0, places=12)


class Test_compute_crowd_excess(unittest.TestCase):
    """
    Test leave-one-out peer crowd computation and minimum crowd filtering.
    """

    def test1(self) -> None:
        """
        Verify leave-one-out exclusion and exact excess sign convention.
        """
        rows = []
        # 12 forecasters on q1: f0 predicts 0.9, others predict 0.5; outcome = 1.
        for i in range(12):
            rows.append(
                {
                    "forecaster_id": f"f{i}",
                    "question_id": "q1",
                    "probability": 0.9 if i == 0 else 0.5,
                    "outcome": 1,
                }
            )
        # Only 5 forecasters on q2 -> must be filtered out when min_crowd=10.
        for i in range(5):
            rows.append(
                {
                    "forecaster_id": f"f{i}",
                    "question_id": "q2",
                    "probability": 0.5,
                    "outcome": 0,
                }
            )
        df = pd.DataFrame(rows)
        paired = fsu.compute_crowd_excess(df, min_crowd=10)
        self.assertEqual(set(paired["question_id"]), {"q1"})
        f0 = paired.loc[paired["forecaster_id"] == "f0"].iloc[0]
        # Crowd excluding f0 is exactly 0.5 (11 peers all at 0.5).
        self.assertAlmostEqual(f0["crowd_prob"], 0.5, places=12)
        # Excess = (0.5 - 1)^2 - (0.9 - 1)^2 = 0.25 - 0.01 = 0.24.
        self.assertAlmostEqual(f0["excess"], 0.24, places=12)


class Test_estimate_effective_candidates(unittest.TestCase):
    """
    Test spectral effective candidate count `N_eff` boundary behavior.
    """

    def test1(self) -> None:
        """
        Verify identical candidates give `N_eff == 1.0`.
        """
        rng = np.random.default_rng(7)
        shared = rng.normal(0.0, 0.1, size=60)
        rows = [
            {"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": shared[q]}
            for c in range(10)
            for q in range(60)
        ]
        res = fsu.estimate_effective_candidates(
            pd.DataFrame(rows), [f"f{c}" for c in range(10)]
        )
        self.assertAlmostEqual(res["n_eff"], 1.0, places=6)
        self.assertAlmostEqual(res["mean_pairwise_corr"], 1.0, places=6)

    def test2(self) -> None:
        """
        Verify orthogonal candidates give `N_eff == N` and partial correlation lies inside `(1, N)`.
        """
        # Construct 8 exactly orthogonal excess columns via a Hadamard-like matrix.
        n_c = 8
        n_q = 80
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(n_q, n_c))
        q_mat, _ = np.linalg.qr(raw)
        rows_ind = [
            {"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": q_mat[q, c]}
            for c in range(n_c)
            for q in range(n_q)
        ]
        res_ind = fsu.estimate_effective_candidates(
            pd.DataFrame(rows_ind), [f"f{c}" for c in range(n_c)]
        )
        self.assertAlmostEqual(res_ind["n_eff"], float(n_c), places=2)
        # Add a shared factor to induce intermediate correlation.
        shared = rng.normal(size=(n_q, 1))
        mixed = 0.7 * shared + 0.7 * rng.normal(size=(n_q, n_c))
        rows_mix = [
            {"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": mixed[q, c]}
            for c in range(n_c)
            for q in range(n_q)
        ]
        res_mix = fsu.estimate_effective_candidates(
            pd.DataFrame(rows_mix), [f"f{c}" for c in range(n_c)]
        )
        self.assertGreater(res_mix["n_eff"], 1.2)
        self.assertLess(res_mix["n_eff"], n_c - 1.0)

    def test3(self) -> None:
        """
        Verify finite-sample debiasing keeps `N_eff` near `N` even when `N > n_questions`.
        """
        rng = np.random.default_rng(77)
        n_q, n_c = 40, 120
        mat = rng.normal(size=(n_q, n_c))
        rows = [
            {"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": mat[q, c]}
            for c in range(n_c)
            for q in range(n_q)
        ]
        res = fsu.estimate_effective_candidates(
            pd.DataFrame(rows), [f"f{c}" for c in range(n_c)]
        )
        self.assertGreater(res["n_eff"], 90.0)


class Test_fit_empirical_bayes_leaderboard(unittest.TestCase):
    """
    Test heteroscedastic Empirical Bayes shrinkage and variance recovery.
    """

    def test1(self) -> None:
        """
        Verify noisy small-n candidate is shrunk more than a steady large-n candidate.
        """
        rng = np.random.default_rng(101)
        rows = []
        # 25 background peers with moderate skill dispersion so tau2 > 0.
        for j in range(25):
            skill = rng.normal(-0.02, 0.02)
            for q in range(80):
                ex = skill + rng.normal(0.0, 0.04)
                rows.append(
                    {
                        "forecaster_id": f"bg_{j}",
                        "question_id": f"q{q}",
                        "probability": 0.5,
                        "outcome": int(q % 2),
                        "excess": ex,
                    }
                )
        # Steady candidate: n=100, mean_excess=+0.05, low sd.
        steady_ex = np.full(100, 0.05) + rng.normal(0.0, 0.01, size=100)
        steady_ex -= steady_ex.mean() - 0.05
        for q in range(100):
            rows.append(
                {
                    "forecaster_id": "steady",
                    "question_id": f"q{q}",
                    "probability": 0.6,
                    "outcome": int(q % 2),
                    "excess": float(steady_ex[q]),
                }
            )
        # Noisy small-n gambler: n=20, same mean_excess=+0.05, huge sd.
        gambler_ex = np.array([0.35, -0.25] * 10)
        for q in range(20):
            rows.append(
                {
                    "forecaster_id": "gambler",
                    "question_id": f"q{q}",
                    "probability": 1.0 if q % 2 == 0 else 0.0,
                    "outcome": int(q % 2),
                    "excess": float(gambler_ex[q]),
                }
            )
        lb, summary = fsu.fit_empirical_bayes_leaderboard(
            pd.DataFrame(rows), min_questions=20, n_boot=300, seed=101
        )
        self.assertGreater(summary["tau"], 0.005)
        steady_row = lb.loc[lb["forecaster_id"] == "steady"].iloc[0]
        gambler_row = lb.loc[lb["forecaster_id"] == "gambler"].iloc[0]
        self.assertAlmostEqual(
            steady_row["mean_excess"], gambler_row["mean_excess"], places=6
        )
        self.assertGreater(
            steady_row["eb_shrinkage_weight"], gambler_row["eb_shrinkage_weight"]
        )
        self.assertGreater(steady_row["eb_excess"], gambler_row["eb_excess"])


class Test_split_by_years(unittest.TestCase):
    """
    Test strict chronological separation with zero look-ahead leakage.
    """

    def test1(self) -> None:
        """
        Verify boundary-spanning questions are purged from training.
        """
        df = pd.DataFrame(
            [
                {
                    "forecaster_id": "f1",
                    "question_id": "q_train_clean",
                    "tournament_year": 1,
                    "question_open_date": pd.Timestamp("2011-09-01"),
                    "resolution_date": pd.Timestamp("2012-05-01"),
                },
                {
                    "forecaster_id": "f1",
                    "question_id": "q_boundary_leak",
                    "tournament_year": 1,
                    "question_open_date": pd.Timestamp("2012-03-01"),
                    "resolution_date": pd.Timestamp("2012-09-01"),
                },
                {
                    "forecaster_id": "f1",
                    "question_id": "q_test_clean",
                    "tournament_year": 2,
                    "question_open_date": pd.Timestamp("2012-07-01"),
                    "resolution_date": pd.Timestamp("2012-11-01"),
                },
            ]
        )
        tr, te = fsu.split_by_years(df, [1], [2])
        self.assertEqual(set(tr["question_id"]), {"q_train_clean"})
        self.assertEqual(set(te["question_id"]), {"q_test_clean"})
        self.assertLess(tr["resolution_date"].max(), te["question_open_date"].min())


class Test_simulate_selection_and_power(unittest.TestCase):
    """
    Test synthetic selection optimism, null FPR calibration, and power monotonicity.
    """

    def test1(self) -> None:
        """
        Verify null optimism, FPR inflation without correction, and max-t control.
        """
        null_df = fsu.simulate_selection_and_power(
            pool_sizes=(10, 100),
            history_lengths=(30,),
            skill_sd=0.0,
            shared_error_fraction=0.0,
            n_reps=250,
            n_boot=200,
            seed=605,
        )
        row_10 = null_df.loc[null_df["candidates"] == 10].iloc[0]
        row_100 = null_df.loc[null_df["candidates"] == 100].iloc[0]
        # Under zero skill, true winner gain is 0 and optimism grows with N.
        self.assertAlmostEqual(row_100["mean_true_winner_gain"], 0.0, places=12)
        self.assertGreater(
            row_100["mean_selection_optimism"], row_10["mean_selection_optimism"]
        )
        # Unadjusted FPR inflates dramatically at N=100; max-t stays near alpha=0.05.
        self.assertGreater(row_100["unadj_reject_rate"], 0.50)
        self.assertLessEqual(row_100["maxt_reject_rate"], 0.12)
        self.assertLessEqual(row_100["bonf_reject_rate"], 0.12)

    def test2(self) -> None:
        """
        Verify max-t detection power increases with resolved question count under real skill.
        """
        pwr_df = fsu.simulate_selection_and_power(
            pool_sizes=(50,),
            history_lengths=(20, 150),
            skill_sd=0.012,
            shared_error_fraction=0.0,
            n_reps=120,
            n_boot=150,
            seed=605,
        )
        p20 = pwr_df.loc[pwr_df["training_questions"] == 20].iloc[0]
        p150 = pwr_df.loc[pwr_df["training_questions"] == 150].iloc[0]
        self.assertGreater(p150["maxt_reject_rate"], p20["maxt_reject_rate"])


if __name__ == "__main__":
    unittest.main()
