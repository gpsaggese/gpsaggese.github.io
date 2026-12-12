"""Core unit checks for `forecast_skill_utils.py`."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import forecast_skill_utils as fsu


class TestForecastSkillUtils(unittest.TestCase):
    def test_scoring_and_crowd_excess(self) -> None:
        # Exact Brier and Murphy (1973) identity.
        self.assertAlmostEqual(fsu.compute_brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(fsu.compute_brier_score([0.5, 0.5], [1, 0]), 0.25)
        rng = np.random.default_rng(123)
        p = rng.choice([0.1, 0.3, 0.7, 0.9], size=200)
        y = rng.binomial(1, p)
        dec = fsu.murphy_decomposition(p, y, n_bins=None)
        self.assertAlmostEqual(dec["brier"], dec["reliability"] - dec["resolution"] + dec["uncertainty"], places=12)
        # Leave-one-out peer crowd excess and min_crowd filtering.
        rows = [{"forecaster_id": f"f{i}", "question_id": "q1", "probability": 0.9 if i == 0 else 0.5, "outcome": 1} for i in range(12)]
        rows += [{"forecaster_id": f"f{i}", "question_id": "q2", "probability": 0.5, "outcome": 0} for i in range(5)]
        paired = fsu.compute_crowd_excess(pd.DataFrame(rows), min_crowd=10)
        self.assertEqual(set(paired["question_id"]), {"q1"})
        f0 = paired.loc[paired["forecaster_id"] == "f0"].iloc[0]
        self.assertAlmostEqual(f0["crowd_prob"], 0.5, places=12)
        self.assertAlmostEqual(f0["excess"], 0.24, places=12)

    def test_n_eff_and_empirical_bayes(self) -> None:
        rng = np.random.default_rng(77)
        # Identical candidates -> N_eff = 1; independent N > n_q stays debiased near N.
        shared = rng.normal(0.0, 0.1, size=50)
        df_dup = pd.DataFrame([{"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": shared[q]} for c in range(10) for q in range(50)])
        self.assertAlmostEqual(fsu.estimate_effective_candidates(df_dup, [f"f{c}" for c in range(10)])["n_eff"], 1.0, places=6)
        mat = rng.normal(size=(40, 120))
        df_ind = pd.DataFrame([{"question_id": f"q{q}", "forecaster_id": f"f{c}", "excess": mat[q, c]} for c in range(120) for q in range(40)])
        self.assertGreater(fsu.estimate_effective_candidates(df_ind, [f"f{c}" for c in range(120)])["n_eff"], 90.0)
        # EB shrinks noisy small-n gambler more than steady large-n candidate with identical raw mean.
        rows = [
            {"forecaster_id": f"bg{j}", "question_id": f"q{q}", "probability": 0.5, "outcome": q % 2, "excess": float(rng.normal(-0.02, 0.02) + rng.normal(0.0, 0.04))}
            for j in range(25) for q in range(80)
        ]
        steady_ex = rng.normal(0.05, 0.01, size=100)
        steady_ex -= steady_ex.mean() - 0.05
        rows += [{"forecaster_id": "steady", "question_id": f"q{q}", "probability": 0.6, "outcome": q % 2, "excess": float(steady_ex[q])} for q in range(100)]
        rows += [{"forecaster_id": "gambler", "question_id": f"q{q}", "probability": float(q % 2 == 0), "outcome": q % 2, "excess": 0.35 if q % 2 == 0 else -0.25} for q in range(20)]
        lb, summary = fsu.fit_empirical_bayes_leaderboard(pd.DataFrame(rows), min_questions=20, n_boot=200, seed=101)
        self.assertGreater(summary["tau"], 0.005)
        steady = lb.loc[lb["forecaster_id"] == "steady"].iloc[0]
        gambler = lb.loc[lb["forecaster_id"] == "gambler"].iloc[0]
        self.assertGreater(steady["eb_shrinkage_weight"], gambler["eb_shrinkage_weight"])
        self.assertGreater(steady["eb_excess"], gambler["eb_excess"])

    def test_chronological_split_no_leakage(self) -> None:
        df = pd.DataFrame([
            {"forecaster_id": "f1", "question_id": "q_tr", "tournament_year": 1, "question_open_date": pd.Timestamp("2011-09-01"), "resolution_date": pd.Timestamp("2012-05-01")},
            {"forecaster_id": "f1", "question_id": "q_leak", "tournament_year": 1, "question_open_date": pd.Timestamp("2012-03-01"), "resolution_date": pd.Timestamp("2012-09-01")},
            {"forecaster_id": "f1", "question_id": "q_te", "tournament_year": 2, "question_open_date": pd.Timestamp("2012-07-01"), "resolution_date": pd.Timestamp("2012-11-01")},
        ])
        tr, te = fsu.split_by_years(df, [1], [2])
        self.assertEqual(set(tr["question_id"]), {"q_tr"})
        self.assertEqual(set(te["question_id"]), {"q_te"})
        self.assertLess(tr["resolution_date"].max(), te["question_open_date"].min())

    def test_selection_null_fpr_and_power(self) -> None:
        null_df = fsu.simulate_selection_and_power(pool_sizes=(10, 100), history_lengths=(30,), skill_sd=0.0, n_reps=200, n_boot=150, seed=605)
        r10, r100 = null_df.iloc[0], null_df.iloc[1]
        self.assertGreater(r100["mean_selection_optimism"], r10["mean_selection_optimism"])
        self.assertGreater(r100["unadj_reject_rate"], 0.50)
        self.assertLessEqual(r100["maxt_reject_rate"], 0.12)
        pwr = fsu.simulate_selection_and_power(pool_sizes=(50,), history_lengths=(20, 150), skill_sd=0.012, n_reps=120, n_boot=150, seed=605)
        self.assertGreater(pwr.iloc[1]["maxt_reject_rate"], pwr.iloc[0]["maxt_reject_rate"])

    def test_irt_extremizer_and_domain_transfer(self) -> None:
        # 2PL Brier-IRT eliminates easy-question cherry-picking bias and recovers difficulty.
        res = fsu.simulate_difficulty_confound(n_forecasters=100, n_questions=160, skill_sd=0.015, cherry_pick_strength=2.5, seed=605)
        cmp = res["comparison"].set_index("method")
        self.assertGreater(cmp.loc["Proper Brier 2PL-IRT", "spearman_vs_true_skill"], cmp.loc["Raw Brier (unadjusted)", "spearman_vs_true_skill"] + 0.30)
        self.assertGreater(res["question_difficulty_spearman"], 0.60)
        # Baron et al. extremizer recovers a > 1 and lowers Brier on under-confident forecasts.
        rng = np.random.default_rng(7)
        true_q = rng.choice([0.1, 0.9], size=300)
        y = rng.binomial(1, true_q)
        p_under = 0.5 + 0.4 * (true_q - 0.5)
        a_hat = fsu.fit_extremizer(p_under, y)
        self.assertGreater(a_hat, 1.5)
        self.assertLess(fsu.compute_brier_score(fsu.apply_extremizer(p_under, a_hat), y), fsu.compute_brier_score(p_under, y))
        # Domain classifier & cross-domain transfer recover shared latent skill.
        self.assertEqual(fsu.classify_question_domain("Crude oil $115", "Brent price"), "Economics & Markets")
        domains = ("Politics & Diplomacy", "Security & Conflict", "Economics & Markets")
        dmap = {f"q{d}_{i}": dom for d, dom in enumerate(domains) for i in range(40)}
        skill_w = np.linspace(0.1, 1.0, 35)
        rows = []
        for qid in dmap:
            qt = rng.choice([0.15, 0.85])
            yq = int(rng.binomial(1, qt))
            for u, w in enumerate(skill_w):
                rows.append({"forecaster_id": f"u{u:02d}", "question_id": qid, "probability": float(np.clip(0.5 + w * (qt - 0.5) + rng.normal(0.0, 0.04), 0.01, 0.99)), "outcome": yq})
        tr = fsu.evaluate_cross_domain_transfer(pd.DataFrame(rows), dmap, min_per_domain=15, min_crowd=10)
        self.assertTrue((tr["spearman_rho"] > 0.50).all())


if __name__ == "__main__":
    unittest.main()
