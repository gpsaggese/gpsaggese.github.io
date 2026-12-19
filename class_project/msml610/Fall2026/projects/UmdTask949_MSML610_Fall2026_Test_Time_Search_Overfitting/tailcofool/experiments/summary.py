"""Write the small summary tables that the notebooks read.

The experiment scripts leave their full outputs under results/, which is too
large for Git. This script copies the rows behind the headline numbers into
results_summary/ as CSV files. It computes nothing new: every value is read from
a table that an experiment script wrote.

  python -m tailcofool.experiments.summary
"""

import argparse

import pandas as pd

from . import common
from . import h3_panels as h3

OUT = common.ROOT / "results_summary"
QS = [0.9, 0.95]
BUDGET_N = 25
# The file with the per-pair detail kept for the worked example.
DETAIL_FILE = "weaver_math500_8b"
H3_RUNS = {"h3_panels": 0, "h3_panels_seed1": 1}
H3_OUTCOME = "gain_best25"

# H0 methods kept, with the names used in the notebooks.
H0_METHODS = {
    "first_sample": "first sample",
    "majority_vote@M": "majority vote over all candidates",
    "best_single_orm_prm_avg_crossfit": "best single verifier (cross-fitted)",
    "all_orm_rank_mean": "rank mean of outcome models",
    "all_orm_prm_avg_rank_mean": "rank mean of outcome and process models",
    "pass@N": "pass@N (oracle)",
}
H0_NS = [1, 4, 8, 16, 25, 100]
H4_COLS = [
    "acc25",
    "acc25_lo",
    "acc25_hi",
    "diff_vs_logreg_all",
    "diff_vs_logreg_all_lo",
    "diff_vs_logreg_all_hi",
    "diff_vs_best_single_calib",
    "diff_vs_best_single_calib_lo",
    "diff_vs_best_single_calib_hi",
    "diff_vs_cd",
    "diff_vs_cd_lo",
    "diff_vs_cd_hi",
    "diff_vs_logreg_cd_k5",
    "diff_vs_logreg_cd_k5_lo",
    "diff_vs_logreg_cd_k5_hi",
]


def h0_table(res):
    """Accuracy of the kept methods and the gap of the best single verifier over each of them."""
    gap = f"gap_vs_crossfit_mixed@{BUDGET_N}"
    cols = {f"acc@{n}": f"acc_{n}" for n in H0_NS}
    cols |= {
        f"acc@{BUDGET_N}_lo": f"acc_{BUDGET_N}_lo",
        f"acc@{BUDGET_N}_hi": f"acc_{BUDGET_N}_hi",
        gap: "single_minus_method",
        gap + "_lo": "single_minus_method_lo",
        gap + "_hi": "single_minus_method_hi",
    }
    out = res[res.method.isin(H0_METHODS)][["file", "method", *cols]]
    out = out.rename(columns=cols)
    out["method"] = out["method"].map(H0_METHODS)
    return out.reset_index(drop=True)


def h1_table(atlas, pairs):
    """Co-fooling of each unordered pair with one score per verifier, at the tail levels in QS.

    `pairs` lists the pairs and their kinds (columns a, b, kind); the atlas holds both directions.
    """
    keep = [
        "file",
        "a",
        "b",
        "kind",
        "q",
        "n_tail",
        "lam",
        "lift_ind",
        "lift_ind_lo",
        "lift_ind_hi",
        "rho_z",
        "lam_gauss_matched",
        "excess_matched",
        "excess_matched_lo",
        "excess_matched_hi",
        "lam_gauss_cal",
        "excess_cal",
        "excess_cal_lo",
        "excess_cal_hi",
        "reliable",
    ]
    out = atlas[atlas.q.isin(QS)].merge(
        pairs[["a", "b", "kind"]].drop_duplicates(),
        left_on=["selector", "evaluator"],
        right_on=["a", "b"],
    )
    return out[keep].sort_values(["q", "a", "b"]).reset_index(drop=True)


def h2_table(sens):
    """Mean lift per contrast with one score per verifier, and its range when one lineage is left out."""
    key = ["q", "contrast"]
    full = sens[sens.omitted == "none"].set_index(key)
    drop = sens[sens.omitted != "none"].groupby(key).mean_lift
    cols = ["n_pairs", "n_files", "mean_lift", "mean_excess", "mean_excess_cal"]
    out = full[cols].copy()
    out["lift_min"] = drop.min()
    out["lift_max"] = drop.max()
    return out.reset_index()


def h3_table(corr, diff, seed):
    """Residual Spearman correlation of the joint tail and of the global predictor with the panel gain."""
    kind = "partial_spearman"
    c = corr[(corr.kind == kind) & (corr.outcome == H3_OUTCOME)]
    c = c.set_index("predictor")
    d = diff[
        (diff.kind == kind)
        & (diff.outcome == H3_OUTCOME)
        & (diff["global"] == h3.GLOBAL_PRIMARY)
    ].set_index("tail")
    row = {"file": corr.file.iloc[0], "seed": seed}
    for name, pred in (
        ("joint", h3.TAIL_PRIMARY),
        ("global", h3.GLOBAL_PRIMARY),
    ):
        row |= {
            f"rho_{name}": c.loc[pred, "rho"],
            f"rho_{name}_lo": c.loc[pred, "lo"],
            f"rho_{name}_hi": c.loc[pred, "hi"],
        }
    row |= {
        "abs_diff": d.loc[h3.TAIL_PRIMARY, "abs_diff"],
        "abs_diff_lo": d.loc[h3.TAIL_PRIMARY, "lo"],
        "abs_diff_hi": d.loc[h3.TAIL_PRIMARY, "hi"],
        "n_panels": d.loc[h3.TAIL_PRIMARY, "n_panels"],
    }
    return row


def heldout_table(held, seed):
    """Medians over the split directions, and the number of directions the joint tail wins."""
    g = held.groupby(["file", "reference"])
    out = g[
        ["eligible", "rho_joint", "rho_pair", "rho_global", "delta"]
    ].median()
    out["joint_wins"] = g.joint_win.sum()
    out["pair_wins"] = g.pair_win.sum()
    out["comparisons"] = g.size()
    out = out.reset_index()
    out.insert(0, "seed", seed)
    return out


def build(out=OUT):
    res = common.RESULTS
    step2 = res / "step2_pairs"
    tables = {
        "h0_herding": h0_table(
            pd.read_parquet(res / "h0_herding" / "h0_results.parquet")
        ),
        "h2_contrasts": h2_table(
            pd.read_parquet(res / "h2_mechanism" / "lineage_sensitivity.parquet")
        ),
        "h4_subset": pd.read_parquet(res / "h4_selection" / "subset.parquet"),
        "pairs_shuffle": pd.read_csv(step2 / "shuffle_groups.csv"),
        "pairs_endorsement": pd.read_csv(step2 / "pick_groups.csv"),
        "pairs_prediction": pd.read_csv(step2 / "prediction_mae.csv"),
    }
    h1, h3_rows, h4 = [], [], []
    for f in common.FILES:
        shuffle = pd.read_parquet(step2 / f"{f}_shuffle.parquet")
        atlas = pd.read_parquet(res / "h1_atlas" / f"{f}_pairs.parquet")
        h1.append(h1_table(atlas, shuffle))
        for run, seed in H3_RUNS.items():
            corr = pd.read_parquet(res / run / f"{f}_correlations.parquet")
            diff = pd.read_parquet(res / run / f"{f}_tail_vs_global.parquet")
            h3_rows.append(h3_table(corr, diff, seed))
        methods = pd.read_parquet(res / "h4_selection" / f"{f}_methods.parquet")
        h4.append(methods[["file", "budget", "method", *H4_COLS]])
        if f == DETAIL_FILE:
            picks = pd.read_parquet(step2 / f"{f}_picks.parquet")
            tables["pairs_endorsement_detail"] = picks[picks.n == BUDGET_N]
            tables["pairs_shuffle_detail"] = shuffle[shuffle.n == BUDGET_N]
    tables["h1_pairs"] = pd.concat(h1, ignore_index=True)
    tables["h3_panels"] = pd.DataFrame(h3_rows)
    tables["h3_heldout"] = pd.concat(
        [
            heldout_table(pd.read_parquet(res / run / "heldout.parquet"), seed)
            for run, seed in H3_RUNS.items()
        ],
        ignore_index=True,
    )
    tables["h4_selection"] = pd.concat(h4, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in sorted(tables.items()):
        path = out / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.6g")
        print(f"wrote {path.relative_to(common.ROOT)} ({len(table)} rows)")
    return tables


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    build()


if __name__ == "__main__":
    main()
