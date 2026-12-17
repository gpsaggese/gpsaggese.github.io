"""Descriptive show-level and game-stage analysis of risk-grid predictions.

Requires outputs/risk_baseline/risk_decisions.csv from evaluate_risk.py.
No changes to the existing baseline or risk strategy are needed.
"""
import argparse
from pathlib import Path
from src.pipelines.evaluate_humans import parse_pipeline_args, write_pipeline_metadata

import numpy as np
import pandas as pd

REQUIRED = {"show_id", "round", "gamma", "actual_deal", "predicted_deal", "agreement"}


def metrics(df):
    a = df["actual_deal"].to_numpy(dtype=int)
    p = df["predicted_deal"].to_numpy(dtype=int)
    tp = int(((a == 1) & (p == 1)).sum())
    tn = int(((a == 0) & (p == 0)).sum())
    fp = int(((a == 0) & (p == 1)).sum())
    fn = int(((a == 1) & (p == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    balanced = (recall + specificity) / 2 if np.isfinite(recall) and np.isfinite(specificity) else np.nan
    return {"n_decisions": len(df), "n_actual_deals": int(a.sum()),
            "actual_deal_rate": float(a.mean()), "predicted_deal_rate": float(p.mean()),
            "agreement_rate": float((a == p).mean()), "balanced_accuracy": balanced,
            "deal_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "true_deal": tp, "true_no_deal": tn, "false_deal": fp, "missed_deal": fn}


def analyze(input_csv: Path, output_dir: Path, min_decisions: int = 5):
    if min_decisions < 1:
        raise ValueError("min_decisions must be >= 1")
    df = pd.read_csv(input_csv)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or df[list(REQUIRED)].isna().any().any():
        raise ValueError("Input cannot be empty or contain missing required fields")
    if not df["actual_deal"].isin([0, 1]).all() or not df["predicted_deal"].isin([0, 1]).all():
        raise ValueError("Decisions must be binary")
    if df.duplicated(["show_id", "round", "gamma"]).any():
        raise ValueError("Duplicate show/round/gamma rows")
    # Every gamma must evaluate the exact same decisions and actual choices.
    counts = df.groupby(["show_id", "round"], dropna=False).agg(
        n_gamma=("gamma", "nunique"), n_actual=("actual_deal", "nunique"))
    gammas = np.sort(df["gamma"].unique())
    if (counts["n_gamma"] != len(gammas)).any() or (counts["n_actual"] != 1).any():
        raise ValueError("Gamma grids or actual decisions differ between observations")
    if not (df["agreement"].astype(str).str.lower().isin(["true", "false", "0", "1"])).all():
        raise ValueError("Invalid agreement values")
    if not np.array_equal(df["actual_deal"].to_numpy() == df["predicted_deal"].to_numpy(),
                          df["agreement"].astype(str).str.lower().isin(["true", "1"]).to_numpy()):
        raise ValueError("Agreement values disagree with predictions")
    output_dir.mkdir(parents=True, exist_ok=True)

    # In each show, rank observed decision rounds; thirds refer to observed decisions,
    # not to a fixed game-wide number of rounds.
    unique_rounds = df[["show_id", "round"]].drop_duplicates().sort_values(["show_id", "round"])
    unique_rounds["round_rank"] = unique_rounds.groupby("show_id").cumcount()
    unique_rounds["show_n_rounds"] = unique_rounds.groupby("show_id")["round"].transform("size")
    fraction = (unique_rounds["round_rank"] + 0.5) / unique_rounds["show_n_rounds"]
    unique_rounds["stage"] = pd.cut(fraction, bins=[0, 1 / 3, 2 / 3, 1],
                                     labels=["early", "middle", "late"], include_lowest=True)
    df = df.merge(unique_rounds, on=["show_id", "round"], validate="many_to_one")

    stage_rows = []
    for (stage, gamma), group in df.groupby(["stage", "gamma"], observed=True, sort=True):
        stage_rows.append({"stage": str(stage), "gamma": gamma, "n_shows": group["show_id"].nunique(), **metrics(group)})
    stage_df = pd.DataFrame(stage_rows)
    stage_df.to_csv(output_dir / "risk_by_stage.csv", index=False)

    show_rows = []
    for (show_id, gamma), group in df.groupby(["show_id", "gamma"], sort=True):
        show_rows.append({"show_id": show_id, "gamma": gamma, **metrics(group)})
    show_df = pd.DataFrame(show_rows)
    show_df.to_csv(output_dir / "risk_by_show_gamma.csv", index=False)

    # Descriptive within-show fit; agreement is misleading when all choices are No Deal.
    # Report every tied gamma, and label estimates with limited decisions as exploratory.
    best_rows = []
    for show_id, group in show_df.groupby("show_id", sort=True):
        best_score = group["agreement_rate"].max()
        tied = group[np.isclose(group["agreement_rate"], best_score, atol=1e-12, rtol=0)]
        n = int(group["n_decisions"].iloc[0])
        n_deals = int(group["n_actual_deals"].iloc[0])
        best_rows.append({"show_id": show_id, "n_decisions": n, "n_actual_deals": n_deals,
                          "best_agreement": best_score, "n_tied_gammas": len(tied),
                          "best_gamma_min": tied["gamma"].min(),
                          "best_gamma_max": tied["gamma"].max(),
                          "best_gammas": ";".join(f"{x:.2f}" for x in tied["gamma"]),
                          "enough_decisions_flag": n >= min_decisions,
                          "has_both_choice_types": 0 < n_deals < n,
                          "interpretation": "exploratory only; not an individual risk estimate"})
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(output_dir / "risk_best_gamma_by_show.csv", index=False)

    write_pipeline_metadata(output_dir, {
        "pipeline": "analyze_risk_patterns", "input": input_csv,
        "output_dir": output_dir, "min_decisions": min_decisions,
        "resolved": {"gammas": gammas.tolist(), "stage_bins": [0, 1 / 3, 2 / 3, 1],
        "tie_atol": 1e-12, "tie_rtol": 0, "seed": None},
    }, [input_csv], unique_rounds[["show_id", "round"]].assign(split="full_sample"))
    print(f"Analyzed {df[['show_id', 'round']].drop_duplicates().shape[0]} decisions "
          f"across {df['show_id'].nunique()} shows and {len(gammas)} gamma values")
    print("\nStage-level results (balanced accuracy undefined when a stage has only one choice class):")
    print(stage_df[["stage", "gamma", "agreement_rate", "balanced_accuracy", "deal_f1"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nShows with tied best gamma: {(best_df['n_tied_gammas'] > 1).sum()} / {len(best_df)}")
    print(f"Shows with both Deal and No Deal: {best_df['has_both_choice_types'].sum()} / {len(best_df)}")
    print(f"\nSaved four CSV files (three result tables and sample IDs) to {output_dir}")
    return stage_df, show_df, best_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/risk_baseline/risk_decisions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/risk_patterns"))
    parser.add_argument("--min-decisions", type=int, default=5)
    args = parse_pipeline_args(parser)
    analyze(args.input, args.output_dir, args.min_decisions)


if __name__ == "__main__":
    main()
