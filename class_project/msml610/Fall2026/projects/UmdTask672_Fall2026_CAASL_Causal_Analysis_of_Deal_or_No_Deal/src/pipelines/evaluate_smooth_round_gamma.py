"""Evaluate a smooth, round-dependent gamma rule on held-out shows.

Uses the existing long-format risk_decisions.csv (13 gamma predictions per decision).
Gamma(round) = intercept + slope * normalized_round, clipped to observed gamma grid.
Predictions use the closest available gamma. No causal interpretation.
"""
import argparse
from pathlib import Path
from src.pipelines.evaluate_humans import parse_pipeline_args, write_pipeline_metadata
import numpy as np
import pandas as pd

REQUIRED = {"show_id", "round", "gamma", "actual_deal", "predicted_deal"}

def prepare(df):
    missing = REQUIRED - set(df)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError("Missing required values")
    if df.duplicated(["show_id", "round", "gamma"]).any():
        raise ValueError("Duplicate show/round/gamma rows")
    if not df.actual_deal.isin([0, 1]).all() or not df.predicted_deal.isin([0, 1]).all():
        raise ValueError("Choices must be 0/1")
    gammas = np.sort(df.gamma.unique())
    if not np.isclose(gammas, 0).any():
        raise ValueError("Gamma grid must contain 0")
    per_decision = df.groupby(["show_id", "round"])
    if not per_decision.gamma.nunique().eq(len(gammas)).all():
        raise ValueError("Incomplete gamma grid for some decisions")
    if not per_decision.actual_deal.nunique().eq(1).all():
        raise ValueError("Actual decision varies across gamma")
    return df, gammas

def score(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sensitivity = tp/(tp+fn) if tp+fn else np.nan
    specificity = tn/(tn+fp) if tn+fp else np.nan
    balanced = (sensitivity+specificity)/2 if np.isfinite(sensitivity) and np.isfinite(specificity) else np.nan
    return dict(n_decisions=len(y), n_deals=int(y.sum()), agreement_rate=float((y==pred).mean()),
                balanced_accuracy=balanced, deal_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                deal_precision=tp/(tp+fp) if tp+fp else 0.,
                deal_recall=sensitivity, true_deal=tp, true_no_deal=tn,
                false_deal=fp, missed_deal=fn)

def choose_predictions(df, gammas, intercept, slope):
    # Each decision has a gamma-specific prediction. Select nearest gamma to
    # intercept + slope * normalized actual round, clipped to available range.
    target = np.clip(intercept + slope*df.round_scaled.to_numpy(), gammas[0], gammas[-1])
    nearest = gammas[np.abs(target[:, None] - gammas[None, :]).argmin(axis=1)]
    chosen = df.loc[np.isclose(df.gamma.to_numpy(), nearest, atol=1e-10)].copy()
    if chosen.duplicated(["show_id", "round"]).any():
        raise ValueError("More than one prediction selected per decision")
    return chosen

def fit(train, gammas, metric, slopes):
    rows = []
    for intercept in gammas:
        for slope in slopes:
            chosen = choose_predictions(train, gammas, intercept, slope)
            m = score(chosen.actual_deal, chosen.predicted_deal)
            rows.append(dict(intercept=float(intercept), slope=float(slope), **m))
    grid = pd.DataFrame(rows)
    valid = grid[np.isfinite(grid[metric])].copy()
    if valid.empty:
        raise ValueError(f"Metric {metric} undefined for training data")
    # Tie-break toward simpler, smaller-absolute-gamma models.
    best = valid.sort_values([metric, "slope", "intercept"],
                             ascending=[False, True, True])
    max_score = best[metric].max()
    tied = best[np.isclose(best[metric], max_score, atol=1e-12, rtol=0)].copy()
    tied["abs_slope"] = tied.slope.abs()
    tied["abs_intercept"] = tied.intercept.abs()
    winner = tied.sort_values(["abs_slope", "abs_intercept", "intercept", "slope"]).iloc[0]
    return winner, grid

def split_shows(df: pd.DataFrame, seed: int, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the existing seeded show split for evaluation and its audit record."""
    shows = np.array(sorted(df.show_id.unique()))
    if len(shows) < 5:
        raise ValueError("Need at least five shows")
    rng = np.random.default_rng(seed)
    rng.shuffle(shows)
    n_test = max(1, min(len(shows)-1, round(len(shows)*test_fraction)))
    test_ids = set(shows[:n_test])
    train = df.loc[~df.show_id.isin(test_ids)]
    test = df.loc[df.show_id.isin(test_ids)]
    return train, test

def evaluate(df, gammas, metric, seed, test_fraction, slopes):
    train, test = split_shows(df, seed, test_fraction)
    min_round, max_round = train["round"].min(), train["round"].max()
    span = max_round - min_round
    train = train.assign(round_scaled=(train["round"] - min_round) / span if span > 0 else 0.)
    test = test.assign(round_scaled=(test["round"] - min_round) / span if span > 0 else 0.)
    winner, grid = fit(train, gammas, metric, slopes)
    fixed, _ = fit(train, gammas, metric, np.array([0.]))
    rules = [
        ("risk_neutral", 0., 0.),
        ("fixed_gamma", float(fixed.intercept), 0.),
        ("smooth_round_gamma", float(winner.intercept), float(winner.slope)),
    ]
    results = []
    for name, intercept, slope in rules:
        selected = choose_predictions(test, gammas, intercept, slope)
        results.append(dict(model=name, intercept=intercept, slope=slope,
                            **score(selected.actual_deal, selected.predicted_deal)))
    return pd.DataFrame(results), grid, dict(seed=seed, train_shows=train.show_id.nunique(),
                                             test_shows=test.show_id.nunique(),
                                             selection_metric=metric,
                                             selected_intercept=float(winner.intercept),
                                             selected_slope=float(winner.slope),
                                             fixed_gamma=float(fixed.intercept))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", default="outputs/smooth_round_gamma", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=.3)
    parser.add_argument("--metric", choices=["balanced_accuracy", "deal_f1", "agreement_rate"], default="balanced_accuracy")
    parser.add_argument("--slope-step", type=float, default=.05)
    args = parse_pipeline_args(parser)
    if not 0 < args.test_fraction < 1 or not 0 < args.slope_step <= .3:
        parser.error("Require 0 < test-fraction < 1 and 0 < slope-step <= .3")
    df, gammas = prepare(pd.read_csv(args.input))
    # Slope range lets risk preference increase or decrease across actual rounds.
    slopes = np.unique(np.round(np.arange(-.6, .600001, args.slope_step), 8))
    comparison, grid, selected = evaluate(df, gammas, args.metric, args.seed, args.test_fraction, slopes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir/"test_model_comparison.csv", index=False)
    grid.to_csv(args.output_dir/"train_parameter_grid.csv", index=False)
    pd.DataFrame([selected]).to_csv(args.output_dir/"model_selection.csv", index=False)
    train, test = split_shows(df, args.seed, args.test_fraction)
    write_pipeline_metadata(args.output_dir, {
        **vars(args), "pipeline": "evaluate_smooth_round_gamma",
        "resolved": {"gammas": gammas.tolist(), "slopes": slopes.tolist(),
        "round_min": float(train["round"].min()), "round_max": float(train["round"].max()),
        "tie_atol": 1e-12, "tie_rtol": 0},
    }, [args.input], pd.concat([
        train[["show_id", "round"]].drop_duplicates().assign(split="train"),
        test[["show_id", "round"]].drop_duplicates().assign(split="test"),
    ], ignore_index=True))
    print("Training selection:", selected)
    print("\nHELD-OUT RESULTS")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved four CSV files (three result tables and sample IDs) to", args.output_dir)

if __name__ == "__main__":
    main()
