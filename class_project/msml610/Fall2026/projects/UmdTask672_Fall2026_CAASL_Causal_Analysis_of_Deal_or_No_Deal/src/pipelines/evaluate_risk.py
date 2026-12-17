"""Compare fixed CRRA risk benchmarks with the audited baseline sample.

Run from the project root:
    python -m src.pipelines.evaluate_risk --run-dir outputs/runs/<RUN_ID>
"""
import argparse
from pathlib import Path
from src.pipelines.evaluate_humans import parse_pipeline_args, write_pipeline_metadata
import pandas as pd
import numpy as np

from src.pipelines.evaluate_humans import load_audited_run
from src.strategies.risk_strategy import parse_board, certainty_equivalent

GAMMAS = tuple(round(i * 0.05, 2) for i in range(-6, 7))


def evaluate(run_dir: Path, out_dir: Path, wealth_offset: float, gammas=GAMMAS):
    features, config = load_audited_run(run_dir)
    required = {"show_id", "round", "board_list", "board_ev", "bank_offer", "decision"}
    if required - set(features.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(features.columns))}")
    if not features["decision"].isin([0, 1]).all():
        raise ValueError("decision must be 0 or 1")
    if not np.isfinite(wealth_offset) or wealth_offset <= 0:
        raise ValueError("wealth_offset must be positive")
    boards = [parse_board(v) for v in features["board_list"]]
    evs = np.array([b.mean() for b in boards])
    if not np.allclose(evs, features["board_ev"].to_numpy(dtype=float), rtol=0, atol=config["tol"]):
        raise ValueError("board_list and board_ev disagree")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    actual = features["decision"].to_numpy(dtype=int)
    offer = features["bank_offer"].to_numpy(dtype=float)
    for gamma in gammas:
        ce = np.array([certainty_equivalent(b, gamma, wealth_offset) for b in boards])
        prediction = (offer >= ce - config["tol"]).astype(int)
        agreement = prediction == actual
        for i, (_, r) in enumerate(features.iterrows()):
            rows.append({"show_id": r["show_id"], "round": r["round"],
                         "gamma": gamma, "wealth_offset": wealth_offset,
                         "actual_deal": int(actual[i]), "predicted_deal": int(prediction[i]),
                         "board_ev": evs[i], "bank_offer": offer[i],
                         "certainty_equivalent": ce[i], "agreement": bool(agreement[i])})
        tp = int(((actual == 1) & (prediction == 1)).sum())
        tn = int(((actual == 0) & (prediction == 0)).sum())
        fp = int(((actual == 0) & (prediction == 1)).sum())
        fn = int(((actual == 1) & (prediction == 0)).sum())
        sensitivity = tp / (tp + fn) if tp + fn else float("nan")
        specificity = tn / (tn + fp) if tn + fp else float("nan")
        balanced_accuracy = (sensitivity + specificity) / 2
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        summaries.append({"gamma": gamma, "wealth_offset": wealth_offset,
                          "n_decisions": len(features), "n_shows": features["show_id"].nunique(),
                          "agreement_rate": float(agreement.mean()),
                          "balanced_accuracy": balanced_accuracy,
                          "deal_precision": precision,
                          "deal_recall": sensitivity,
                          "deal_f1": f1,
                          "true_deal": tp, "true_no_deal": tn,
                          "false_deal": fp, "missed_deal": fn,
                          "predicted_deal_rate": float(prediction.mean()),
                          "actual_deal_rate": float(actual.mean()),
                          "accept_below_ce": int(((actual == 1) & (prediction == 0)).sum()),
                          "reject_at_or_above_ce": int(((actual == 0) & (prediction == 1)).sum())})
    detail = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    detail.to_csv(out_dir / "risk_decisions.csv", index=False)
    summary.to_csv(out_dir / "risk_summary.csv", index=False)
    write_pipeline_metadata(out_dir, {
        "pipeline": "evaluate_risk", "run_dir": run_dir, "output_dir": out_dir,
        "wealth_offset": wealth_offset, "gammas": list(gammas),
        "resolved": {"tol": config["tol"], "seed": config["seed"]},
    }, [run_dir / name for name in ("features.csv", "config.json", "manifest.json")],
        features[["show_id", "round"]].assign(split="full_sample"))
    print(summary[["gamma", "agreement_rate", "balanced_accuracy", "deal_f1",
                   "predicted_deal_rate", "actual_deal_rate"]].to_string(
                       index=False, float_format=lambda x: f"{x:.4f}"))
    for metric in ("agreement_rate", "balanced_accuracy", "deal_f1"):
        best = summary.loc[summary[metric].idxmax()]
        print(f"Best {metric}: gamma={best['gamma']:.2f}, value={best[metric]:.4f}")
    print(f"Always No Deal agreement: {(actual == 0).mean():.4f}")
    print(f"\nSaved results in {out_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path, help="Completed audited baseline run folder")
    parser.add_argument("--output-dir", default="outputs/risk_baseline", type=Path)
    parser.add_argument("--wealth-offset", default=1000.0, type=float,
                        help="Assumed utility offset; not observed wealth")
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parse_pipeline_args(parser)
    evaluate(args.run_dir, args.output_dir, args.wealth_offset, args.gammas)

if __name__ == "__main__":
    main()
