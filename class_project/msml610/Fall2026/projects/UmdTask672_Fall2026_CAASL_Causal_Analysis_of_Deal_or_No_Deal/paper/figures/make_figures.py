"""Rebuild the paper figures from the evidence CSV files."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    """Write the robustness and matching figures beside this script."""
    output = Path(__file__).resolve().parent
    evidence = output.parent / "evidence"
    robustness = pd.read_csv(evidence / "robustness_checks.csv")
    continuous = robustness.loc[robustness.tested_variable.ne("prior_loss")].copy()
    labels = {
        "original_previous_EV": "Previous EV change",
        "control_board_uncertainty": "Board uncertainty control",
        "control_uncertainty_and_history": "Uncertainty and history",
        "winsorize_extreme_EV_changes": "Clipped EV changes",
        "later_actual_rounds": "Later actual rounds",
    }
    y = np.arange(len(continuous))
    values = continuous.odds_ratio.to_numpy()
    errors = np.vstack([values - continuous.or_ci_lower_95, continuous.or_ci_upper_95 - values])
    fig, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    axis.errorbar(values, y, xerr=errors, fmt="o", capsize=4)
    axis.axvline(1, color="gray", linestyle=":")
    axis.set_yticks(y, [labels[name] for name in continuous["check"]])
    axis.invert_yaxis()
    axis.set_xlabel("Odds ratio per ten percentage points of previous EV change")
    axis.set_title("Conditional associations with 95% show-clustered intervals")
    fig.savefig(output / "robustness.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    matching = pd.read_csv(evidence / "matched_summary.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    axes[0].bar(["After loss", "After nonloss"], [
        matching.matched_loss_deal_rate * 100, matching.matched_nonloss_deal_rate * 100,
    ])
    axes[0].set_ylabel("Acceptance (%)")
    axes[0].set_title("Matched observed decisions")
    difference = matching.difference_loss_minus_nonloss * 100
    error = np.array([[difference - matching.bootstrap_ci_lower_95 * 100],
                      [matching.bootstrap_ci_upper_95 * 100 - difference]])
    axes[1].errorbar([difference], [0], xerr=error, fmt="o", capsize=4)
    axes[1].axvline(0, color="gray", linestyle=":")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Loss minus nonloss (percentage points)")
    axes[1].set_title("Exploratory 95% interval")
    fig.savefig(output / "matching.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
