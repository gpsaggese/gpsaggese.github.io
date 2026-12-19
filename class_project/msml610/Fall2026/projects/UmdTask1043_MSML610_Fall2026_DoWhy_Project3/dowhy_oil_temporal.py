"""Retrospective stability of the shock-response estimates across periods."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from dowhy_oil_utils import (
    _auto_hac_lags,
    _horizon_design,
    estimate_effects,
    estimation_config,
    validate_dataset,
    validate_months,
)


DEFAULT_SPLIT = "2020-01-01"


def temporal_stability(
    data: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    split_month: str = DEFAULT_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare full, earlier, and later estimates on a common frozen scale.

    Each period builds its own forward outcomes, so an earlier-period return
    never includes a month in the later period. A fully interacted regression
    estimates the later-minus-earlier slope change with calendar-aware HAC.
    This reuses previously examined observations and is not a held-out backtest.
    """
    validate_months(pd.Series([split_month]), consecutive=False)
    spec = estimation_config(**dict(config))
    if not {"shock_mean", "shock_sd"}.issubset(spec):
        raise ValueError("provide the frozen full-panel shock_mean and shock_sd")
    validate_dataset(data, {**spec, "consecutive": True})
    early = data.loc[data["month"] < split_month].copy()
    late = data.loc[data["month"] >= split_month].copy()
    if early.empty or late.empty:
        raise ValueError("split_month must leave observations in both periods")

    estimates = []
    for name, period in (("full", data), ("earlier", early), ("later", late)):
        result = estimate_effects(period, spec)
        result.insert(0, "period", name)
        result.insert(1, "period_start", period["month"].iloc[0])
        result.insert(2, "period_end", period["month"].iloc[-1])
        estimates.append(result)
    estimates = pd.concat(estimates, ignore_index=True)

    changes = []
    controls = tuple(spec["controls"])
    for outcome in tuple(spec["outcomes"]):
        for horizon in tuple(spec["horizons"]):
            left = _horizon_design(early, spec["treatment"], outcome, controls, horizon)
            right = _horizon_design(late, spec["treatment"], outcome, controls, horizon)
            design = pd.concat([left, right], ignore_index=True)
            post = (design["_month"] >= split_month).astype(float)
            joint = pd.DataFrame({
                "month": design["_month"],
                "cumulative_return": design["_outcome"],
                "baseline_shock": design["_treatment"],
                "later_period": post,
                "shock_change": design["_treatment"] * post,
            })
            nuisance = ["baseline_shock", "later_period"]
            for index, control in enumerate(controls):
                name = f"control_{index}"
                joint[name] = design[f"_ctrl_{control}"]
                joint[f"{name}_later"] = joint[name] * post
                nuisance.extend([name, f"{name}_later"])
            lags = spec["hac_maxlags"]
            if lags is None:
                lags = _auto_hac_lags(len(joint), horizon)
            # The outcome is already compounded within its own period. Horizon
            # zero passes it through the existing regression/HAC implementation;
            # the bandwidth still accounts for the original overlap horizon.
            contrast = estimate_effects(joint, {
                **spec,
                "treatment": "shock_change",
                "outcomes": ("cumulative_return",),
                "controls": tuple(nuisance),
                "horizons": (0,),
                "hac_maxlags": lags,
            }).iloc[0]
            pair = estimates.loc[
                (estimates["outcome"] == outcome)
                & (estimates["horizon_months"] == horizon)
            ].set_index("period")
            expected = pair.loc["later", "estimate"] - pair.loc["earlier", "estimate"]
            if not np.isclose(contrast["estimate"], expected, rtol=0, atol=1e-8):
                raise ValueError("interaction slope does not match the period difference")
            changes.append({
                "outcome": outcome,
                "horizon_months": horizon,
                "split_month": split_month,
                "earlier_estimate": pair.loc["earlier", "estimate"],
                "later_estimate": pair.loc["later", "estimate"],
                "later_minus_earlier": contrast["estimate"],
                "ci_lower": contrast["ci_lower"],
                "ci_upper": contrast["ci_upper"],
                "confidence_level": spec["confidence_level"],
                "n_earlier": len(left),
                "n_later": len(right),
                "boundary_windows_omitted": int(pair.loc["full", "n_months"] - len(design)),
                "treatment_contrast": pair.loc["full", "treatment_contrast"],
                "method": "fully_interacted_ols",
                "inference_method": contrast["inference_method"],
                "data_manifest_id": spec["data_manifest_id"],
            })
    return estimates, pd.DataFrame(changes)


def plot_temporal_estimates(estimates: pd.DataFrame, output: Path) -> None:
    """Plot portfolio coefficients and intervals for all three periods."""
    import matplotlib.pyplot as plt

    portfolio = estimates.loc[estimates["outcome"] == "portfolio_return_pct"]
    horizons = sorted(portfolio["horizon_months"].unique())
    level = float(portfolio["confidence_level"].iloc[0])
    labels = []
    for name in ("full", "earlier", "later"):
        row = portfolio.loc[portfolio["period"] == name].iloc[0]
        labels.append(f"{name.title()}: {row['period_start'][:7]}–{row['period_end'][:7]}")
    fig, axes = plt.subplots(1, len(horizons), figsize=(12, 3.8), sharex=True,
                             sharey=True, squeeze=False)
    for axis, horizon in zip(axes[0], horizons):
        rows = portfolio.loc[portfolio["horizon_months"] == horizon].set_index("period")
        for position, name, color in ((2, "full", "#425b76"),
                                      (1, "earlier", "#167d8d"),
                                      (0, "later", "#b66b22")):
            row = rows.loc[name]
            point = float(row["estimate"])
            axis.errorbar(point, position, xerr=[[point - row["ci_lower"]],
                                                [row["ci_upper"] - point]],
                          fmt="o", capsize=4, color=color)
        axis.axvline(0, color="0.5", linestyle="--", linewidth=1)
        axis.set_title(f"Horizon {horizon}")
        axis.set_xlabel("Percentage points per shock SD")
        axis.set_yticks([2, 1, 0], labels)
        axis.set_ylim(-.5, 2.5)
        axis.grid(axis="x", alpha=.2)
    fig.suptitle(f"Portfolio response across periods: {level:.0%} HAC intervals")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
