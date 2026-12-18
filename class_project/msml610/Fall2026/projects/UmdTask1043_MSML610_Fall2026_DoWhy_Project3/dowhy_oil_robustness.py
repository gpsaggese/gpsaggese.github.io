"""Uncertainty and robustness checks for monthly airline shock estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from dowhy_oil_utils import (
    AIRLINE_RETURNS,
    _fit_dowhy_backdoor,
    _horizon_design,
    estimate_effects,
    estimation_config,
    validate_dataset,
)


PORTFOLIO = "portfolio_return_pct"
PANDEMIC = ("2020-03-01", "2021-12-01")
UNITED_TRANSITION = ("2010-09-01", "2010-11-01")
ROBUSTNESS_COLUMNS = (
    "check_name", "baseline_spec", "alternative_spec", "estimate", "ci_lower",
    "ci_upper", "n_months", "result_interpretation", "data_manifest_id",
)


def _predictors(design: pd.DataFrame, controls: tuple[str, ...]) -> np.ndarray:
    columns = ["_treatment", *(f"_ctrl_{control}" for control in controls)]
    return np.column_stack((np.ones(len(design)), design[columns].to_numpy(dtype=float)))


def _block_indices(months: pd.Series, block_length: int) -> np.ndarray:
    """Find complete blocks of treatment dates without crossing excluded months."""
    periods = pd.PeriodIndex(months, freq="M").asi8
    if not 1 <= block_length <= len(periods):
        raise ValueError("block length must be positive and no larger than the sample")
    blocks = np.lib.stride_tricks.sliding_window_view(np.arange(len(periods)), block_length)
    blocks = blocks[periods[blocks[:, -1]] - periods[blocks[:, 0]] == block_length - 1]
    if len(np.unique(blocks)) != len(periods):
        raise ValueError("some fitted months belong to no complete bootstrap block")
    return blocks


def _bootstrap_interval(design, controls, block_length, draws, level, rng):
    blocks = _block_indices(design["_month"], block_length)
    x = _predictors(design, controls)
    y = design["_outcome"].to_numpy(dtype=float)
    blocks_per_draw = (len(y) + block_length - 1) // block_length
    coefficients = []
    for _ in range(draws):
        indices = blocks[rng.integers(len(blocks), size=blocks_per_draw)].ravel()[:len(y)]
        beta, _, rank, _ = np.linalg.lstsq(x[indices], y[indices], rcond=None)
        if rank == x.shape[1]:
            coefficients.append(beta[1])
    if len(coefficients) < max(2, int(np.ceil(0.95 * draws))):
        raise ValueError("too many bootstrap samples have a rank-deficient design")
    alpha = 1 - level
    lower, upper = np.quantile(coefficients, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper), len(coefficients)


def _sensitivity(design, controls, baseline):
    """Bound the point-estimate bias for two hypothetical partial R² values."""
    x = _predictors(design, controls)
    y = design["_outcome"].to_numpy(dtype=float)
    nuisance = np.delete(x, 1, axis=1)
    shock_resid = x[:, 1] - nuisance @ np.linalg.lstsq(nuisance, x[:, 1], rcond=None)[0]
    return_resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    residual_scale = np.linalg.norm(return_resid) / np.linalg.norm(shock_resid)
    strengths = np.linspace(0, 0.5, 51)
    shock_r2, return_r2 = np.meshgrid(strengths, strengths)
    bias = residual_scale * np.sqrt(return_r2 * shock_r2 / (1 - shock_r2))
    point = float(baseline["estimate"])
    return pd.DataFrame({
        "horizon_months": baseline["horizon_months"],
        "shock_partial_r2": shock_r2.ravel(),
        "return_partial_r2": return_r2.ravel(),
        "baseline_estimate": point,
        "bias_magnitude_pp": bias.ravel(),
        "effect_lower_pp": (point - bias).ravel(),
        "effect_upper_pp": (point + bias).ravel(),
    })


def run_robustness(data: pd.DataFrame, config: Mapping[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the robustness table and omitted-variable sensitivity grid."""
    spec = estimation_config(**dict(config or {}))
    treatment = spec["treatment"]
    controls = tuple(spec["controls"])
    level = float(spec["confidence_level"])
    seed = int(spec.get("robustness_seed", 610))
    draws = int(spec.get("bootstrap_draws", 1000))
    simulations = int(spec.get("refutation_draws", 40))
    if draws < 2 or simulations < 2:
        raise ValueError("bootstrap and refutation require at least two draws")
    validate_dataset(data, {**spec, "consecutive": True})

    portfolio_spec = {**spec, "outcomes": (PORTFOLIO,)}
    baseline = estimate_effects(data, portfolio_spec).set_index("horizon_months", drop=False)
    carriers = estimate_effects(data, {**spec, "outcomes": AIRLINE_RETURNS})
    carrier_baselines = carriers.set_index(["outcome", "horizon_months"], drop=False)
    rows = []
    grids = []

    def record(check, result, alternative, note):
        horizon = result["horizon_months"]
        ref = (carrier_baselines.loc[(result["outcome"], horizon)]
               if check == "united_transition_exclusion" and result["outcome"] != PORTFOLIO
               else baseline.loc[horizon])
        rows.append({
            "check_name": check,
            "baseline_spec": (
                f"{ref['outcome']}, h={horizon}, {ref['treatment_contrast']}, "
                f"controls={ref['covariate_spec']}, full sample, "
                f"{level:.0%} {ref['inference_method']}"
            ),
            "alternative_spec": f"{result['outcome']}, h={horizon}, {alternative}",
            "estimate": result["estimate"],
            "ci_lower": result["ci_lower"],
            "ci_upper": result["ci_upper"],
            "n_months": result["n_months"],
            "result_interpretation": note,
            "data_manifest_id": spec["data_manifest_id"],
        })

    for horizon, row in baseline.iterrows():
        record("baseline_hac", row, row["inference_method"], "Full-sample portfolio reference.")
        design = _horizon_design(data, treatment, PORTFOLIO, controls, horizon)
        grids.append(_sensitivity(design, controls, row))
        for length in (6, 12):
            rng = np.random.default_rng(np.random.SeedSequence([seed, horizon, length]))
            lower, upper, accepted = _bootstrap_interval(design, controls, length, draws, level, rng)
            record(
                "moving_block_bootstrap", {**row, "ci_lower": lower, "ci_upper": upper},
                f"{level:.0%} percentile interval, {length}-month blocks, {accepted}/{draws} draws, seed {seed}",
                "Resamples fitted rows in calendar-contiguous blocks after building cumulative returns.",
            )

    for label, bounds, outcomes in (
        ("pandemic_exclusion", PANDEMIC, (PORTFOLIO,)),
        ("united_transition_exclusion", UNITED_TRANSITION, (PORTFOLIO, "ual_return_pct")),
    ):
        excluded = data["month"].between(*bounds)
        if excluded.any():
            results = estimate_effects(data.loc[~excluded], {**spec, "outcomes": outcomes})
            for row in results.to_dict("records"):
                record(label, row, f"exclude {bounds[0]} through {bounds[1]}, {row['inference_method']}",
                       "Fixed shock scale. Windows touching the exclusion are omitted.")

    for row in carriers.to_dict("records"):
        record("individual_airline", row, row["inference_method"], "Full-sample carrier comparison.")

    for lag in (6, 12):
        for row in estimate_effects(data, {**portfolio_spec, "hac_maxlags": lag}).to_dict("records"):
            record("hac_bandwidth", row, row["inference_method"], "Checks interval sensitivity to bandwidth.")

    shifts = (-36, -24, -12, 12, 24, 36)
    for shift in shifts:
        if 2 * abs(shift) < len(data):
            placebo = data.assign(**{treatment: np.roll(data[treatment].to_numpy(), shift)})
            for row in estimate_effects(placebo, portfolio_spec).to_dict("records"):
                record("circular_shift_placebo", row, f"shift by {shift:+d} months, {row['inference_method']}",
                       "Timing diagnostic. Series wrap at the boundary, so this is not a randomization test.")

    for horizon, row in baseline.iterrows():
        model, identified, estimate, count = _fit_dowhy_backdoor(data, spec, PORTFOLIO, horizon)
        refuted = model.refute_estimate(
            identified, estimate, method_name="random_common_cause",
            random_state=seed, num_simulations=simulations, n_jobs=1,
        )
        record(
            "random_common_cause",
            {**row, "estimate": float(refuted.new_effect), "ci_lower": np.nan, "ci_upper": np.nan,
             "n_months": count},
            f"DoWhy random common cause, {simulations} draws, seed {seed}",
            "Mean estimate after adding independent noise. This does not measure hidden confounding.",
        )

    return pd.DataFrame(rows, columns=ROBUSTNESS_COLUMNS), pd.concat(grids, ignore_index=True)


def plot_hidden_confounding(grid: pd.DataFrame, path: Path) -> None:
    """Plot potential bias and mark where it would be sufficient to erase the estimate."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    horizons = tuple(grid["horizon_months"].unique())
    max_bias = float(grid["bias_magnitude_pp"].max())
    fig, axes = plt.subplots(1, len(horizons), figsize=(4 * len(horizons), 4.2),
                             sharey=True, squeeze=False, constrained_layout=True)
    for ax, horizon in zip(axes[0], horizons):
        sample = grid.loc[grid["horizon_months"] == horizon]
        values = sample.pivot(index="return_partial_r2", columns="shock_partial_r2", values="bias_magnitude_pp")
        mesh = ax.pcolormesh(values.columns, values.index, values, shading="nearest",
                             cmap="viridis", vmin=0, vmax=max_bias or 1)
        point = abs(float(sample["baseline_estimate"].iloc[0]))
        if 0 < point < values.to_numpy().max():
            line = ax.contour(values.columns, values.index, values, levels=[point], colors="white")
            ax.clabel(line, fmt={point: "Reaches zero"}, fontsize=8)
        ax.set_title(f"Horizon {horizon} months")
        ax.set_xlabel("Partial R² with shock")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].set_ylabel("Partial R² with return")
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label="Possible shift in estimate (percentage points)")
    fig.savefig(path, dpi=160)
    plt.close(fig)
