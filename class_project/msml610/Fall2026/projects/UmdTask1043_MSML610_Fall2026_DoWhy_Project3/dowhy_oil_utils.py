"""Data checks shared by the monthly preparation scripts and notebooks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


AIRLINE_RETURNS = ("dal_return_pct", "ual_return_pct", "luv_return_pct")
REQUIRED_MONTHLY_COLUMNS = (
    "month", "supply_news_shock", "shock_sd", *AIRLINE_RETURNS,
    "portfolio_return_pct", "wti_price_usd",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_months(month: pd.Series, *, consecutive: bool = True) -> pd.DatetimeIndex:
    """Require sorted, unique month-start keys, without silently repairing them."""
    if month.empty or not month.map(lambda value: isinstance(value, str)).all():
        raise ValueError("month values must be ISO strings in YYYY-MM-01 format")
    if not month.str.fullmatch(r"\d{4}-\d{2}-01").all():
        raise ValueError("month values must be ISO strings in YYYY-MM-01 format")
    parsed = pd.DatetimeIndex(pd.to_datetime(month, format="%Y-%m-%d", errors="coerce"))
    if parsed.isna().any():
        raise ValueError("month contains an invalid calendar date")
    if parsed.duplicated().any():
        raise ValueError("month keys must be unique")
    if not parsed.is_monotonic_increasing:
        raise ValueError("rows must be sorted by month in ascending order")
    if consecutive and not parsed.equals(pd.date_range(parsed[0], parsed[-1], freq="MS")):
        raise ValueError("month keys must be consecutive; investigate missing calendar months")
    return parsed


def validate_dataset(
    data: pd.DataFrame, config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check the monthly contract, portfolio arithmetic, and declared shock scale.

    A restricted sample can set ``consecutive=False`` explicitly. Pass the
    original full-panel shock mean and SD in config; never refit that scale on
    a restricted sample. These checks do not establish causal identification.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("monthly dataset is empty")
    config = dict(config or {})
    missing = [name for name in REQUIRED_MONTHLY_COLUMNS if name not in data]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    months = validate_months(data["month"], consecutive=config.get("consecutive", True))
    columns = [*REQUIRED_MONTHLY_COLUMNS[1:], *[c for c in data if c.startswith("lag_")]]
    numeric = data[columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("missing values or nonnumeric entries require documented handling")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("monthly data contains a non-finite value")
    if (numeric[[*AIRLINE_RETURNS, "portfolio_return_pct"]] < -100).any().any():
        raise ValueError("simple equity returns cannot be below -100 percent")
    expected_portfolio = numeric[list(AIRLINE_RETURNS)].mean(axis=1)
    if not np.allclose(numeric["portfolio_return_pct"], expected_portfolio, rtol=1e-8, atol=1e-7):
        raise ValueError("portfolio_return_pct must equal the mean of the three airline returns")
    if ("shock_mean" in config) != ("shock_sd" in config):
        raise ValueError("provide both frozen shock_mean and shock_sd")
    if "shock_mean" in config:
        mean, sd = float(config["shock_mean"]), float(config["shock_sd"])
        if not np.isfinite([mean, sd]).all() or sd <= 0:
            raise ValueError("frozen shock scale must have a finite mean and positive SD")
        expected = (numeric["supply_news_shock"] - mean) / sd
        if not np.allclose(numeric["shock_sd"], expected, rtol=1e-8, atol=1e-8):
            raise ValueError("shock_sd does not use the declared frozen shock scale")
    for key, actual in (("sample_start", months[0].strftime("%Y-%m-%d")),
                        ("sample_end", months[-1].strftime("%Y-%m-%d")),
                        ("n_months", len(data))):
        if key in config and actual != config[key]:
            raise ValueError(f"{key} does not match the declared sample: {actual}")
    return {
        "rows": len(data), "columns": list(data.columns),
        "sample_start": data["month"].iloc[0], "sample_end": data["month"].iloc[-1],
        "missing_cells": 0, "duplicate_months": 0,
        "source_zero_shocks": int((numeric["supply_news_shock"] == 0).sum()),
        "calendar_gaps": len(pd.date_range(months[0], months[-1], freq="MS")) - len(data),
    }


# ---------------------------------------------------------------------------
# Causal model and estimation of the shock response.
#
# This layer sits on top of the monthly data checks above. The estimand is the
# response of an airline return to a one-standard-deviation oil supply news
# shock, measured as the cumulative compounded return from the shock month
# through each horizon. Identification is stated as an explicit backdoor graph;
# the point estimate is a backdoor-adjusted linear regression, cross-checked
# against DoWhy's identified estimator in the notebooks. Uncertainty uses
# Newey-West HAC standard errors, whose bandwidth is kept at or above the
# overlap induced by multi-month cumulative returns. Every function takes its
# configuration explicitly, runs on the validated monthly panel or on labelled
# synthetic data with a known effect, and makes no empirical claim on its own.
# ---------------------------------------------------------------------------


ESTIMATES_COLUMNS = (
    "outcome", "horizon_months", "treatment_contrast", "method", "estimate",
    "ci_lower", "ci_upper", "confidence_level", "n_months", "sample_start",
    "sample_end", "covariate_spec", "data_manifest_id", "inference_method",
)

DEFAULT_ESTIMATION_CONFIG: dict[str, Any] = {
    "treatment": "shock_sd",
    # Portfolio first; secondary outcomes (individual airlines) are requested
    # explicitly by the caller to keep the primary table uncluttered.
    "outcomes": ("portfolio_return_pct",),
    # Pre-treatment controls that block a backdoor path. Empty for the baseline:
    # the published news shock is argued to be exogenous, and same-month oil
    # price, fuel cost and market return are post-treatment, so they are never
    # adjusted for in the total-effect design.
    "controls": (),
    "horizons": (0, 1, 3),
    "confidence_level": 0.90,
    # None selects a horizon-aware Newey-West bandwidth; override to pin it.
    "hac_maxlags": None,
    "data_manifest_id": "unset",
}


def estimation_config(**overrides: Any) -> dict[str, Any]:
    """Return a copy of the default estimation configuration with overrides."""
    config = dict(DEFAULT_ESTIMATION_CONFIG)
    config.update(overrides)
    return config


def build_causal_graph(config: Mapping[str, Any] | None = None,
                       outcome: str | None = None) -> str:
    """Return a DOT backdoor graph for one treatment/outcome pair.

    The treatment points to the outcome. Each declared control is assumed to be
    a pre-treatment common cause of both and points into each, so adjusting for
    it blocks the backdoor path. With no controls the graph is the single
    treatment to outcome edge, identified only under the explicit no-unmeasured-
    confounding assumption that the write-up defends. The graph encodes the
    assumption; it does not prove it.
    """
    config = estimation_config(**dict(config or {}))
    treatment = config["treatment"]
    target = outcome or tuple(config["outcomes"])[0]
    controls = tuple(config.get("controls", ()))
    lines = [f'"{treatment}" -> "{target}";']
    for control in controls:
        lines.append(f'"{control}" -> "{treatment}";')
        lines.append(f'"{control}" -> "{target}";')
    return "digraph {\n  " + "\n  ".join(lines) + "\n}"


def build_mechanism_graph(*, hidden_common_cause: bool = False) -> str:
    """Illustrate the total-effect channels and an optional identification threat.

    Intermediate prices, costs, and demand are conceptual nodes, not measured
    controls in the regression. The dashed common cause represents a violation
    of the baseline exogeneity assumption. This diagram does not replace the
    reduced graph passed to the estimator.
    """
    lines = [
        'rankdir=LR;',
        'node [shape=box];',
        'shock_sd [label="Oil supply news shock at t", style=filled, fillcolor=lightblue];',
        'oil_price [label="Oil price after the news"];',
        'fuel_cost [label="Expected jet fuel costs"];',
        'demand_after [label="Demand and market conditions after the news"];',
        'conditions_before [label="Pre-shock economic conditions"];',
        'portfolio_return_pct [label="Cumulative airline return, t through t+h", '
        'style=filled, fillcolor=lightblue];',
        'shock_sd -> oil_price;',
        'oil_price -> fuel_cost;',
        'fuel_cost -> portfolio_return_pct;',
        'shock_sd -> demand_after;',
        'demand_after -> portfolio_return_pct;',
        'conditions_before -> portfolio_return_pct;',
        'shock_sd -> portfolio_return_pct [label="Other channels"];',
    ]
    if hidden_common_cause:
        lines.extend([
            'hidden_factor [label="Unmeasured common cause", style=dashed, color=firebrick];',
            'hidden_factor -> shock_sd [style=dashed, color=firebrick];',
            'hidden_factor -> portfolio_return_pct [style=dashed, color=firebrick];',
        ])
    return "digraph {\n  " + "\n  ".join(lines) + "\n}"


def cumulative_return_pct(monthly_return_pct: "np.ndarray", horizon: int) -> "np.ndarray":
    """Cumulative compounded percent return over months t..t+horizon inclusive.

    Uses ``100 * (prod(1 + r[t+j]/100, j=0..horizon) - 1)``, the planned
    cumulative outcome, not a single return at month t+horizon. Positions whose
    forward window runs past the end of the series are returned as NaN so the
    caller drops incomplete windows rather than imputing them. Horizon 0 returns
    the month's own return unchanged.
    """
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    gross = 1.0 + np.asarray(monthly_return_pct, dtype=float) / 100.0
    n = gross.shape[0]
    out = np.full(n, np.nan)
    for t in range(n - horizon):
        window = gross[t:t + horizon + 1]
        out[t] = (float(np.prod(window)) - 1.0) * 100.0
    return out


def _auto_hac_lags(n: int, horizon: int) -> int:
    """Automatic Newey-West bandwidth, never below the cumulative overlap."""
    rule = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if n > 0 else 0
    return max(rule, horizon, 1)


def _horizon_design(data: pd.DataFrame, treatment: str, outcome: str,
                    controls: Sequence[str], horizon: int) -> pd.DataFrame:
    """Align the cumulative outcome at horizon h with treatment and controls at t.

    Returns a frame with the treatment-row month, the treatment, the cumulative
    outcome and each control, after dropping rows with an incomplete forward
    window. Reindexing exposes excluded calendar months so a window never
    compounds returns across a gap.
    """
    for name in (treatment, outcome, *controls):
        if name not in data:
            raise ValueError(f"missing columns for estimation: {name}")
    months = validate_months(data["month"].astype(str), consecutive=False)
    calendar = pd.date_range(months[0], months[-1], freq="MS")
    aligned = data.set_index(months).reindex(calendar)
    returns = pd.to_numeric(aligned[outcome], errors="coerce").to_numpy(dtype=float)
    frame = pd.DataFrame({
        "_month": calendar.strftime("%Y-%m-%d"),
        "_treatment": pd.to_numeric(aligned[treatment], errors="coerce").to_numpy(dtype=float),
        "_outcome": cumulative_return_pct(returns, horizon),
    })
    for control in controls:
        frame[f"_ctrl_{control}"] = pd.to_numeric(aligned[control], errors="coerce").to_numpy(dtype=float)
    return frame.dropna().reset_index(drop=True)


def estimate_effects(data: pd.DataFrame,
                     config: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Estimate the cumulative shock response per requested outcome and horizon.

    For each (outcome, horizon) the function builds the aligned cumulative panel,
    fits the backdoor-adjusted OLS slope of the outcome on the treatment given
    the declared controls, and reports a Newey-West HAC interval. Columns follow
    the ``estimates.csv`` contract in docs/DATA_CONTRACT.md. The point estimate
    equals DoWhy's identified ``backdoor.linear_regression`` value by
    construction; the notebooks run DoWhy on the same rows and confirm the match.
    """
    import statsmodels.api as sm
    from statsmodels.stats.sandwich_covariance import S_hac_simple

    config = estimation_config(**dict(config or {}))
    treatment = config["treatment"]
    controls = tuple(config.get("controls", ()))
    horizons = tuple(config["horizons"])
    level = float(config["confidence_level"])
    critical_value = NormalDist().inv_cdf((1.0 + level) / 2.0)
    manifest_id = config.get("data_manifest_id", "unset")
    covariate_spec = "+".join(controls) if controls else "none"
    contrast = (
        "+1 SD oil supply news shock (frozen full-panel scale)"
        if treatment == "shock_sd" else f"+1 unit {treatment}"
    )

    rows: list[dict[str, Any]] = []
    for outcome in tuple(config["outcomes"]):
        for horizon in horizons:
            panel = _horizon_design(data, treatment, outcome, controls, horizon)
            n = int(len(panel))
            ctrl_cols = [f"_ctrl_{c}" for c in controls]
            predictors = panel[["_treatment", *ctrl_cols]].to_numpy(dtype=float)
            if n <= predictors.shape[1] + 1:
                raise ValueError(f"too few complete observations for {outcome} at horizon {horizon}")
            exog = sm.add_constant(predictors, has_constant="add")
            endog = panel["_outcome"].to_numpy(dtype=float)
            maxlags = (config["hac_maxlags"] if config["hac_maxlags"] is not None
                       else _auto_hac_lags(n, horizon))
            fit = sm.OLS(endog, exog).fit()
            if fit.model.rank < exog.shape[1]:
                raise ValueError(f"regressors are collinear for {outcome} at horizon {horizon}")
            # Excluded months add zero score contributions. Lag weights still
            # reflect the elapsed months between the observations we fit.
            dates = pd.DatetimeIndex(pd.to_datetime(panel["_month"]))
            calendar = pd.date_range(dates[0], dates[-1], freq="MS")
            scores = pd.DataFrame(exog * fit.resid[:, None], index=dates)
            scores = scores.reindex(calendar, fill_value=0.0)
            bread = fit.normalized_cov_params
            covariance = bread @ S_hac_simple(scores.to_numpy(), nlags=int(maxlags)) @ bread
            covariance *= n / fit.df_resid
            point = float(fit.params[1])
            margin = critical_value * np.sqrt(covariance[1, 1])
            rows.append({
                "outcome": outcome,
                "horizon_months": horizon,
                "treatment_contrast": contrast,
                "method": "backdoor.linear_regression",
                "estimate": point,
                "ci_lower": float(point - margin),
                "ci_upper": float(point + margin),
                "confidence_level": level,
                "n_months": n,
                "sample_start": panel["_month"].iloc[0] if n else "none",
                "sample_end": panel["_month"].iloc[-1] if n else "none",
                "covariate_spec": covariate_spec,
                "data_manifest_id": manifest_id,
                "inference_method": f"newey_west_hac(maxlags={int(maxlags)})",
            })
    return pd.DataFrame(rows, columns=list(ESTIMATES_COLUMNS))


def _fit_dowhy_backdoor(data: pd.DataFrame, config: Mapping[str, Any],
                        outcome: str, horizon: int):
    from dowhy import CausalModel

    config = estimation_config(**dict(config or {}))
    treatment = config["treatment"]
    controls = tuple(config.get("controls", ()))
    panel = _horizon_design(data, treatment, outcome, controls, horizon)
    frame = pd.DataFrame({
        "treatment": panel["_treatment"].to_numpy(dtype=float),
        "outcome": panel["_outcome"].to_numpy(dtype=float),
    })
    for control in controls:
        frame[control] = panel[f"_ctrl_{control}"].to_numpy(dtype=float)
    edges = [' "treatment" -> "outcome";']
    for control in controls:
        edges.append(f'"{control}" -> "treatment"; "{control}" -> "outcome";')
    graph = "digraph {" + "".join(edges) + "}"
    model = CausalModel(data=frame, treatment="treatment", outcome="outcome", graph=graph)
    identified = model.identify_effect(proceed_when_unidentifiable=False)
    if identified.estimands.get("backdoor") is None:
        raise ValueError("the graph does not identify a backdoor effect")
    estimate = model.estimate_effect(identified, method_name="backdoor.linear_regression")
    return model, identified, estimate, len(panel)


def dowhy_backdoor_estimate(data: pd.DataFrame, config: Mapping[str, Any],
                            outcome: str, horizon: int) -> dict[str, Any]:
    """Identify and estimate one effect with DoWhy on the same cumulative rows."""
    _, identified, estimate, n_months = _fit_dowhy_backdoor(data, config, outcome, horizon)
    return {
        "outcome": outcome,
        "horizon_months": horizon,
        "point": float(estimate.value),
        "n_months": n_months,
        "estimand": str(identified),
    }


def make_synthetic_panel(
    *,
    impulse: Mapping[int, float] | None = None,
    n_months: int = 240,
    seed: int = 610,
    confounder_gamma: float = 1.5,
    idiosyncratic_sd: float = 0.5,
) -> tuple[pd.DataFrame, dict[int, float], dict[str, float]]:
    """Build a contract-conforming monthly panel with a KNOWN cumulative effect.

    All rows are synthetic and carry no empirical meaning. An AR(1) ``macro_state``
    drives both the standardized shock and the monthly return, so the unadjusted
    slope is biased while adjusting for ``macro_state`` recovers the effect. The
    shock enters the monthly return as a distributed lag with coefficients
    ``impulse``; because the cumulative outcome sums the shock month through the
    horizon, the recoverable cumulative effect at horizon H is the partial sum of
    the impulse coefficients up to H. Monthly returns are kept modest so the
    multiplicative compounding of the cumulative outcome stays close to that
    additive target; the recovery tolerance in the tests reflects the small
    remaining curvature. Returns the panel, the known cumulative effects keyed by
    horizon, and the frozen shock mean/SD used for the standardized column.
    """
    impulse = dict(impulse or {0: 2.0, 1: 1.0, 3: -0.5})
    max_lag = max(impulse)
    rng = np.random.default_rng(seed)
    burn = 24
    total = n_months + burn

    macro = np.zeros(total)
    for t in range(1, total):
        macro[t] = 0.6 * macro[t - 1] + rng.normal()
    raw_shock = 0.9 * macro + rng.normal(size=total)
    base_return = confounder_gamma * macro + rng.normal(size=total)

    macro = macro[burn:]
    raw_shock = raw_shock[burn:]
    base_return = base_return[burn:]

    shock_mean = float(raw_shock.mean())
    shock_sd = float(raw_shock.std(ddof=1))
    standardized = (raw_shock - shock_mean) / shock_sd

    monthly = base_return.copy()
    for lag, coef in impulse.items():
        if lag:
            monthly[lag:] += coef * standardized[:n_months - lag]
        else:
            monthly += coef * standardized

    dal = monthly + rng.normal(scale=idiosyncratic_sd, size=n_months)
    ual = monthly + rng.normal(scale=idiosyncratic_sd, size=n_months)
    luv = monthly + rng.normal(scale=idiosyncratic_sd, size=n_months)
    portfolio = (dal + ual + luv) / 3.0

    months = pd.date_range("2000-01-01", periods=n_months, freq="MS").strftime("%Y-%m-01")
    panel = pd.DataFrame({
        "month": months,
        "supply_news_shock": raw_shock,
        "shock_sd": standardized,
        "dal_return_pct": dal,
        "ual_return_pct": ual,
        "luv_return_pct": luv,
        "portfolio_return_pct": portfolio,
        "wti_price_usd": 80.0 + 5.0 * macro + rng.normal(scale=0.5, size=n_months),
        "macro_state": macro,
    })
    cumulative = {h: float(sum(impulse.get(k, 0.0) for k in range(h + 1))) for h in impulse}
    scale = {"shock_mean": shock_mean, "shock_sd": shock_sd}
    return panel, cumulative, scale
