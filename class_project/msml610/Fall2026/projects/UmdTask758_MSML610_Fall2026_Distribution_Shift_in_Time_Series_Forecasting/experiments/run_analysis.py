"""
Compute all the tables and the figures from the stored results.

> python -m experiments.run_analysis
"""

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

import tsshift.analysis as tanalys
import tsshift.backtest as tbackte
import tsshift.config as tconfig
import tsshift.plots as tplots

_LOG = logging.getLogger(__name__)


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(
        tconfig.TABLES_DIR / f"{name}.csv", index=False, float_format="%.5g"
    )
    _LOG.info("%s: %s rows", name, len(df))


def _retrain() -> None:
    """
    Test retraining on alarm, with the original and the matched calibration.

    The matched run has only the alarm policy: the other policies do not depend
    on
    the threshold, so they are taken from the original run.
    """
    original = pd.read_csv(tconfig.TABLES_DIR / "retrain_runs.csv")
    runs = [original.assign(calibration="original")]
    path = tconfig.TABLES_DIR / "retrain_runs_matched.csv"
    if path.exists():
        matched = pd.read_csv(path)
        others = original[original["policy"] != "alarm"]
        runs.append(pd.concat([others, matched]).assign(calibration="matched"))
    summary, test, rates = tanalys.question4b(pd.concat(runs, ignore_index=True))
    _save(summary, "q4b_policies")
    _save(test, "q4b_test")
    _save(rates, "q4b_alarm_rates")
    tplots.plot_retrain(summary[summary["calibration"] == "original"])
    tplots.save("retrain")


def _context_recovery(df: pd.DataFrame) -> None:
    """
    Compute the first step after which the adjusted ratio stays below 1.1.
    """
    keys = ["dataset", "context", "step"]
    twin = df[df["shift"] == "none"].set_index(keys)["mase"]
    shifted = df[df["shift"] == "covariate"].set_index(keys)["mase"]
    ratio = (shifted / twin / 2).rename("ratio").reset_index()
    rows = []
    for key, group in ratio.groupby(["dataset", "context"]):
        above = group[group["ratio"] > 1.1]["step"]
        steps = int(above.max()) + 7 if len(above) > 0 else 0
        clean = twin.loc[key].mean()
        rows.append(key + (steps, clean))
    _save(
        pd.DataFrame(
            rows, columns=["dataset", "context", "recovery_steps", "mase"]
        ),
        "context_recovery",
    )


def _normalization_ablation() -> None:
    """
    Compare the echo state network with and without window normalization.
    """
    if not tbackte.cache_path("weather", "arima_scaled").exists():
        return
    errors = tanalys.compute_errors(
        tconfig.DATASETS,
        ("esn", "esn_scaled", "arima", "arima_scaled", "chronos_bolt"),
        tag="main",
        t0_date=tconfig.T0_DATE,
    )
    table = tanalys.degradation_table(errors)
    table = table[
        (table["severity"] == 1.0) & (table["horizon"] == tconfig.MAIN_HORIZON)
    ]
    _save(table, "normalization_ablation")
    clean = errors[
        (errors["phase"] == "clean")
        & (errors["horizon"] == tconfig.MAIN_HORIZON)
    ].copy()
    clean["mase"] = clean["mae"] / clean["mase_scale"]
    _save(
        clean.groupby(["dataset", "model"], as_index=False)["mase"].mean(),
        "normalization_ablation_clean",
    )


def main() -> None:
    tplots.set_style()
    real = list(tconfig.REAL_DATASETS)
    for name, dataset in (("synthetic", "synthetic"), ("energy", "energy")):
        task = tbackte.make_tasks(dataset)[8]
        tplots.plot_shifts(task)
        tplots.save(f"shifts_{name}")
    errors = tanalys.compute_errors(
        tconfig.DATASETS, tconfig.MODELS, tag="main", t0_date=tconfig.T0_DATE
    )
    errors.to_parquet(tconfig.CACHE_DIR / "errors.parquet")
    clean = errors[errors["phase"] == "clean"].copy()
    clean["mase"] = clean["mae"] / clean["mase_scale"]
    _save(
        clean.groupby(["dataset", "horizon", "model"], as_index=False)[
            ["mase", "mae", "rmse", "mape"]
        ].mean(),
        "clean_accuracy",
    )
    degradation = tanalys.degradation_table(errors)
    _save(degradation, "degradation")
    tplots.plot_heatmap(degradation)
    tplots.save("heatmap")
    for phase in ("transition", "settled"):
        tplots.plot_curves(degradation, phase=phase)
        tplots.save(f"curves_{phase}")
    recovery = tanalys.recovery_table("main", tconfig.T0_DATE)
    _save(recovery[recovery["step"] % 7 == 0], "recovery_curves")
    _save(tanalys.recovery_time(recovery), "recovery_time")
    tplots.plot_recovery(recovery)
    tplots.save("recovery")
    # Question 1.
    for name, datasets in (("real", real), ("all", list(tconfig.DATASETS))):
        table, flips = tanalys.question1(errors, datasets)
        _save(table, f"q1_agreement_{name}")
        _save(flips, f"q1_flips_{name}")
    _save(
        tanalys.ranking_reliability(errors, tconfig.DATASETS), "q1_reliability"
    )
    # Question 2, with sensitivity analyses.
    q2 = tanalys.question2(errors, real)
    _save(q2, "q2_families_real")
    _save(tanalys.question2(errors, ["synthetic"]), "q2_families_synthetic")
    _save(
        tanalys.question2(errors, real, classical=("arima", "esn")),
        "q2_families_no_prophet",
    )
    _save(
        tanalys.question2(errors, real, classical=("arima",)),
        "q2_families_arima",
    )
    # A change of scale has a meaning only for units with a natural zero.
    _save(
        tanalys.question2(errors, ["energy", "finance"]),
        "q2_families_no_weather",
    )
    tplots.plot_families(q2)
    tplots.save("families")
    # Question 3.
    path = tconfig.CACHE_DIR / "alarms.parquet"
    alarms = tanalys.question3(
        tconfig.DATASETS, tag="main", t0_date=tconfig.T0_DATE
    )
    alarms.to_parquet(path)
    main_alarms = alarms[alarms["severity"].isin([0.0, 1.0])]
    _save(tanalys.summarize_alarms(alarms, ["detector"]), "q3_overall")
    for by in ("dataset", "shift", "model", "severity"):
        _save(tanalys.summarize_alarms(alarms, ["detector", by]), f"q3_by_{by}")
    _save(
        tanalys.summarize_alarms(main_alarms, ["detector"]),
        "q3_strongest_severity",
    )
    _save(
        tanalys.summarize_alarms(main_alarms, ["detector", "shift", "model"]),
        "q3_by_shift_model",
    )
    _save(
        tanalys.summarize_alarms(
            alarms, ["detector"], reference="visible_default"
        ),
        "q3_overall_rise_1p5x",
    )
    # Only the shifts that harm: an alarm has no purpose when nothing is wrong.
    part = errors[(errors["phase"] == "transition") & (errors["horizon"] == 1)]
    keys = ["dataset", "model", "uid", "shift", "severity"]
    harm = (
        part.set_index(keys)["mae"] / part.set_index(keys)["mae_twin"] - 1
    ).rename("harm")
    harmful = alarms.join(harm, on=keys)
    harmful = harmful[(harmful["shift"] == "none") | (harmful["harm"] > 0.5)]
    _save(tanalys.summarize_alarms(harmful, ["detector"]), "q3_harmful")
    sweep = pd.concat(
        [
            tanalys.summarize_alarms(
                alarms, ["detector", "dataset"], fpr=fpr
            ).assign(target_fpr=fpr)
            for fpr in (0.02, 0.05, 0.10, 0.20)
        ]
    )
    _save(sweep, "q3_sweep")
    tplots.plot_alarm_tradeoff(sweep, tconfig.DATASETS)
    tplots.save("alarms")
    # Question 4.
    table, test = tanalys.question4a(errors, list(tconfig.DATASETS))
    _save(table, "q4a_choices")
    _save(test, "q4a_test")
    table, test = tanalys.question4a(errors, real)
    _save(test, "q4a_test_real")
    # Sensitivity: without the shift and the models that dominate the result.
    parts = []
    adaptive = ("snaive", "arima") + tconfig.FOUNDATION
    for name, kwargs in (
        ("no covariate", {"shifts": ("concept", "temporal")}),
        ("only covariate", {"shifts": ("covariate",)}),
        ("no frozen models", {"models": adaptive}),
    ):
        _, test = tanalys.question4a(errors, list(tconfig.DATASETS), **kwargs)
        parts.append(test.assign(case=name))
    _save(pd.concat(parts), "q4a_sensitivity")
    _normalization_ablation()
    if (tconfig.TABLES_DIR / "retrain_runs.csv").exists():
        _retrain()
    path = tconfig.TABLES_DIR / "context_ablation.csv"
    if path.exists():
        context = pd.read_csv(path)
        _context_recovery(context)
        tplots.plot_context(context)
        tplots.save("context")
    path = tconfig.TABLES_DIR / "events_runs.csv"
    if path.exists():
        df = pd.read_csv(path)
        wide = df.pivot_table(
            index=["dataset", "event", "model"], columns="group", values="mase"
        ).reset_index()
        wide["ratio"] = wide["after"] / wide["before"] - 1
        _save(wide, "events")
    # Ablation and controls: scaled classical models, and other shift dates.
    by_tag = {}
    for tag, date in tconfig.DATES.items():
        by_tag[tag] = tanalys.compute_errors(
            real, tconfig.MODELS + tconfig.SCALED, tag=tag, t0_date=date
        )
        if tag == "main":
            _save(
                tanalys.question2(by_tag[tag], real, classical=tconfig.SCALED),
                "q2_families_scaled",
            )
            continue
        _save(tanalys.question2(by_tag[tag], real), f"q2_families_{tag}")
        _save(tanalys.question1(by_tag[tag], real)[0], f"q1_agreement_{tag}")
        clean = by_tag[tag][by_tag[tag]["phase"] == "clean"].copy()
        clean["mase"] = clean["mae"] / clean["mase_scale"]
        _save(
            clean.groupby(["dataset", "horizon", "model"], as_index=False)[
                "mase"
            ].mean(),
            f"clean_accuracy_{tag}",
        )
    families, agreement = tanalys.across_cells(by_tag, real)
    _save(families, "q2_cells")
    _save(agreement, "q1_cells")
    plt.close("all")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
