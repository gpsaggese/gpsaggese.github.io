"""
Repeat the tests of the hypotheses at all the severities, horizons, and metrics.

The main tables use severity 1 and 7 steps ahead. This choice was made after the
design, so the other settings are reported too. It reads the errors stored by
`run_analysis`.

> python -m experiments.run_sensitivity
"""

import logging

import pandas as pd
import scipy.stats

import tsshift.analysis as tanalys
import tsshift.config as tconfig

_LOG = logging.getLogger(__name__)


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(
        tconfig.TABLES_DIR / f"{name}.csv", index=False, float_format="%.5g"
    )
    _LOG.info("%s: %s rows", name, len(df))


def q2_grid(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the families at each severity, horizon, and metric.
    """
    real = list(tconfig.REAL_DATASETS)
    parts = []
    for severity in tconfig.SEVERITIES:
        for horizon in tconfig.HORIZONS:
            for metric in ("mae", "rmse"):
                q2 = tanalys.question2(
                    errors,
                    real,
                    severity=severity,
                    horizon=horizon,
                    metric=metric,
                )
                parts.append(
                    q2.assign(severity=severity, horizon=horizon, metric=metric)
                )
    return pd.concat(parts, ignore_index=True)


def q2_preset_rule(grid: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the rule for question 2 that `progress.md` gives (Dec 2).

    Supported if the difference excludes 0 under covariate shift and is within
    +-10 points under concept drift. Anything else is inconclusive.
    """
    df = grid[
        (grid["horizon"] == tconfig.MAIN_HORIZON)
        & (grid["metric"] == "mae")
        & grid["shift"].isin(["covariate", "concept"])
    ]
    rows = []
    for (severity, phase), group in df.groupby(["severity", "phase"]):
        cov = group[group["shift"] == "covariate"].iloc[0]
        con = group[group["shift"] == "concept"].iloc[0]
        excludes_0 = bool(cov["diff_high"] < 0 or cov["diff_low"] > 0)
        within = bool(con["equivalent"])
        rows.append(
            {
                "severity": severity,
                "phase": phase,
                "covariate_excludes_0": excludes_0,
                "concept_within_10": within,
                "verdict": "supported"
                if excludes_0 and within
                else "inconclusive",
            }
        )
    return pd.DataFrame(rows)


def q2_by_dataset(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the families on each real dataset, and without each of them.
    """
    real = list(tconfig.REAL_DATASETS)
    parts = []
    for severity in tconfig.SEVERITIES:
        for dataset in real:
            for case, datasets in (
                ("only", [dataset]),
                ("without", [d for d in real if d != dataset]),
            ):
                q2 = tanalys.question2(errors, datasets, severity=severity)
                parts.append(
                    q2.assign(severity=severity, dataset=dataset, case=case)
                )
    return pd.concat(parts, ignore_index=True)


def q2_without_swpp(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the families without SWPP, whose values often repeat after the shift.
    """
    errors = errors[
        ~((errors["dataset"] == "energy") & (errors["uid"] == "SWPP"))
    ]
    return tanalys.question2(errors, list(tconfig.REAL_DATASETS))


def q1_by_severity(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Test the agreement of the rankings at each severity.
    """
    parts = []
    for severity in tconfig.SEVERITIES:
        table, _ = tanalys.question1(
            errors, list(tconfig.REAL_DATASETS), severity=severity
        )
        parts.append(table.assign(severity=severity))
    return pd.concat(parts, ignore_index=True)


def q4a_by_severity(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the choices of the model at each severity.
    """
    parts = []
    for severity in tconfig.SEVERITIES:
        _, test = tanalys.question4a(errors, list(tconfig.DATASETS), severity)
        parts.append(test.assign(severity=severity))
    return pd.concat(parts, ignore_index=True)


def concept_by_horizon() -> pd.DataFrame:
    """
    Average the adjusted degradation of each model over the real datasets.
    """
    df = pd.read_csv(tconfig.TABLES_DIR / "degradation.csv")
    df = df[
        df["dataset"].isin(tconfig.REAL_DATASETS)
        & (df["shift"] == "concept")
        & (df["severity"] == 1.0)
    ]
    return df.groupby(["phase", "horizon", "model"], as_index=False)[
        "delta_adj"
    ].mean()


def false_alarms_by_dataset() -> pd.DataFrame:
    """
    Test if the false alarms of each dataset exceed the target of 5%.

    The streams of one dataset share series and dates, so the p-values are too
    small: they only rank the datasets.
    """
    alarms = pd.read_parquet(tconfig.CACHE_DIR / "alarms.parquet")
    table = tanalys.summarize_alarms(alarms, ["detector", "dataset"])
    table = table[table["detector"].isin(tconfig.DETECTORS + ("visible",))]
    table["n_false"] = (table["fpr"] * table["n_clean"]).round().astype(int)
    table["p_above_target"] = [
        scipy.stats.binomtest(
            k, n, tconfig.TARGET_FPR, alternative="greater"
        ).pvalue
        for k, n in zip(table["n_false"], table["n_clean"], strict=False)
    ]
    return table[
        ["detector", "dataset", "fpr", "n_false", "n_clean", "p_above_target"]
    ]


def main() -> None:
    errors = pd.read_parquet(tconfig.CACHE_DIR / "errors.parquet")
    grid = q2_grid(errors)
    _save(grid, "q2_grid")
    _save(q2_preset_rule(grid), "q2_preset_rule")
    _save(q2_by_dataset(errors), "q2_by_dataset")
    _save(q2_without_swpp(errors), "q2_without_swpp")
    _save(q1_by_severity(errors), "q1_by_severity")
    _save(q4a_by_severity(errors), "q4a_by_severity")
    _save(concept_by_horizon(), "concept_by_horizon")
    _save(false_alarms_by_dataset(), "q3_false_alarms_by_dataset")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
