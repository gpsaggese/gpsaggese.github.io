"""
Trace the numbers of the report and of the blog that `test_report.py` does not
check to the tables.

Import as:

import test.test_trace as ttestrac
"""

import re
from typing import List, Tuple

import pandas as pd
import pytest

import tsshift.config as tconfig

DETECTORS = ["ks", "wasserstein", "adwin", "ddm"]


def _text(*parts: str) -> str:
    return re.sub(r"\s+", " ", (tconfig.ROOT.joinpath(*parts)).read_text())


REPORT = _text("report", "report.md")
# The blog goes to the course website, so it may not be in this directory.
_BLOG_PARTS = (
    "blog",
    "draft.Distribution_Shift_in_Time_Series_Forecasting.md",
)
BLOG = (
    _text(*_BLOG_PARTS) if tconfig.ROOT.joinpath(*_BLOG_PARTS).exists() else ""
)


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(tconfig.TABLES_DIR / f"{name}.csv")


def _pct(value: float, low: float, high: float, sign: str = "") -> str:
    return f"{100 * value:{sign}.0f}% [{100 * low:.0f}, {100 * high:.0f}]"


def _cases() -> List[Tuple[str, str, str]]:
    """
    List (name, expected string, text).
    """
    out = []
    add = lambda name, s, text=REPORT: out.append((name, s, text))
    # Accuracy without shift.
    clean = _read("clean_accuracy").query("horizon == 7")
    best = clean.loc[clean.groupby("dataset")["mase"].idxmin()].set_index(
        "dataset"
    )
    for dataset, label in (
        ("energy", "ESN on energy"),
        ("finance", "TimesFM on finance"),
        ("synthetic", "ARIMA on synthetic data"),
        ("weather", "ESN on weather"),
    ):
        add(dataset, f"{label} ({best.loc[dataset, 'mase']:.2f})")
    foundation = clean["model"].isin(tconfig.FOUNDATION)
    gap = max(
        abs(
            g[foundation[g.index]].mase.min()
            - g[~foundation[g.index]].mase.min()
        )
        for _, g in clean.groupby("dataset")
    )
    add("gap", f"differ by at most {gap:.2f}")
    # Question 1.
    rel = _read("q1_reliability").set_index(["shift", "phase"])["split_half"]
    x = rel.loc[("covariate", "transition")]
    add("split covariate", f"(Spearman {x.min():.2f} to {x.max():.2f})")
    x = rel.loc[("concept", "transition")]
    add("split concept", f"({x.min():.2f} to {x.max():.2f})")
    cells = _read("q1_cells").set_index(["shift", "phase"])
    x = cells.loc[("covariate", "transition")]
    add(
        "dates",
        f"mean W is {x.w_across_dates:.2f} against {x.w_across_datasets:.2f}",
    )
    case = ("concept", "settled")
    spring = _read("q1_agreement_spring").set_index(["shift", "phase"]).loc[case]
    add("spring", f"spring date ({spring.kendall_w:.2f})")
    old = _read("q1_agreement_old").set_index(["shift", "phase"]).loc[case]
    add(
        "old",
        f"2023 date ({old.kendall_w:.2f} [{old.w_low:.2f}, {old.w_high:.2f}])",
    )
    # Question 2.
    q2 = (
        _read("q2_cells")
        .query("classical == 'all'")
        .set_index(["shift", "phase"])
    )
    x = q2.loc[("covariate", "settled")]
    add("cells", f"negative in {x.n_negative} of {x.n_cells}")
    a, b = q2.loc[("covariate", "transition")], q2.loc[("concept", "transition")]
    add(
        "cells",
        f"only in {a.n_negative} (covariate) and {b.n_negative} (concept)",
    )
    ablation = _read("normalization_ablation").query(
        "shift == 'covariate' and phase == 'settled'"
    )
    delta = ablation.set_index(["dataset", "model"])["delta_adj"]
    for dataset in ("energy", "weather"):
        a, b = delta[(dataset, "esn")], delta[(dataset, "esn_scaled")]
        add("H5", f"from {100 * a:.0f}% to {100 * b:.0f}% on {dataset}")
    clean2 = _read("normalization_ablation_clean").set_index(
        ["dataset", "model"]
    )
    mase = clean2["mase"]
    e0, e1 = mase[("energy", "esn")], mase[("energy", "esn_scaled")]
    add(
        "H5 clean",
        f"from {e0:.2f} to {e1:.2f} "
        f"on energy, and from {mase[('weather', 'esn')]:.2f} to "
        f"{mase[('weather', 'esn_scaled')]:.2f}",
    )
    add("blog H5", f"from {100 * delta[('energy', 'esn')]:.0f}% to 0%", BLOG)
    add(
        "blog clean",
        f"from {e0:.2f} to {e1:.2f}",
        BLOG,
    )
    context = _read("context_recovery")
    for dataset in ("synthetic", "energy"):
        steps = context[context["dataset"] == dataset].sort_values("context")
        values = [str(int(x)) for x in steps["recovery_steps"]]
        if dataset == "synthetic":
            add(
                "context",
                f"takes {', '.join(values[:-1])}, and {values[-1]} steps",
            )
        else:
            add("context", f"({', '.join(values)})")
    # Question 3.
    strong = _read("q3_strongest_severity").query("detector in @DETECTORS")
    add(
        "strong",
        f"misses are {100 * strong.miss.min():.0f}-"
        f"{100 * strong.miss.max():.0f}%",
    )
    harm = _read("q3_harmful").query("detector in @DETECTORS")
    add(
        "harm",
        f"misses of {100 * harm.miss.min():.0f}-{100 * harm.miss.max():.0f}%",
    )
    add(
        "harm lead",
        f"median lead is {harm.median_lead.min():.0f} to "
        f"{harm.median_lead.max():.0f}",
    )
    overall = _read("q3_overall").set_index("detector")
    fpr = 100 * overall.loc["ddm_default", "fpr"]
    add("ddm", f"and {fpr:.0f}% false alarms")
    add("blog ddm", f"on {fpr:.0f}% of the", BLOG)
    miss = overall.loc[DETECTORS, "miss"]
    add(
        "blog miss",
        f"missed {100 * miss.min():.0f}% to {100 * miss.max():.0f}%",
        BLOG,
    )
    # Question 4.
    sens = _read("q4a_sensitivity").set_index(["case", "phase", "rule"])
    for phase, rule, sign in (
        ("transition", "robustness", "+"),
        ("settled", "robustness", ""),
        ("transition", "combined", ""),
        ("settled", "combined", ""),
    ):
        x = sens.loc[("no covariate", phase, rule)]
        add(
            "no covariate", _pct(x.error_change_vs_accuracy, x.low, x.high, sign)
        )
    a = sens.loc[("no frozen models", "transition", "robustness")]
    b = sens.loc[("no frozen models", "settled", "robustness")]
    add(
        "no frozen",
        f"`robustness` is {100 * a.error_change_vs_accuracy:.0f}% and "
        f"{100 * b.error_change_vs_accuracy:+.0f}%",
    )
    by_severity = _read("q4a_by_severity").query("rule == 'robustness'")
    mild = by_severity.query("severity == 0.25")["error_change_vs_accuracy"]
    for name, text in (("abstract", REPORT), ("blog", BLOG)):
        add(
            f"{name} mild",
            f"by {100 * mild.min():.0f}-{100 * mild.max():.0f}%",
            text,
        )
    strong4 = by_severity.query("severity == 1")["error_change_vs_accuracy"]
    add("blog strong", f"by {-100 * strong4.mean():.0f}%", BLOG)
    test = _read("q4b_test").query(
        "shift == 'all shifts' and model == 'all' and dataset == 'all'"
    )
    test = test.set_index("calibration")
    for calibration in ("original", "matched"):
        x = 100 * test.loc[calibration, "alarm_vs_schedule"]
        add("blog q4b", f"error was {x:.1f}% larger", BLOG)
    saving = 100 * test.loc["original", "retrain_saving"]
    add("blog saving", f"needed {saving:.0f}% fewer", BLOG)
    # Families in the blog.
    q2r = _read("q2_families_real").set_index(["shift", "phase"])
    x = q2r.loc[("covariate", "transition")]
    add("blog covariate", f"{-100 * x['diff']:.0f} points less", BLOG)
    add(
        "blog interval",
        f"interval of {-100 * x.diff_high:.0f} to {-100 * x.diff_low:.0f}",
        BLOG,
    )
    x = q2r.loc[("concept", "settled")]
    add(
        "blog concept",
        f"degraded {-100 * x['diff']:.0f} points less "
        f"({-100 * x.diff_high:.0f} to {-100 * x.diff_low:.0f})",
        BLOG,
    )
    return out


def _check(source: str) -> None:
    """
    Check that `source` has all the numbers that are traced to it.
    """

    def z(t: str) -> str:
        return t.replace("-0.00", "0.00")

    cases = [(n, s) for n, s, text in _cases() if text is source]
    assert cases
    missing = [(n, s) for n, s in cases if z(s) not in z(source)]
    assert not missing, missing


def test_trace() -> None:
    _check(REPORT)


@pytest.mark.skipif(not BLOG, reason="The blog is not in this directory")
def test_trace_blog() -> None:
    _check(BLOG)
