"""
Check that the numbers in the text match the tables.

Import as:

import test.test_report as ttesrepo
"""

import re
from typing import List, Tuple

import pandas as pd
import pytest

import tsshift.config as tconfig

REPORT = (tconfig.ROOT / "report" / "report.md").read_text()
README = (tconfig.ROOT / "README.md").read_text()
NOTEBOOK = (tconfig.ROOT / "tsshift.example.py").read_text()


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(tconfig.TABLES_DIR / f"{name}.csv")


def _interval(value: float, low: float, high: float) -> str:
    return f"{value:.2f} [{low:.2f}, {high:.2f}]"


def _percent(value: float) -> str:
    return f"{100 * value:+.0f}%"


def _section(title: str) -> str:
    """
    Return the text of a section of the report, up to the next heading.
    """
    start = REPORT.index(f"### {title}\n")
    end = REPORT.find("\n#", start + 1)
    return REPORT[start:end]


def _cases() -> List[Tuple[str, str, str]]:
    """
    List (name, text, expected string in the text).
    """
    out = []
    # Question 1.
    q1 = _read("q1_agreement_real")
    for row in q1.itertuples():
        phase = "-" if row.phase == "label" else row.phase.capitalize()
        out.append(
            (
                f"q1 {row.shift} {row.phase}",
                REPORT,
                f"| {row.shift.capitalize()} | {phase} | {row.kendall_w:.2f} "
                f"| [{row.w_low:.2f}, {row.w_high:.2f}] |",
            )
        )
    n_flips, n_confirmed = q1["n_flips"].sum(), q1["n_flips_t_test"].sum()
    out.append(("flips", REPORT, f"- {n_flips} pairs of models"))
    out.append(
        ("flips t-test", REPORT, f"only {n_confirmed} with paired t-tests")
    )
    out.append(
        ("flips notebook", NOTEBOOK, f"{n_flips} flips in the Bonferroni")
    )
    # Question 2.
    for column, name in ((1, "real"), (2, "arima"), (3, "scaled")):
        for row in _read(f"q2_families_{name}").itertuples():
            if row.shift in ("covariate", "concept"):
                out.append(
                    (
                        f"q2 {name} {row.shift} {row.phase}",
                        f"{column}|" + REPORT,
                        _interval(row.diff, row.diff_low, row.diff_high),
                    )
                )
    cells = (
        _read("q2_cells")
        .query(
            "classical == 'all' and shift == 'concept' and phase == 'settled'"
        )
        .iloc[0]
    )
    out.append(
        (
            "cells",
            REPORT,
            f"concept settled [{cells.dataset_low:.2f}, "
            f"{cells.dataset_high:.2f}]",
        )
    )
    # Question 3.
    for row in _read("q3_overall").itertuples():
        if "default" not in row.detector and row.detector != "visible":
            out.append(
                (
                    f"q3 {row.detector}",
                    REPORT.lower(),
                    f"| {row.detector} | {100 * row.miss:.0f}% | "
                    f"{row.median_lead:.0f} "
                    f"| {row.mean_lead:.1f} | {100 * row.fpr:.0f}% |",
                )
            )
    # Question 4.
    q4 = (
        _read("q4b_test")
        .query(
            "shift == 'all shifts' and calibration == 'original' and dataset "
            "== 'all'"
        )
        .set_index("model")
    )
    saving = f"{100 * q4.loc['all', 'retrain_saving']:.0f}% "
    for name, doc in (
        ("report", REPORT),
        ("readme", README),
        ("notebook", NOTEBOOK),
    ):
        out.append((f"saving {name}", doc, saving))
    q4a = _read("q4a_test").set_index(["phase", "rule"])[
        "error_change_vs_accuracy"
    ]
    for rule in ("robustness", "combined"):
        for phase in ("transition", "settled"):
            out.append(
                (f"q4a {rule} {phase}", REPORT, _percent(q4a[(phase, rule)]))
            )
    # Units.
    units = _read("units").set_index(["unit", "model"])["delta_adj"]
    for model in ("arima", "prophet"):
        out.append(
            (
                f"units {model}",
                re.sub(r"\s+", " ", REPORT),
                f"from {100 * units[('fahrenheit', model)]:.0f}% to "
                f"{100 * units[('celsius', model)]:.0f}%",
            )
        )
    return out


@pytest.mark.parametrize("name,text,expected", _cases(), ids=lambda x: x[:40])
def test_number(name: str, text: str, expected: str) -> None:
    if text[:2] in ("1|", "2|", "3|"):
        # Check the right column of the table of families.
        shift, phase = name.split()[2:]
        start = f"| {shift.capitalize()}, {phase} |"
        families = _section("Question 2: families")
        line = next(x for x in families.splitlines() if x.startswith(start))
        text = line.split("|")[1 + int(text[0])]
    assert expected.replace("-0.00", "0.00") in text.replace("-0.00", "0.00"), (
        name
    )


def test_supported() -> None:
    # The verdicts of the report depend on these.
    q1 = _read("q1_agreement_real")
    passing = q1[q1["supported"]][["shift", "phase"]].values.tolist()
    assert passing == [["concept", "settled"]]
    q3 = _read("q3_overall").set_index("detector")
    assert all(q3.loc[d, "median_lead"] <= 0 for d in tconfig.DETECTORS)
    q2 = _read("q2_families_real").set_index(["shift", "phase"])
    for phase in ("transition", "settled"):
        assert q2.loc[("covariate", phase), "diff_high"] < 0
        assert not q2.loc[("concept", phase), "equivalent"]
    assert q2.loc[("concept", "settled"), "diff_high"] < -tconfig.Q2_EQUIVALENCE


def test_all_mentions() -> None:
    """
    Check the verdicts, whose numbers are repeated, in all their mentions.
    """
    text = re.sub(r"\s+", " ", REPORT)
    verdicts = [
        x for x in REPORT.splitlines() if re.match(r"\| H\d[ab]? \| \*\*", x)
    ]
    q2 = _read("q2_families_real").set_index(["shift", "phase"])
    for hypothesis, case in (
        ("H2a", ("covariate", "transition")),
        ("H2b", ("concept", "settled")),
        ("H2b", ("concept", "transition")),
    ):
        line = next(x for x in verdicts if x.startswith(f"| {hypothesis} "))
        x = q2.loc[case]
        assert _interval(x["diff"], x.diff_low, x.diff_high) in line
    q3 = (
        _read("q3_overall")
        .set_index("detector")
        .loc[list(tconfig.DETECTORS), "miss"]
    )
    line = next(x for x in verdicts if x.startswith("| H3 "))
    assert f"misses {100 * q3.min():.0f}-{100 * q3.max():.0f}%" in line
    for stale in ("6.7%", "86%", "[3.7, 9.8]", "7.8%", "[5.3, 10.5]"):
        # A whole number: "-17.8%" does not contain the stale "7.8%".
        assert not re.search(r"(?<![\d.])" + re.escape(stale), text), stale


def test_severity_tables() -> None:
    """
    Check every cell of the tables by severity and horizon.
    """
    text = _section("Severity, horizon, and metric")
    grid = _read("q2_grid").query("metric == 'mae'")
    for shift in ("covariate", "concept"):
        for phase in ("transition", "settled"):
            part = grid[(grid["shift"] == shift) & (grid["phase"] == phase)]
            cells = [
                _interval(r["diff"], r.diff_low, r.diff_high)
                for _, r in part[part["horizon"] == 7]
                .sort_values("severity")
                .iterrows()
            ]
            row = (
                f"| {shift.capitalize()}, {phase} | " + " | ".join(cells) + " |"
            )
            assert row in text, row
    concept = grid[(grid["shift"] == "concept") & (grid["severity"] == 1.0)]
    for phase in ("transition", "settled"):
        part = concept[concept["phase"] == phase].sort_values("horizon")
        cells = [
            _interval(r["diff"], r.diff_low, r.diff_high)
            for _, r in part.iterrows()
        ]
        row = f"| {phase.capitalize()} | " + " | ".join(cells) + " |"
        assert row.replace("-0.00", "0.00") in text.replace("-0.00", "0.00"), row
    q4a = _read("q4a_by_severity")
    for rule in ("robustness", "combined"):
        for phase in ("transition", "settled"):
            part = q4a[(q4a["rule"] == rule) & (q4a["phase"] == phase)]
            cells = [
                f"{100 * r.error_change_vs_accuracy:+.1f}% [{100 * r.low:.1f}, "
                f"{100 * r.high:.1f}]"
                for _, r in part.sort_values("severity").iterrows()
            ]
            row = f"| `{rule}`, {phase} | " + " | ".join(cells) + " |"
            assert row in text, row
    q1 = _read("q1_by_severity")
    passing = {
        s: q1[(q1["severity"] == s) & q1["supported"]][
            ["shift", "phase"]
        ].values.tolist()
        for s in tconfig.SEVERITIES
    }
    assert passing == {
        0.25: [],
        0.5: [["temporal", "settled"]],
        1.0: [["concept", "settled"]],
    }


def test_preset_rule() -> None:
    """
    Check the verdict of the joint rule of `progress.md` for question 2.
    """
    rule = _read("q2_preset_rule")
    supported = sorted(rule[rule["verdict"] == "supported"]["severity"].unique())
    inconclusive = sorted(
        rule[rule["verdict"] == "inconclusive"]["severity"].unique()
    )
    assert (supported, inconclusive) == ([0.25, 0.5], [1.0])
    line = next(x for x in REPORT.splitlines() if x.startswith("| Q2 | Pre-set"))
    assert "supported at severities 0.25 and 0.5" in line
    assert "inconclusive at severity 1" in line


def test_dataset_table() -> None:
    """
    Check the table of the families by dataset, at severity 1.
    """
    text = _section("Question 2: families")
    df = _read("q2_by_dataset").query("severity == 1.0")
    for case in ("only", "without"):
        for dataset in tconfig.REAL_DATASETS:
            part = df[(df["case"] == case) & (df["dataset"] == dataset)]
            part = part.set_index(["shift", "phase"])
            cells = [
                _interval(*part.loc[(s, p), ["diff", "diff_low", "diff_high"]])
                for s in ("covariate", "concept")
                for p in ("transition", "settled")
            ]
            name = (
                f"{dataset.capitalize()} only"
                if case == "only"
                else f"Without {dataset}"
            )
            row = f"| {name} | " + " | ".join(cells) + " |"
            assert row in text, row
    without = df[(df["case"] == "without") & (df["dataset"] == "energy")]
    assert without[without["shift"] == "concept"]["equivalent"].all()
    finance = df[(df["case"] == "only") & (df["dataset"] == "finance")]
    assert (
        finance.query(
            "shift == 'covariate' and phase == 'transition'"
        ).diff_low.iloc[0]
        > 0
    )


def test_events() -> None:
    """
    Check the range of the change of the error around each real event.
    """
    text = re.sub(r"\s+", " ", _section("Real events and controls"))
    events = _read("events").groupby("event")["ratio"]
    low, high, down = (
        events.min(),
        events.max(),
        events.apply(lambda x: (x < 0).sum()),
    )
    for event in ("COVID crash", "Tariff shock", "Winter Storm Uri"):
        assert f"{100 * low[event]:.0f}-{100 * high[event]:.0f}%" in text, event
    dome = "Pacific Northwest heat dome"
    assert f"{100 * low[dome]:.0f}% to {100 * high[dome]:+.0f}%" in text
    assert f"falls for {down[dome]} of 7" in text
    assert f"falls for {down['COVID lockdowns']} of 7" in text


def test_data_numbers() -> None:
    """
    Check the extreme values and the cleaning counts of the data section.
    """
    text = re.sub(r"\s+", " ", REPORT)
    raw = _read("energy_raw_extremes").set_index("uid")
    assert f"up to {raw.loc['TVA', 'max_mw'] / 1000:.0f} GW for TVA" in text
    assert f"whose median is {raw.loc['TVA', 'median_mw'] / 1000:.0f} GW" in text
    assert f"{raw.loc['PJM', 'max_mw']} MW for PJM, whose median" in text
    assert f"is {raw.loc['PJM', 'median_mw'] / 1000:.0f} GW" in text
    energy = _read("data_quality_energy").set_index("unique_id")
    weather = _read("data_quality_weather")
    assert (
        f"masks the days that they distort: {energy.n_outliers.sum()} days in "
        "energy" in text
    )
    assert f"and {weather.n_outliers.sum()} in weather" in text
    assert (
        f"filled with the last value: {energy.n_filled.sum()} days in energy"
        in text
    )
    assert f"({energy.loc['FPL', 'n_filled']} of them for FPL" in text
    assert (
        f"at most {energy.longest_gap.max()} in a row), "
        f"{weather.n_filled.sum()} in weather" in text
    )


def test_caveats() -> None:
    """
    Check the numbers of the caveats on label shift and false alarms.
    """
    text = re.sub(r"\s+", " ", REPORT)
    rho = _read("label_target_error").groupby("dataset")["rho"].median()
    assert (
        f"(median rank correlation {rho['energy']:.2f} and {rho['finance']:.2f}"
        in text
    )
    assert f"on weather ({rho['weather']:.2f})" in text
    deg = _read("degradation").query(
        "shift == 'label' and horizon == 7 and dataset == 'finance' and "
        "severity == 1"
    )["delta_adj"]
    assert (
        f"up to {100 * deg.min():.0f}-{100 * deg.max():.0f}% on finance" in text
    )
    fa = _read("q3_false_alarms_by_dataset").query("dataset == 'weather'")
    fa = fa.set_index("detector")
    for name, detector in (("rolling error", "visible"), ("ADWIN", "adwin")):
        assert f"{name} ({100 * fa.loc[detector, 'fpr']:.0f}%" in text, name
    assert f"Wasserstein ({100 * fa.loc['wasserstein', 'fpr']:.0f}%)" in text
    above = fa[fa["p_above_target"] < 0.05].index
    assert set(above) == {"visible", "adwin", "wasserstein"}


def test_concept_variance() -> None:
    """
    Check the properties of the concept shift and its variance-kept variant.
    """
    text = REPORT
    props = _read("concept_shift_properties").query("variant == 'original'")
    for dataset in tconfig.REAL_DATASETS:
        x = props[props["dataset"] == dataset]
        top, low = x[x["severity"] == 1.0], x[x["severity"] < 1.0]

        def f(c: pd.Series) -> str:
            return f"{c.median():.2f} [{c.min():.2f}, {c.max():.2f}]"

        row = (
            f"| {dataset.capitalize()} | {top.coef_before.median():.2f} | "
            f"{top.coef_target.median():.2f} | {f(top.coef_after)} | "
            f"{f(top.variance_ratio)} | {f(low.variance_ratio)} |"
        )
        assert row in text, row
    assert (
        _read("concept_shift_properties")
        .query("variant == 'keep_variance'")["variance_ratio"]
        .sub(1)
        .abs()
        .max()
        < 1e-9
    )
    grid = _read("q2_grid").query(
        "shift == 'concept' and metric == 'mae' and horizon == 7"
    )
    var = _read("q2_concept_var").query("horizon == 7")
    for severity in tconfig.SEVERITIES:
        for phase in ("transition", "settled"):
            a = grid.query("severity == @severity and phase == @phase").iloc[0]
            b = var.query("severity == @severity and phase == @phase").iloc[0]
            row = (
                f"| {severity:g}, {phase} | "
                f"{_interval(a['diff'], a.diff_low, a.diff_high)} "
                f"| {_interval(b['diff'], b.diff_low, b.diff_high)} |"
            )
            assert row in text, row
            assert a.equivalent == b.equivalent


def test_retrain_tables() -> None:
    """
    Check the tables of question 4b, for both calibrations of the alarm.
    """
    text = _section("Question 4: decisions")
    test = _read("q4b_test").query("shift == 'all shifts'")

    def cell(calibration: str, model: str, dataset: str) -> str:
        x = test.query(
            "calibration == @calibration and model == @model and dataset == "
            "@dataset"
        ).iloc[0]
        low, high = 100 * x.low, 100 * x.high
        return f"{100 * x.alarm_vs_schedule:+.1f}% [{low:.1f}, {high:.1f}]"

    rows = [("All (datasets equal)", "all", "all")]
    rows += [(d.capitalize(), "all", d) for d in tconfig.DATASETS]
    rows += [
        ("ARIMA", "arima", "all"),
        ("ESN", "esn", "all"),
        ("Prophet", "prophet", "all"),
    ]
    for name, model, dataset in rows:
        row = (
            f"| {name} | {cell('original', model, dataset)} | "
            f"{cell('matched', model, dataset)} |"
        )
        assert row in text, row
    rates = _read("q4b_alarm_rates").set_index(
        ["calibration", "dataset", "shift"]
    )
    rates = rates["any_retrain"]
    for dataset in ("all",) + tconfig.DATASETS:
        row = (
            f"| Without shift, with a retrain ({dataset}) | "
            f"{100 * rates[('original', dataset, 'none')]:.0f}% | "
            f"{100 * rates[('matched', dataset, 'none')]:.0f}% |"
        )
        assert row in text, row
    for shift in tconfig.SERIES_SHIFTS:
        row = (
            f"| {shift.capitalize()} shift, never retrained | "
            f"{100 * (1 - rates[('original', 'all', shift)]):.0f}% | "
            f"{100 * (1 - rates[('matched', 'all', shift)]):.0f}% |"
        )
        assert row in text, row
    overall = test.query("model == 'all' and dataset == 'all'").set_index(
        "calibration"
    )
    assert not overall["supported"].any()
    verdict = next(x for x in REPORT.splitlines() if x.startswith("| H4b | **"))
    assert cell("original", "all", "all") in verdict
    assert cell("matched", "all", "all") in verdict


def test_swpp() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    rep = _read("repeated_values").query("dataset == 'energy'").set_index("uid")
    assert f"In SWPP, {rep.loc['SWPP', 'after_t0']} days after" in text
    assert f"({rep.loc['SWPP', 'clean']} in the clean period)" in text
    others = rep.drop(index="SWPP")[["clean", "after_t0"]].max().max()
    assert f"at most {others} in the other energy series" in text
    q = _read("q2_without_swpp").set_index(["shift", "phase"])["diff"]
    values = [
        q[(s, p)]
        for s in ("covariate", "concept")
        for p in ("transition", "settled")
    ]
    assert "({:.2f}, {:.2f}, {:.2f}, and {:.2f} for".format(*values) in text
    assert all(v < 0 for v in values)


def test_revisions() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    rev = _read("energy_revisions").set_index("unique_id")
    assert f"changes {len(rev)} of {rev.n_common.iloc[0]} daily" in text
    assert f"SOCO by {100 * rev.loc['SOCO', 'relative_change']:.1f}%" in text
    assert abs(rev.loc["DUK", "relative_change"]) < 1e-4
    assert (pd.to_datetime(rev["ds"]) > "2026-06-29").all()


def test_esn_seeds() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    seeds = _read("esn_seeds")
    esn = seeds[seeds["model"] == "esn"].groupby("dataset")["delta_adj"]
    low, high = esn.min(), esn.max()
    assert (
        f"{100 * low['energy']:.0f}-{100 * high['energy']:.0f}% on energy and "
        f"{100 * low['weather']:.0f}-{100 * high['weather']:.0f}% on weather"
    ) in text
    assert seeds[seeds["model"] == "esn_scaled"]["delta_adj"].abs().max() < 1e-9
    # Seed 0 is the one of the study.
    deg = (
        _read("degradation")
        .query(
            "shift == 'covariate' and severity == 1 and horizon == 7 and phase "
            "== 'settled'"
            " and model == 'esn'"
        )
        .set_index("dataset")["delta_adj"]
    )
    zero = seeds.query("model == 'esn' and seed == 0").set_index("dataset")[
        "delta_adj"
    ]
    for dataset in ("energy", "weather"):
        assert abs(zero[dataset] - deg[dataset]) < 1e-3


def test_river_agreement() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    df = _read("detector_agreement_river").set_index("detector")
    counts = [
        "n_streams",
        "alarms_ours",
        "alarms_river",
        "same_alarm_or_not",
        "same_step",
    ]
    df[counts] = df[counts].astype(int)
    ddm, adwin = df.loc["ddm"], df.loc["adwin"]
    assert f"On {int(ddm.n_streams)} simulated streams" in text
    assert f"alarm or no alarm in {int(ddm.same_alarm_or_not)} streams" in text
    assert f"at the same step in {int(ddm.same_step)};" in text
    assert f"our ADWIN agrees in {int(adwin.same_alarm_or_not)} streams" in text
    assert int(adwin.same_step) == 0 and "never at the same step" in text
    assert f"(median gap {adwin.median_step_gap:.0f} steps)" in text
    assert (
        f"({int(adwin.alarms_ours)} against {int(adwin.alarms_river)} streams)"
        in text
    )


def test_moirai_settings() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    patch = _read("moirai_patch").groupby("patch")["mase"].mean()
    assert (
        "MASE {:.3f}, {:.3f}, and {:.3f}".format(patch[8], patch[16], patch[32])
        in text
    )
    assert patch.idxmin() == 16
    sine = _read("sine_check").set_index("model")["mae"]
    assert f"Moirai has an MAE of {sine['moirai']:.1f}" in text
    assert (
        f"at most {sine.drop('moirai').max():.2f} for the other models" in text
    )


def test_q4a_real() -> None:
    text = re.sub(r"\s+", " ", REPORT)
    real = _read("q4a_test_real").set_index(["phase", "rule"])[
        "error_change_vs_accuracy"
    ]
    assert (
        f"changes the error by {100 * real[('transition', 'robustness')]:.0f}% "
        f"(transition) and {100 * real[('settled', 'robustness')]:.0f}% "
        "(settled)"
    ) in text
