"""The figure of the paper comes from the tables of the frozen analyses."""

import pandas as pd
import pytest
from tailcofool.experiments import common
from tailcofool.experiments import paper_figures as pfig

SUMMARY = common.ROOT / "results_summary"


def toy_summary(folder, shift):
    """The three tables that the figure reads for one run, with the rows it needs."""
    for tag, lift in (("", 1.5), ("_last", 2.5)):
        base = {
            "readout": "lift",
            "population": "finished",
            "control": "length bands",
            "level": "top 10%",
            "group": "mixed pairs",
            "estimate": lift + shift,
            "lo": lift + shift - 0.1,
            "hi": lift + shift + 0.2,
        }
        others = [
            base | {"group": "reward pair", "estimate": 9.0},
            base | {"level": "top 5%", "estimate": 8.0},
            base | {"population": "all", "estimate": 7.0},
            base | {"readout": "calibrated excess", "estimate": 6.0},
        ]
        pd.DataFrame([base, *others]).to_csv(
            folder / f"gpu_process_model{tag}_detail.csv", index=False
        )
    rows = []
    for k, (_, name, _, _) in enumerate(pfig.ACCURACY):
        diff = k + shift
        rows.append((name, 25, 60.0 + diff, 60.0, diff, diff - 0.5, diff + 1.0))
        rows.append((name, 64, 0.0, 0.0, 99.0, 98.0, 100.0))
    pd.DataFrame(
        rows, columns=["comparison", "n", "first", "second", "diff", "lo", "hi"]
    ).to_csv(folder / "gpu_process_followup.csv", index=False)


def test_readout_rows_come_from_the_tables(tmp_path):
    (tmp_path / "fresh").mkdir()
    toy_summary(tmp_path, 0.0)
    toy_summary(tmp_path / "fresh", 0.25)
    rows = pfig.readout_rows(tmp_path)
    assert list(rows.columns) == pfig.COLUMNS
    assert len(rows) == 2 * (len(pfig.LIFTS) + len(pfig.ACCURACY))
    r = rows.set_index(["run", "panel", "row"])
    assert tuple(r.loc[("first run", "A", "Mean")]) == (1.5, 1.4, 1.7)
    assert tuple(r.loc[("replication", "A", "Last step")]) == (2.75, 2.65, 2.95)
    # The row of the scores alone is last minus mean in the table and mean minus last here.
    assert tuple(r.loc[("first run", "B", "Alone")]) == (0.0, -1.0, 0.5)
    assert tuple(r.loc[("replication", "B", "Alone")]) == (-0.25, -1.25, 0.25)
    assert tuple(r.loc[("replication", "B", "With 8B")]) == (2.25, 1.75, 3.25)
    assert (rows.lo <= rows.estimate).all() and (rows.estimate <= rows.hi).all()


def test_readout_rows_reject_a_table_without_the_lift(tmp_path):
    (tmp_path / "fresh").mkdir()
    toy_summary(tmp_path, 0.0)
    toy_summary(tmp_path / "fresh", 0.25)
    path = tmp_path / "gpu_process_model_detail.csv"
    t = pd.read_csv(path)
    t[t.group != "mixed pairs"].to_csv(path, index=False)
    with pytest.raises(ValueError):
        pfig.readout_rows(tmp_path)


def test_make_writes_the_figure(tmp_path):
    (tmp_path / "fresh").mkdir()
    toy_summary(tmp_path, 0.0)
    toy_summary(tmp_path / "fresh", 0.25)
    rows = pfig.make(tmp_path, tmp_path / "figures")
    path = tmp_path / "figures" / pfig.READOUT
    assert path.read_bytes().startswith(b"%PDF")
    assert len(rows) == 14


def test_the_figure_plots_the_rows_of_the_frozen_tables():
    if not (SUMMARY / "fresh" / "gpu_process_followup.csv").exists():
        pytest.skip("the tables of the two runs are not here")
    r = pfig.readout_rows(SUMMARY).set_index(["run", "panel", "row"])
    for run, folder in (
        ("first run", SUMMARY),
        ("replication", SUMMARY / "fresh"),
    ):
        t = pd.read_csv(folder / "gpu_process_followup.csv")
        t = t[t.n == pfig.BUDGET].set_index("comparison")
        alone = t.loc["last minus mean, alone"]
        got = r.loc[(run, "B", "Alone")]
        assert tuple(got) == (-alone["diff"], -alone.hi, -alone.lo)
        pair = t.loc["pair with 8B: mean minus last"]
        got = r.loc[(run, "B", "With 8B")]
        assert tuple(got) == (pair["diff"], pair.lo, pair.hi)
