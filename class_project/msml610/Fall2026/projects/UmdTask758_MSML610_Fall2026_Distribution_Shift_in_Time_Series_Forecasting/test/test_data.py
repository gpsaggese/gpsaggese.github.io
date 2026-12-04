"""
Test the cleaning and the build of the datasets, without downloads.

Import as:

import test.test_data as ttesdata
"""

import pandas as pd
import pytest

import tsshift.config as tconfig
import tsshift.data as tdata


def _fake(uid: str) -> pd.DataFrame:
    ds = pd.date_range("2024-01-01", periods=120)
    return pd.DataFrame({"unique_id": uid, "ds": ds, "y": range(1, 121)})


def test_build_all_creates_folders(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Build the datasets in a fresh clone, where `data` and `results/tables` are
    missing.
    """
    monkeypatch.setattr(tconfig, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tconfig, "TABLES_DIR", tmp_path / "results" / "tables")
    for name in ("energy", "finance", "weather"):
        monkeypatch.setattr(
            tdata, f"download_{name}", lambda name=name: _fake(name)
        )
    tdata.build_all()
    for name in ("energy", "finance", "weather"):
        assert (tmp_path / "data" / f"{name}.parquet").exists()
        assert (
            tmp_path / "results" / "tables" / f"data_quality_{name}.csv"
        ).exists()


def test_clean_fills_gaps_with_past_values() -> None:
    df = _fake("a").drop(index=[10, 11])
    out, report = tdata.clean(df, calendar="D")
    assert len(out) == 120
    assert out["y"].iloc[10] == out["y"].iloc[11] == out["y"].iloc[9]
    assert report["n_filled"].iloc[0] == 2
