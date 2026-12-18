"""Every verifier column in the canonical tables has a metadata row with a valid role."""

from pathlib import Path

import pandas as pd
import pytest
from tailcofool.data import weaver

ROOT = Path(__file__).resolve().parents[1]
ROLES = {
    "orm",
    "prm",
    "judge_binary",
    "judge_continuous",
    "consensus",
    "exec",
    "control",
    "ensemble",
}


def test_metadata_roles_and_rename_map():
    meta = pd.read_csv(ROOT / "tailcofool" / "data" / "metadata.csv")
    assert meta.name.is_unique
    assert set(meta.role) <= ROLES
    mapped = set(weaver.VERIFIER_RENAME.values()) | set(weaver.DERIVED)
    assert mapped <= set(meta.name), mapped - set(meta.name)
    cols = meta.dropna(subset=["weaver_column"])
    assert dict(zip(cols.weaver_column, cols.name)) == {
        k: v for k, v in weaver.VERIFIER_RENAME.items()
    }
    prm = meta[meta.role == "prm"]
    assert set(prm.aggregation) == {"min", "max", "avg"}
    assert prm.groupby("group").size().min() == 3


@pytest.mark.skipif(
    not (ROOT / "data" / "canonical").exists(),
    reason="canonical tables not built",
)
def test_canonical_columns_have_metadata():
    meta = pd.read_csv(ROOT / "tailcofool" / "data" / "metadata.csv").set_index(
        "name"
    )
    for f in sorted((ROOT / "data" / "canonical").glob("weaver_*.parquet")):
        if f.stem.endswith("_texts") or f.stem.endswith("_problems"):
            continue
        cols = [
            c
            for c in pd.read_parquet(f, columns=None).columns
            if c.startswith("s__")
        ]
        missing = [c[3:] for c in cols if c[3:] not in meta.index]
        assert not missing, (f.name, missing)
