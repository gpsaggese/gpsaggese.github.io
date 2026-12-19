"""Checks of the fresh problem set of a replication run, on a toy pool (no download)."""

import importlib
from pathlib import Path

import pandas as pd
import pytest

HARNESS = Path(__file__).resolve().parents[1] / "harness"


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.syspath_prepend(str(HARNESS))
    return importlib.import_module("fresh_problems")


def toy():
    rows = [
        (f"test/algebra/{i}.json", f"problem {i}", str(i)) for i in range(40)
    ]
    rows += [
        (f"train/algebra/{i}.json", f"train problem {i}", "0") for i in range(20)
    ]
    rows += [
        ("test/geometry/1.json", "problem  7", "7"),  # the text of another row
        (
            "test/geometry/2.json",
            "used   text",
            "1",
        ),  # the text of a used problem
        ("test/geometry/3.json", "no answer", " "),
    ]
    pool = pd.DataFrame(rows, columns=["unique_id", "problem", "answer"])
    pool["level"], pool["subject"], pool["solution"] = "3", "Algebra", "..."
    used = pd.DataFrame(
        {
            "unique_id": ["test/algebra/0.json", "test/algebra/1.json", "x"],
            "problem": ["problem 0", "other", "used text"],
        }
    )
    return pool, used


def test_select_takes_unused_test_problems_only(fresh):
    pool, used = toy()
    out = fresh.select(pool, used, 20, seed=0)
    assert list(out.columns) == fresh.COLUMNS and len(out) == 20
    assert out.problem_id.tolist() == [f"mathfresh-{i:04d}" for i in range(20)]
    assert (
        out.unique_id.is_unique and out.unique_id.str.startswith("test/").all()
    )
    assert not out.unique_id.isin(used.unique_id).any()
    # A text that is used, or that occurs twice, and a problem without answer are left out.
    banned = {
        "test/geometry/1.json",
        "test/geometry/2.json",
        "test/geometry/3.json",
    }
    assert not (set(out.unique_id) & (banned | {"test/algebra/7.json"}))
    assert (out.dataset == "math500").all()
    gold = dict(zip(pool.unique_id, pool.answer))
    assert all(gold[u] == g for u, g in zip(out.unique_id, out.gold))
    assert out.unique_id.tolist() == sorted(out.unique_id)


def test_select_is_fixed_by_the_seed_and_refuses_a_small_pool(fresh):
    pool, used = toy()
    first = fresh.select(pool, used, 10, seed=0)
    assert first.equals(
        fresh.select(pool.sample(frac=1, random_state=3), used, 10, 0)
    )
    assert not first.unique_id.equals(
        fresh.select(pool, used, 10, seed=1).unique_id
    )
    # 40 test problems, minus 2 used ids and the 2 rows that share a text.
    assert len(fresh.select(pool, used, 37, seed=0)) == 37
    with pytest.raises(ValueError, match="Only 37"):
        fresh.select(pool, used, 38, seed=0)
