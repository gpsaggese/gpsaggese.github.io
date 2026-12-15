"""
Stage 3.4's taxonomy: the solver-checked labels on made-up positions, and the
build on 3.2's local records (skipped when they are absent). No network.
"""

import copy
import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_sokoban_taxonomy.py"
    spec = importlib.util.spec_from_file_location("taxonomy_builder", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TAX = _builder()
SOURCE = m4offl.EXPERIMENTS / TAX.SOURCE
LOCAL = (SOURCE / "store").exists() and (
    m4offl.EXPERIMENTS / TAX.BLAME / "report.json"
).exists()


def test_revisits_counts_wasted_steps() -> None:
    a, b, c = ("a", frozenset()), ("b", frozenset()), ("c", frozenset())
    # Positions 0..4: a b c b a; the command covers steps 1..4.
    positions = [a, b, c, b, a]
    out = TAX.revisits(positions, 0, 4)
    assert out == [
        {"step": 3, "earlier_step": 1, "wasted": 2},
        {"step": 4, "earlier_step": 0, "wasted": 4},
    ]
    # A command that only reaches new positions revisits nothing.
    assert TAX.revisits([a, b, c], 0, 2) == []


@pytest.mark.parametrize(
    "before,after,dead,expected",
    [
        # Winnable within the budget, then not, still solvable: budget loss.
        (
            {"win": True, "solvable": True},
            {"win": False, "solvable": True},
            False,
            {
                "irreversible_loss": False,
                "budget_exhausted_while_winnable": True,
            },
        ),
        # Solvable, then proven unsolvable: irreversible, not a budget loss.
        (
            {"win": True, "solvable": True},
            {"win": False, "solvable": False},
            False,
            {
                "irreversible_loss": True,
                "budget_exhausted_while_winnable": False,
            },
        ),
        # The solver could not decide after the command: both unknown.
        (
            {"win": True, "solvable": True},
            {"win": False, "solvable": None},
            False,
            {"irreversible_loss": None, "budget_exhausted_while_winnable": None},
        ),
        # A dead-square push is irreversible whatever the solver says.
        (
            {"win": False, "solvable": True},
            {"win": False, "solvable": None},
            True,
            {"irreversible_loss": True, "budget_exhausted_while_winnable": None},
        ),
    ],
)
def test_auto_labels(before, after, dead, expected) -> None:
    out = TAX.auto_labels(before, after, dead, [])
    assert {k: out[k] for k in expected} == expected
    assert out["revisiting_states"] is False


@pytest.mark.skipif(not LOCAL, reason="3.2's store is local only (not in git)")
def test_build_on_local_records(tmp_path: pathlib.Path) -> None:
    tax = TAX.build(SOURCE, m4offl.EXPERIMENTS / TAX.BLAME, tmp_path)
    rows = tax["decisions"]
    assert len(rows) == 127 and sum(r["profiled"] for r in rows) == 20
    # Every pivot loses the game one way: budget or irreversible, not both.
    pivots = [r for r in rows if r["at_pivot"]]
    assert len(pivots) == 6
    for r in pivots:
        lab = r["labels"]
        assert lab["budget_exhausted_while_winnable"] != lab["irreversible_loss"]
        assert r["before"]["win"] and not r["after"]["win"]
    # Without the claim review, the claim label is pending, not False.
    assert all(
        r["labels"]["false_claim_about_environment"] is None for r in rows
    )
    assert tax["summary"]["claims_reviewed"] == 0


def _row(win: bool, solvable: bool, revisit: bool, wasted: int) -> dict:
    return {
        "labels": {"revisiting_states": revisit},
        "before": {"win": win, "solvable": solvable},
        "profiled": win,
        "at_pivot": False,
        "revisits": [{"wasted": wasted}] if revisit else [],
    }


def test_revisit_split_by_winnability() -> None:
    rows = [
        _row(True, True, True, 2),
        _row(False, True, True, 4),
        _row(False, False, True, 6),
        _row(False, False, False, 0),
    ]
    out = TAX.revisit_split(rows)
    assert out["decisions"] == 3
    assert out["while_winnable"]["decisions"] == 1
    assert out["while_winnable"]["wasted_steps"] == 2
    lost = out["after_budget_lost"]
    assert (lost["decisions"], lost["wasted_steps"]) == (2, 10)
    assert (lost["solvable_without_budget"], lost["unsolvable"]) == (1, 1)


@pytest.mark.skipif(not LOCAL, reason="3.2's store is local only (not in git)")
def test_second_review_keeps_the_first(tmp_path: pathlib.Path) -> None:
    stage = m4offl.EXPERIMENTS / TAX.STAGE
    first = json.loads((stage / TAX.CLAIMS).read_text())
    second = json.loads((stage / TAX.SECOND).read_text())
    (tmp_path / TAX.CLAIMS).write_text(json.dumps(first))
    tax = TAX.build(SOURCE, m4offl.EXPERIMENTS / TAX.BLAME, tmp_path)
    reviewed = TAX.apply_second_review(tax, first, second)
    label = "false_claim_about_environment"
    # The first review is left as it was; only the copy changes.
    assert tax["summary"]["label_counts"][label]["decisions"] == 19
    assert reviewed["summary"]["label_counts"][label]["decisions"] == 18
    res = reviewed["summary"]["resignation"]
    assert (res[TAX.RESIGNATION], res[TAX.LATE]) == (8, 3)
    split = reviewed["summary"]["revisits"]
    assert split["while_winnable"]["decisions"] == 9
    assert split["after_budget_lost"]["decisions"] == 58
    # A late resignation is checked: one on a still-winnable decision fails.
    bad = copy.deepcopy(second)
    bad["items"][3]["decisions"]["medium-train-000-19:d03"] = {
        "add_new_labels": [TAX.LATE]
    }
    with pytest.raises(AssertionError):
        TAX.apply_second_review(tax, first, bad)
