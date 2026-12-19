"""Hand-written statistics in the confirmation report; no network."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_m3_confirm as rep  # noqa: E402  (needs scripts/ on the path)


def test_holm_matches_hand_computation():
    # Sorted p = .01, .02, .04 -> 3*.01=.03, 2*.02=.04, 1*.04=.04 (monotone).
    assert rep.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert rep.holm([0.5, 0.9]) == [1.0, 1.0]


def test_spearman_with_ties_and_constant_input():
    assert rep.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rep.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert rep.ranks([5, 1, 5, 2]) == [3.5, 1.0, 3.5, 2.0]
    assert rep.spearman([0, 0, 0], [1, 2, 3]) is None


def test_floor_estimate_is_uninformative():
    e = rep.estimate(0, 30, 0, 30)
    assert e["G"] == 0 and e["informative"] is False
    assert rep.estimate(5, 30, 25, 30)["informative"] is True
