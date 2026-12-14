import numpy as np
import pytest
from src.strategies.risk_strategy import certainty_equivalent, risk_decision


def test_risk_neutral_matches_ev():
    assert certainty_equivalent([0, 100000], 0) == pytest.approx(50000)


def test_risk_aversion_reduces_ce():
    board = [0, 100000]
    assert certainty_equivalent(board, 2) < certainty_equivalent(board, 1) < certainty_equivalent(board, 0.5) < certainty_equivalent(board, 0)


def test_identical_prizes():
    assert certainty_equivalent([40000, 40000], 2) == pytest.approx(40000)


def test_acceptance():
    assert risk_decision([0, 100000], 40000, 0) == 0
    assert risk_decision([0, 100000], 40000, 2) == 1


def test_invalid_board():
    with pytest.raises(ValueError):
        certainty_equivalent([-1, 100], 1)


def test_risk_seeking_increases_ce():
    board = [0, 100000]
    assert certainty_equivalent(board, -0.3) > certainty_equivalent(board, 0)


def test_gamma_grid():
    from src.pipelines.evaluate_risk import GAMMAS
    assert len(GAMMAS) == 13
    assert GAMMAS[0] == -0.3
    assert GAMMAS[-1] == 0.3
    assert GAMMAS[6] == 0
