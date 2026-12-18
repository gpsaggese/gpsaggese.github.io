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


@pytest.mark.parametrize("board,gamma,offset,expected", [
    pytest.param([1., 3.], 0., 1e20, 2., id="large-offset-neutral"),
    pytest.param([1., 3.], .5, 1e20, 2., id="large-offset-concave"),
    pytest.param([1., 3.], 1., 1e20, 2., id="large-offset-log"),
    pytest.param([1., 3.], 2., 1e20, 2., id="large-offset-harmonic"),
    pytest.param([1e308, 1e308], 0., 1e308, 1e308, id="large-prizes-neutral"),
    pytest.param([1e308, 1e308], .5, 1e308, 1e308, id="large-prizes-concave"),
    pytest.param([1e308, 1e308], 1., 1e308, 1e308, id="large-prizes-log"),
    pytest.param([1e308, 1e308], 2., 1e308, 1e308, id="large-prizes-harmonic"),
    pytest.param([1e308, 1e308], 1e308, 1000., None, id="invalid-intermediate-raises"),
])
def test_extreme_scales_preserve_ce_or_raise_clearly(board, gamma, offset, expected):
    if expected is None:
        with pytest.raises(ValueError, match="board_list: 1 row.*certainty equivalent"):
            certainty_equivalent(board, gamma, offset)
    else:
        with np.errstate(over="raise", invalid="raise"):
            result = certainty_equivalent(board, gamma, offset)
        assert np.isfinite(result)
        assert result == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("gamma,expected", [
    (.999999, 1295.7718354024707), (1.000001, 1295.7690139302392),
    (-.3, 4064.199800315633), (-2., 6631.423832019784),
])
def test_near_log_and_negative_gamma_match_high_precision_values(gamma, expected):
    assert certainty_equivalent([0, 100, 10000], gamma) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("gamma", [-2., -.3, 0., .999999, 1., 1.000001, 2.])
@pytest.mark.parametrize("board", [[0., 0., 0.], [0., 1., 3.], [40000., 40000.]])
def test_ce_stays_within_prize_bounds_including_zero_boards(board, gamma):
    ce = certainty_equivalent(board, gamma)
    tolerance = 1e-10 * max(1., max(board))
    assert min(board) - tolerance <= ce <= max(board) + tolerance
    if max(board) == 0:
        assert ce == 0.


@pytest.mark.parametrize("offer", [np.nan, np.inf, -np.inf])
def test_nonfinite_offer_raises_instead_of_becoming_a_decision(offer):
    with pytest.raises(ValueError, match="offer"):
        risk_decision([0, 100], offer, 1.)
