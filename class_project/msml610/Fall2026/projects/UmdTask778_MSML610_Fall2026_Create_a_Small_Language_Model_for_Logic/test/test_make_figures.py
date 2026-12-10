"""
Unit tests for the helpers of `make_figures.py`.

The figures themselves are checked by looking at them; the tests cover the logic
that turns saved predictions into plotted numbers.
"""

from typing import Dict, List

import make_figures as mf
import numpy as np
import pytest


class Test_ops_of:
    def test_counts_the_operators_of_the_expression(self) -> None:
        assert mf._ops_of("Problem: 1 + 2 * 3 = ?\nSolution:\n") == 2

    def test_all_four_operators_and_a_long_expression(self) -> None:
        prompt = (
            "Problem: 94 * 55 + 217 / 7 + 203 + 246 - 3 / 3 / 1 = ?\nSolution:\n"
        )
        assert mf._ops_of(prompt) == 8

    def test_a_single_number_has_no_operation(self) -> None:
        assert mf._ops_of("Problem: 7 = ?\nSolution:\n") == 0

    def test_a_prompt_that_is_not_arithmetic_raises(self) -> None:
        with pytest.raises(ValueError):
            mf._ops_of(
                "Premises: Bob is big.\nQuestion: Is Bob big?\nSolution:\n"
            )


class Test_smooth:
    def test_constant_series_is_unchanged(self) -> None:
        out = mf._smooth([2.0] * 6, 3)
        assert out == pytest.approx(np.full(6, 2.0))

    def test_window_shrinks_at_the_ends(self) -> None:
        out = mf._smooth([0.0, 3.0, 6.0], 3)
        # Ends average two points, the middle averages three.
        assert out == pytest.approx([1.5, 3.0, 4.5])


class Test_power_law_fit:
    def test_recovers_an_exact_power_law(self) -> None:
        params = [1e6, 1e7, 1e8, 1e9]
        losses = [5.0 * p**-0.1 for p in params]
        fit = mf._power_law_fit(params, losses)
        assert fit["exponent"] == pytest.approx(0.1)
        assert fit["coefficient"] == pytest.approx(5.0)
        assert fit["r2"] == pytest.approx(1.0)

    def test_a_flat_loss_has_no_exponent(self) -> None:
        fit = mf._power_law_fit([1e6, 1e7, 1e8], [2.0, 2.0, 2.0])
        assert fit["exponent"] == pytest.approx(0.0, abs=1e-12)

    def test_fewer_than_three_points_raise(self) -> None:
        with pytest.raises(ValueError):
            mf._power_law_fit([1e6, 1e7], [2.0, 1.9])

    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError):
            mf._power_law_fit([1e6, 1e7, 1e8], [2.0, 1.9])


class Test_loss_at_tokens:
    def _val(self) -> Dict[str, List[float]]:
        return {"tokens": [100.0, 200.0, 400.0], "loss": [3.0, 2.0, 1.0]}

    def test_exact_at_a_logged_point(self) -> None:
        assert mf._loss_at_tokens(self._val(), 200.0) == pytest.approx(2.0)

    def test_interpolates_between_points(self) -> None:
        assert mf._loss_at_tokens(self._val(), 300.0) == pytest.approx(1.5)
