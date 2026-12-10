"""
Unit tests for the helpers of `make_figures.py`.

The figures themselves are checked by looking at them; the tests cover the logic
that turns saved predictions into plotted numbers.
"""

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
