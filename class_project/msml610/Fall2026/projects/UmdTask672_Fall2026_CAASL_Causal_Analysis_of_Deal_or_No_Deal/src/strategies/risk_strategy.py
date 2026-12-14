"""One-step CRRA certainty-equivalent benchmark for observed prize boards."""
import ast
import numpy as np


def parse_board(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    prizes = np.asarray(value, dtype=float)
    if prizes.ndim != 1 or prizes.size == 0 or not np.isfinite(prizes).all() or (prizes < 0).any():
        raise ValueError("board_list must contain nonempty, finite, nonnegative prizes")
    return prizes


def certainty_equivalent(board, gamma: float, wealth_offset: float = 1000.0) -> float:
    """CRRA utility on final prize + fixed offset; gamma=0 gives arithmetic mean.

    gamma=1 uses log utility. All prizes assumed equally likely.
    The offset is a modeling assumption, not observed contestant wealth.
    """
    prizes = parse_board(board)
    if not np.isfinite(gamma) or not np.isfinite(wealth_offset) or wealth_offset <= 0:
        raise ValueError("gamma must be finite and wealth_offset must be positive")
    x = prizes + wealth_offset
    if np.isclose(gamma, 1.0, atol=1e-12, rtol=0):
        ce = np.exp(np.log(x).mean()) - wealth_offset
    else:
        p = 1.0 - gamma
        # Stable generalized mean, avoiding overflow for extreme prize ranges.
        logs = p * np.log(x)
        m = np.max(logs)
        ce = np.exp((m + np.log(np.exp(logs - m).mean())) / p) - wealth_offset
    return float(max(0.0, ce))


def risk_decision(board, offer: float, gamma: float, wealth_offset: float = 1000.0, tol: float = 1e-6) -> int:
    if not np.isfinite(offer) or offer < 0 or not np.isfinite(tol) or tol < 0:
        raise ValueError("offer and tolerance must be finite and nonnegative")
    return int(offer >= certainty_equivalent(board, gamma, wealth_offset) - tol)
