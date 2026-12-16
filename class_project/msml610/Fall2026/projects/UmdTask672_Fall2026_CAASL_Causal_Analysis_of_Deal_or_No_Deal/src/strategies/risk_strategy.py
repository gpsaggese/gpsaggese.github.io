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
    if gamma == 0:
        scale = prizes.max()
        return float(scale * (prizes / scale).mean()) if scale else 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        logs = np.log1p(prizes / wealth_offset)
        if np.isclose(gamma, 1.0, atol=1e-12, rtol=0):
            log_ce = logs.mean()
        else:
            p = 1.0 - gamma
            logs = p * logs
            m = np.max(logs)
            log_ce = (m + np.log1p(np.expm1(logs - m).mean())) / p
        ce = wealth_offset * np.expm1(log_ce)
    if not np.isfinite(ce) or ce < 0:
        raise ValueError("board_list: 1 row produced an invalid certainty equivalent")
    return float(ce)


def risk_decision(board, offer: float, gamma: float, wealth_offset: float = 1000.0, tol: float = 1e-6) -> int:
    if not np.isfinite(offer) or offer < 0 or not np.isfinite(tol) or tol < 0:
        raise ValueError("offer and tolerance must be finite and nonnegative")
    return int(offer >= certainty_equivalent(board, gamma, wealth_offset) - tol)
