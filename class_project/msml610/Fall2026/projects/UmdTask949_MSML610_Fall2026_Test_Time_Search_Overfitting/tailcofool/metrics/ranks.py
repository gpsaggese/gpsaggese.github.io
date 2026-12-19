"""Within-problem percentiles.

Dense layout used throughout the package: S has shape (P, M) or (P, M, K) for P problems,
M candidates per problem and K verifiers; `correct` has shape (P, M). Missing scores are NaN.
Percentiles are average ranks divided by (m + 1), where m counts the candidates that take part,
so ties share a rank and u lies strictly inside (0, 1). Ranks, never raw scores, define tails.
"""

import numpy as np
from scipy.stats import norm, rankdata


def percentiles(S, mask=None):
    """u = average rank / (m + 1) within each problem (axis 1), among the candidates that have a
    finite score and, if `mask` (P, M) is given, mask == True. Excluded candidates get NaN."""
    S = np.asarray(S, float)
    X = S.copy()
    if mask is not None:
        mask = np.asarray(mask, bool)
        X[
            ~mask if X.ndim == 2 else ~mask[..., None].repeat(X.shape[2], axis=2)
        ] = np.nan
    X[~np.isfinite(X)] = np.nan
    with np.errstate(invalid="ignore"):
        r = rankdata(X, method="average", axis=1, nan_policy="omit")
    m = np.sum(~np.isnan(X), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = r / (m + 1)
    u[np.isnan(X)] = np.nan
    return u


def wrong_only_percentiles(S, correct):
    """Percentiles ranked only among a problem's wrong answers; correct answers get NaN."""
    return percentiles(S, mask=~np.asarray(correct, bool))


def normal_scores(U):
    """Gaussian scores z = Phi^{-1}(u); NaN propagates."""
    return norm.ppf(np.asarray(U, float))


def n_wrong(correct):
    """Number of wrong answers per problem, shape (P,)."""
    return np.sum(~np.asarray(correct, bool), axis=1)


def informative(correct):
    """Problems with at least one correct and one wrong answer, shape (P,) bool."""
    c = np.asarray(correct, bool)
    k = c.sum(axis=1)
    return (k > 0) & (k < c.shape[1])


def max_resolvable_q(m):
    """A problem with m wrong answers cannot resolve quantiles above m / (m + 1)."""
    m = np.asarray(m, float)
    return m / (m + 1)


def top_tie_size(S):
    """Number of candidates sharing each problem's maximum score, shape (P,) or (P, K)."""
    S = np.asarray(S, float)
    with np.errstate(invalid="ignore"):
        mx = np.nanmax(S, axis=1, keepdims=True)
    return np.sum(S == mx, axis=1)


def n_unique(S):
    """Number of distinct finite scores per problem, shape (P,) or (P, K)."""
    S = np.asarray(S, float)
    out = np.zeros(S.shape[:1] + S.shape[2:], int)
    it = np.ndindex(*out.shape)
    for idx in it:
        col = S[(idx[0], slice(None)) + idx[1:]]
        out[idx] = len(np.unique(col[np.isfinite(col)]))
    return out
