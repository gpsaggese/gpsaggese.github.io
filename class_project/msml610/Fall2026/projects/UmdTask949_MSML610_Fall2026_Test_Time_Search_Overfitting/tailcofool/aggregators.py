"""Panel aggregators: map verifier scores S (P, M, K) to one selector score per candidate (P, M).

Within-problem normalizations come first because released reward-model scales differ widely
(and Weaver's release is already globally winsorized). NaN scores are ignored in means.
"""

import numpy as np

from .metrics import ranks


def _nanmean(X, axis):
    with np.errstate(invalid="ignore"):
        return np.nanmean(X, axis=axis)


def raw_mean(S):
    """Plain mean of the scores as released (Weaver's naive ensemble)."""
    return _nanmean(S, axis=2)


def rank_mean(S):
    """Mean of within-problem percentiles (average ranks / (M + 1))."""
    return _nanmean(ranks.percentiles(S), axis=2)


def minmax_mean(S, lo=-1.0, hi=1.0):
    """Per-problem min-max scaling of every verifier to [lo, hi] (FUSE's normalization), then mean."""
    S = np.asarray(S, float)
    mn = np.nanmin(S, axis=1, keepdims=True)
    mx = np.nanmax(S, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = (S - mn) / (mx - mn)
    X = np.where(
        mx > mn, X, 0.5
    )  # constant verifier within a problem carries no information
    return _nanmean(lo + (hi - lo) * X, axis=2)


def z_mean(S):
    """Per-problem z-scoring of every verifier, then mean."""
    S = np.asarray(S, float)
    mu = _nanmean(S, axis=1)[:, None, :]
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(S, axis=1)[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = np.where(sd > 0, (S - mu) / sd, 0.0)
    return _nanmean(Z, axis=2)


def rank_min(S):
    """Pessimistic aggregate: the lowest within-problem percentile across the panel."""
    with np.errstate(invalid="ignore"):
        return np.nanmin(ranks.percentiles(S), axis=2)


def vote(S, q=0.5):
    """Share of panel members placing the candidate above within-problem quantile q."""
    U = ranks.percentiles(S)
    return _nanmean((U > q).astype(float), axis=2)


def best_single(S, correct, n, calib):
    """Index of the verifier with the highest exact best-of-n accuracy on the calibration problems."""
    from .metrics import bon

    acc = [
        bon.bon_accuracy(S[calib, :, k], correct[calib], [n]).mean()
        for k in range(S.shape[2])
    ]
    return int(np.argmax(acc))


def _flat(U, correct, idx):
    X = U[idx].reshape(-1, U.shape[2])
    y = correct[idx].reshape(-1).astype(int)
    ok = np.all(np.isfinite(X), axis=1)
    return X[ok], y[ok]


def logreg(S, correct, calib, C=1.0):
    """Logistic regression on within-problem percentiles, fit on calibration problems; scores for all."""
    return logreg_percentiles(ranks.percentiles(S), correct, calib, C)


def logreg_percentiles(U, correct, calib, C=1.0):
    """Score cached rank features with a logistic model trained on calibration rows."""
    from sklearn.linear_model import LogisticRegression

    X, y = _flat(U, correct, calib)
    if len(np.unique(y)) < 2:
        return np.nanmean(U, axis=2)
    m = LogisticRegression(C=C, max_iter=1000).fit(X, y)
    Uf = np.where(np.isfinite(U), U, 0.5)
    return m.decision_function(Uf.reshape(-1, U.shape[2])).reshape(U.shape[:2])


def naive_bayes(S, correct, calib):
    """Gaussian naive Bayes on within-problem percentiles (conditional independence given correctness)."""
    from sklearn.naive_bayes import GaussianNB

    U = ranks.percentiles(S)
    X, y = _flat(U, correct, calib)
    if len(np.unique(y)) < 2:
        return rank_mean(S)
    m = GaussianNB().fit(X, y)
    Uf = np.where(np.isfinite(U), U, 0.5)
    lp = m.predict_log_proba(Uf.reshape(-1, U.shape[2]))
    return (lp[:, 1] - lp[:, 0]).reshape(U.shape[:2])


def cov_weighted_mean(S, calib, shrink=0.1):
    """Minimum-variance-style weights w ∝ Σ^{-1} 1 on the calibration covariance of within-problem
    percentiles (the finance analogue of correlation-based diversification), applied to all problems."""
    U = ranks.percentiles(S)
    X = U[calib].reshape(-1, U.shape[2])
    X = X[np.all(np.isfinite(X), axis=1)]
    C = np.cov(X, rowvar=False)
    C = (1 - shrink) * C + shrink * np.diag(np.diag(C))
    w = np.linalg.solve(C, np.ones(C.shape[0]))
    w = w / w.sum()
    Uf = np.where(np.isfinite(U), U, 0.5)
    return Uf @ w


AGGREGATORS = {
    "raw_mean": raw_mean,
    "rank_mean": rank_mean,
    "minmax_mean": minmax_mean,
    "z_mean": z_mean,
    "rank_min": rank_min,
    "vote": vote,
}
