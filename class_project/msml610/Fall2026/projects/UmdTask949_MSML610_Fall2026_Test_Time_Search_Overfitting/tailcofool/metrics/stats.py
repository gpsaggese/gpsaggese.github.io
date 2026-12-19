"""Problem-level bootstrap and multiple-testing helpers.

Every pooled statistic in this package is a function of per-problem sufficient statistics
(counts, sums of products). Bootstrapping over problems then reduces to drawing multinomial
weights over problems, forming weighted sums, and re-applying the function. `strata` (P,) labels
make the resampling stratified (each stratum is resampled to its own size).
"""

import numpy as np


def resample_weights(P, n_boot, strata=None, rng=None):
    """(n_boot, P) multinomial bootstrap weights over problems, stratified if `strata` is given."""
    rng = np.random.default_rng(rng)
    if strata is None:
        return rng.multinomial(P, np.full(P, 1.0 / P), size=n_boot).astype(float)
    strata = np.asarray(strata)
    W = np.zeros((n_boot, P))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        W[:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_boot
        )
    return W


def weighted_sums(W, A):
    """Weighted sums over the problem axis: W (B, P) x A (P, ...) -> (B, ...)."""
    A = np.asarray(A, float)
    return np.tensordot(W, A, axes=(1, 0))


def bootstrap(fn, arrays, n_boot=1000, strata=None, rng=None, alpha=0.05):
    """Point estimate and percentile interval of fn(*pooled sums).

    arrays: per-problem arrays, each of shape (P, ...). fn receives their sums over problems
    (plain sums for the point estimate, weighted sums for each replicate) and returns an array.
    Returns dict(est, lo, hi, draws) with draws of shape (n_boot, ...).
    """
    P = arrays[0].shape[0]
    est = fn(*[np.asarray(a, float).sum(axis=0) for a in arrays])
    W = resample_weights(P, n_boot, strata, rng)
    draws = fn(*[weighted_sums(W, a) for a in arrays])
    lo = np.nanpercentile(draws, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(draws, 100 * (1 - alpha / 2), axis=0)
    return {"est": est, "lo": lo, "hi": hi, "draws": draws}


def bootstrap_pvalue(draws, null=0.0, alternative="greater"):
    """One-sided bootstrap p-value: share of replicates on the wrong side of `null` (+1 correction)."""
    draws = np.asarray(draws, float)
    B = np.sum(~np.isnan(draws), axis=0)
    if alternative == "greater":
        k = np.sum(draws <= null, axis=0)
    elif alternative == "less":
        k = np.sum(draws >= null, axis=0)
    else:
        raise ValueError(alternative)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (k + 1) / (B + 1)
    return np.where(B > 0, p, np.nan)


def bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg. Returns (rejected mask, adjusted p-values); NaN p-values are ignored."""
    p = np.asarray(pvals, float).ravel()
    ok = ~np.isnan(p)
    m = ok.sum()
    adj = np.full(p.shape, np.nan)
    rej = np.zeros(p.shape, bool)
    if m == 0:
        return rej.reshape(np.shape(pvals)), adj.reshape(np.shape(pvals))
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj[order] = np.minimum(adj_sorted, 1.0)
    rej[order] = adj[order] <= alpha
    return rej.reshape(np.shape(pvals)), adj.reshape(np.shape(pvals))


def spearman(x, y):
    """Spearman rank correlation with NaN pairs dropped."""
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return spearmanr(x[ok], y[ok]).statistic
