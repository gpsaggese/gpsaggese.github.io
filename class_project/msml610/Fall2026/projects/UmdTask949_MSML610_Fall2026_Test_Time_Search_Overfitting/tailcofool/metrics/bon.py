"""Exact best-of-N estimator and companions.

From M i.i.d. samples per problem, the expected value of any per-candidate quantity x for the
best-of-N pick of a selector is computed exactly over all N-subsets (Nakano et al. 2021, App. I):

    E[x_pick(N)] = sum_r w_r(N) x_(r),   w_r(N) = C(r-1, N-1) / C(M, N),

with r = 1 the lowest selector score. Tied candidates share their selection probability
(uniform tie-breaking). Missing selector scores count as -inf: they are picked only when
every drawn candidate is missing. Trust curves only up to N = M / 4.

Vectorized over problems: `selector` has shape (P, M); `x` has shape (P, M) or (P, M, E).
"""

import numpy as np
from scipy.special import gammaln


def log_comb(n, k):
    n, k = np.asarray(n, float), np.asarray(k, float)
    with np.errstate(invalid="ignore"):
        out = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return np.where((k < 0) | (k > n), -np.inf, out)


def subset_weights(m, ns):
    """W[i, r-1] = P(the candidate at sorted position r is the max of an ns[i]-subset), shape (len(ns), m)."""
    ns = np.asarray(ns, int)
    rank = np.arange(1, m + 1)
    W = np.exp(
        log_comb(rank[None, :] - 1, ns[:, None] - 1) - log_comb(m, ns)[:, None]
    )
    return W


def bon_curve(selector, x, ns):
    """Exact expected x of the best-of-n pick for every problem and every n in `ns`.

    selector: (P, M) or (M,) selector scores (NaN allowed).
    x: per-candidate quantities, shape (P, M), (M,), (P, M, E) or (M, E).
    Returns shape (P, len(ns)) or (P, len(ns), E) (leading P dropped if inputs were 1-D).
    """
    sel = np.asarray(selector, float)
    X = np.asarray(x, float)
    has_e = X.ndim == sel.ndim + 1  # evaluator axis present
    squeeze = sel.ndim == 1
    if squeeze:
        sel, X = sel[None, :], X[None, ...]
    P, M = sel.shape
    if X.ndim == 2:
        X = X[..., None]
    ns = np.asarray(ns, int)
    if np.any(ns > M) or np.any(ns < 1):
        raise ValueError(f"every n must lie in [1, M={M}]")
    s = np.where(np.isfinite(sel), sel, -np.inf)
    order = np.argsort(s, axis=1, kind="stable")
    ss = np.take_along_axis(s, order, axis=1)
    Xs = np.take_along_axis(X, order[..., None], axis=1)  # (P, M, E)
    # tie groups per row: gid increments where the sorted score changes
    new = np.ones((P, M), bool)
    new[:, 1:] = ss[:, 1:] != ss[:, :-1]
    gid = np.cumsum(new, axis=1) - 1  # (P, M)
    W = subset_weights(M, ns)  # (n_ns, M), identical for every problem
    rows = np.repeat(np.arange(P), M)
    cnt = np.zeros((P, M))
    np.add.at(cnt, (rows, gid.ravel()), 1.0)
    out = np.empty((P, len(ns), Xs.shape[2]))
    for i in range(len(ns)):
        gs = np.zeros((P, M))
        np.add.at(gs, (rows, gid.ravel()), np.broadcast_to(W[i], (P, M)).ravel())
        with np.errstate(invalid="ignore", divide="ignore"):
            wt = (gs / cnt)[
                np.arange(P)[:, None], gid
            ]  # tied candidates share the group's weight
        out[:, i, :] = np.einsum("pm,pme->pe", wt, Xs)
    out = out if has_e else out[:, :, 0]
    return out[0] if squeeze else out


def bon_accuracy(selector, correct, ns):
    """Expected correctness of the best-of-n pick per problem, shape (P, len(ns))."""
    return bon_curve(selector, np.asarray(correct, float), ns)


def pass_at_n(correct, ns):
    """pass@n = 1 - C(M - c, n) / C(M, n) per problem, shape (P, len(ns))."""
    c = np.asarray(correct, bool)
    if c.ndim == 1:
        c = c[None, :]
    _P, M = c.shape
    k = c.sum(axis=1)
    ns = np.asarray(ns, int)
    with np.errstate(invalid="ignore"):
        logp = log_comb((M - k)[:, None], ns[None, :]) - log_comb(M, ns)[None, :]
    return 1.0 - np.exp(logp)


def random_subsets(M, n, n_subsets, rng):
    """n_subsets index sets of size n drawn without replacement from range(M), shape (n_subsets, n)."""
    return np.argsort(rng.random((n_subsets, M)), axis=1)[:, :n]


def mc_picks(selector, subsets, rng):
    """Argmax of `selector` within each subset, ties broken uniformly at random, shape (n_subsets,)."""
    vals = np.where(np.isfinite(selector), selector, -np.inf)[subsets]
    mx = vals.max(axis=1, keepdims=True)
    tie = vals == mx
    choice = np.argmax(rng.random(vals.shape) * tie, axis=1)
    return subsets[np.arange(len(subsets)), choice]


def flattening_point(curve, ns, min_gain_per_doubling=0.5):
    """Smallest N on the grid after which accuracy gains < `min_gain_per_doubling` points per doubling,
    or the argmax if the curve turns down (ends below its peak). `curve` is in [0, 1]."""
    acc = 100 * np.asarray(curve, float)
    ns = np.asarray(ns, float)
    i_star = int(np.argmax(acc))
    if i_star < len(acc) - 1 and acc[-1] < acc[i_star] - 1e-9:
        return ns[i_star]
    for i in range(len(acc) - 1):
        gain = (acc[i + 1] - acc[i]) / np.log2(ns[i + 1] / ns[i])
        if gain < min_gain_per_doubling:
            return ns[i]
    return ns[-1]


def brute_force_bon(selector, x, n):
    """Reference implementation: enumerate all n-subsets, uniform tie-breaking. Tests only."""
    from itertools import combinations

    sel = np.where(np.isfinite(selector), np.asarray(selector, float), -np.inf)
    x = np.asarray(x, float)
    tot, cnt = 0.0, 0
    for sub in combinations(range(len(sel)), n):
        sub = np.array(sub)
        v = sel[sub]
        tied = sub[v == v.max()]
        tot += x[tied].mean()
        cnt += 1
    return tot / cnt
