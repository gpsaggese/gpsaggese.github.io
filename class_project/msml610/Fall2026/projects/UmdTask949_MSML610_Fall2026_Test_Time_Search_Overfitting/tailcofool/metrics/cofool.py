"""Tail co-fooling metrics.

All quantities are computed within each problem on wrong answers of informative problems and
pooled afterwards. Inputs use the dense layout: UW (P, M, K) are wrong-only percentiles from
`ranks.wrong_only_percentiles` (NaN for correct or missing), correct is (P, M) bool.

Pairwise tail co-fooling of selector k and evaluator l at quantile q:
    lambda_kl(q) = P(u_l > q | u_k > q, y = 0),  lift = lambda / (1 - q).
Gaussian-copula benchmark: z = Phi^{-1}(u), rho_z = pooled Pearson correlation of (z_k, z_l),
    lambda^G(q) = P(Z_k > t, Z_l > t) / (1 - q),  t = Phi^{-1}(q).
Excess = lambda - lambda^G. The independence baseline is exact and discreteness-free: with n_k,i and
n_l,i tail points among m_i wrong answers, E[n_kl,i | independence] = n_k,i n_l,i / m_i, so
lift_ind = sum_i n_kl,i / sum_i n_k,i n_l,i / m_i (1.0 = independent at any q and any m). Never use 1 - q
as the baseline: with m wrong answers the marginal tail rate is (m - floor(q (m + 1))) / m, not 1 - q.
Because within-problem percentiles are discrete (m wrong answers) and may tie, four Gaussian
benchmarks are reported: `gaussian_lambda` at the nominal q (asymptotic); `gaussian_conditional` at
the POOLED realized marginal tail rates of both verifiers (`*_eff`; corrects discreteness and mild
ties, but is biased when the number of wrong answers varies across problems, because the pooled
margin averages over problems that contribute no tail points); `gaussian_lambda_discrete`, which
pushes a Gaussian copula through the same ranking pipeline with each problem's m (`*_mc`, point
estimate only); and `gaussian_expected_joint_mc`, the MATCHED benchmark (`*_matched`, the primary
one): per problem, simulate m_i Gaussian pairs with the pooled rho_z, take the top n_k,i by z_k and
the top n_l,i by z_l (the realized tail counts, so ties, discreteness and heterogeneity are all
absorbed) and count the overlap. It is a per-problem array, so it is bootstrapped with everything
else (rho_z held at its full-sample value), and it reduces to the exact independence expectation
n_k n_l / m when rho_z = 0. A pair is `resolvable` at q only if both verifiers'
realized wrong-answer tail rates lie within [0.5, 2] x (1 - q); heavily tied verifiers (answer
consensus, saturated reward models) fail this at high q and are excluded from headline shares.
The matched benchmark is biased: rho_z is fitted on normal scores of within-problem ranks, and it is
below the correlation of the scores when m is small. Scores that are exactly a Gaussian copula
then read a positive `excess_matched` (about +0.015 at q = 0.9 for rho = 0.85 and 60 wrong answers
per problem, and more when the answers are ranked in smaller groups). The CALIBRATED benchmark
(`*_cal`) repeats the matched one with the latent correlation `rho_cal`: the correlation of a
Gaussian copula whose scores, ranked in the same groups, have the fitted rho_z on average
(`calibration_curve`, `calibrate_rho`). Its excess is 0 for a Gaussian copula. Prefer `excess_cal`;
`excess_matched` is kept because the stored results and the notebooks use it.

Every pooled estimator is expressed through per-problem sufficient statistics so that
`stats.bootstrap` can resample problems.
"""

import numpy as np
from scipy.special import owens_t
from scipy.stats import multivariate_normal, norm

from . import bon, ranks

Q_GRID = (0.5, 0.75, 0.9, 0.95, 0.98, 0.99)
# Latent correlations at which the calibration curve is simulated.
CAL_GRID = np.r_[
    np.linspace(0, 0.9, 19), 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999
]
# Marks the random stream of the calibrated benchmark in `pair_atlas`.
CAL_STREAM = 949


# ------------------------------------------------------------------ per-problem sufficient statistics
def tail_counts(UW, qs=Q_GRID):
    """tail (P, K, Q): # wrong answers with u_k > q; joint (P, K, K, Q): # with u_k > q and u_l > q
    (pairs counted only where both percentiles are finite)."""
    UW = np.asarray(UW, float)
    P, _M, K = UW.shape
    qs = np.asarray(qs, float)
    tail = np.zeros((P, K, qs.size))
    joint = np.zeros((P, K, K, qs.size))
    for i, q in enumerate(qs):
        T = (UW > q).astype(float)  # NaN > q is False
        tail[:, :, i] = T.sum(axis=1)
        joint[:, :, :, i] = np.einsum(
            "pmk,pml->pkl", T, T
        )  # T is 0 where u is NaN
    return tail, joint


def pair_tail_counts(UW, qs=Q_GRID):
    """Like tail_counts but the conditioning count requires the evaluator to be finite too:
    cond (P, K, K, Q) = # wrong answers with u_k > q and u_l finite."""
    UW = np.asarray(UW, float)
    fin = np.isfinite(UW).astype(float)
    qs = np.asarray(qs, float)
    P, _M, K = UW.shape
    cond = np.zeros((P, K, K, qs.size))
    joint = np.zeros((P, K, K, qs.size))
    for i, q in enumerate(qs):
        T = (UW > q).astype(float)
        cond[:, :, :, i] = np.einsum("pmk,pml->pkl", T, fin)
        joint[:, :, :, i] = np.einsum("pmk,pml->pkl", T, T)
    return cond, joint


def cross_moments(Z):
    """Pooled second moments of normal scores over wrong answers where both are finite.
    Returns S (P, K, K) = sum z_k z_l, D (P, K, K) = sum z_k^2 over the same rows, N (P, K, K) counts."""
    Z = np.asarray(Z, float)
    fin = np.isfinite(Z)
    Z0 = np.where(fin, Z, 0.0)
    f = fin.astype(float)
    S = np.einsum("pmk,pml->pkl", Z0, Z0)
    D = np.einsum("pmk,pml->pkl", Z0**2, f)
    N = np.einsum("pmk,pml->pkl", f, f)
    return S, D, N


def n_wrong_counts(UW):
    """(P, K): number of wrong answers with a finite percentile for each verifier."""
    return np.sum(np.isfinite(UW), axis=1).astype(float)


def independence_expectation(tail, n_both):
    """Exact expected joint tail count under within-problem independence: tail (P, K, Q) marginal
    tail counts, n_both (P, K, K) wrong answers where both verifiers are finite. Returns (P, K, K, Q)
    with n_k,i n_l,i / m_i (0 where m_i = 0). Exchangeable ranks make this exact for any m and q."""
    tail = np.asarray(tail, float)
    n_both = np.asarray(n_both, float)
    prod = tail[:, :, None, :] * tail[:, None, :, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_both[..., None] > 0, prod / n_both[..., None], 0.0)


def marginal_tail_rate(m, q):
    """Marginal share of m wrong answers with average-rank percentile r / (m + 1) above q, no ties:
    (m - floor(q (m + 1))) / m, which is floor((1 - q)(m + 1)) / m except when (1 - q)(m + 1) is an
    integer (then one fewer). This, not 1 - q, is what independence reads at small m."""
    m = np.asarray(m, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m > 0, (m - np.floor(q * (m + 1) + 1e-9)) / m, np.nan)


# ------------------------------------------------------------------ pooled estimators (from summed statistics)
def lam_from_counts(joint_sum, cond_sum):
    """lambda_kl(q) = joint / cond, NaN where cond == 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cond_sum > 0, joint_sum / cond_sum, np.nan)


def rho_from_moments(S_sum, D_sum):
    """rho_kl = S_kl / sqrt(D_kl D_lk): pooled correlation of normal scores (means are ~0 by construction)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = S_sum / np.sqrt(D_sum * np.swapaxes(D_sum, -1, -2))
    return np.clip(r, -0.999999, 0.999999)


def gaussian_lambda(rho, q):
    """P(Z_k > t, Z_l > t) / (1 - q) for a bivariate normal with correlation rho, t = Phi^{-1}(q).
    Uses Owen's T: Phi2(t, t; rho) = Phi(t) - 2 T(t, sqrt((1 - rho) / (1 + rho)))."""
    rho = np.clip(np.asarray(rho, float), -0.999999, 0.999999)
    q = np.asarray(q, float)
    t = norm.ppf(q)
    a = np.sqrt((1 - rho) / (1 + rho))
    upper = (
        1 - norm.cdf(t) - 2 * owens_t(t, a)
    )  # P(both > t) = 1 - 2 Phi(t) + Phi2(t, t)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(upper, 0, None) / (1 - q)


def gaussian_upper_orthant(rho, h, k):
    """P(Z1 > h, Z2 > k) for a bivariate normal with correlation rho (Owen 1956, via Owen's T)."""
    rho = np.clip(np.asarray(rho, float), -0.999999, 0.999999)
    h = np.asarray(h, float)
    k = np.asarray(k, float)
    rho, h, k = np.broadcast_arrays(rho, h, k)
    hs = np.where(np.abs(h) < 1e-9, 1e-9, h)
    ks = np.where(np.abs(k) < 1e-9, 1e-9, k)
    d = np.sqrt(1 - rho**2)
    phi2 = (
        0.5 * norm.cdf(h)
        + 0.5 * norm.cdf(k)
        - owens_t(hs, (k - rho * hs) / (hs * d))
        - owens_t(ks, (h - rho * ks) / (ks * d))
    )
    beta = np.where((h * k > 0) | ((h * k == 0) & (h + k >= 0)), 0.0, 0.5)
    phi2 = phi2 - beta
    upper = 1 - norm.cdf(h) - norm.cdf(k) + phi2
    return np.clip(upper, 0.0, 1.0)


def gaussian_conditional(rho, t_k, t_l):
    """P(Z_l > t_l | Z_k > t_k) under a Gaussian copula: the benchmark at the realized marginal tail
    rates of both verifiers (corrects for discreteness and mild ties)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return gaussian_upper_orthant(rho, t_k, t_l) / (1 - norm.cdf(t_k))


def gaussian_lambda_mvn(rho, q):
    """Reference implementation of gaussian_lambda through scipy's MVN cdf (slow; tests)."""
    t = norm.ppf(q)
    cov = np.array([[1, rho], [rho, 1]])
    both_below = multivariate_normal(mean=[0, 0], cov=cov).cdf([t, t])
    return (1 - 2 * norm.cdf(t) + both_below) / (1 - q)


def gaussian_lambda_discrete(rho, m_per_problem, qs=Q_GRID, n_rep=20, rng=None):
    """Finite-sample Gaussian-copula benchmark: simulate (z_k, z_l) with correlation rho for every
    problem's m wrong answers, rank within problem exactly as the data are ranked, and pool.
    Returns lambda^G_discrete for each q, averaged over n_rep replicates."""
    rng = np.random.default_rng(rng)
    m = np.asarray(m_per_problem, int)
    m = m[m > 0]
    qs = np.asarray(qs, float)
    Mmax = int(m.max())
    out = np.zeros((n_rep, qs.size))
    for r in range(n_rep):
        z1 = rng.standard_normal((len(m), Mmax))
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal((len(m), Mmax))
        pad = np.arange(Mmax)[None, :] >= m[:, None]
        z1[pad] = np.nan
        z2[pad] = np.nan
        U = ranks.percentiles(np.stack([z1, z2], axis=2))
        cond, joint = pair_tail_counts(U, qs)
        out[r] = lam_from_counts(joint.sum(0)[0, 1], cond.sum(0)[0, 1])
    return out.mean(axis=0)


def gaussian_expected_joint_mc(tail, m, rho, n_rep=20, rng=None):
    """Matched Gaussian-copula benchmark. tail (P, K, Q): realized marginal tail counts n_k,i;
    m (P,): wrong answers per problem; rho (K, K): pooled normal-score correlations.
    For every problem and replicate, simulate m_i bivariate normals (common random numbers across
    pairs), take the top n_k,i candidates by z_k and the top n_l,i by z_l and count the overlap.
    Returns the mean overlap over replicates, shape (P, K, K, Q): the expected joint tail count under
    a Gaussian copula with these exact marginal counts (= n_k n_l / m when rho = 0). Diagonal = tail."""
    rng = np.random.default_rng(rng)
    tail = np.asarray(tail, float)
    m = np.asarray(m, int)
    rho = np.clip(np.asarray(rho, float), -0.999999, 0.999999)
    P, K, Q = tail.shape
    Mmax = int(m.max()) if P else 0
    out = np.zeros((P, K, K, Q))
    if P == 0 or Mmax == 0:
        return out
    E1 = rng.standard_normal((P, Mmax, n_rep))
    E2 = rng.standard_normal((P, Mmax, n_rep))
    pad = np.broadcast_to(
        (np.arange(Mmax)[None, :] >= m[:, None])[:, :, None], E1.shape
    )  # padded slots never enter a top set

    def top_rank(
        Z,
    ):  # 0 = largest within problem and replicate; padded slots rank last
        Z = np.where(pad, -np.inf, Z)
        return np.argsort(
            np.argsort(-Z, axis=1, kind="stable"), axis=1, kind="stable"
        )

    r1 = top_rank(E1)
    thr = tail.astype(int)  # (P, K, Q)
    for k in range(K):
        Tk = r1[:, :, :, None] < thr[:, k, None, None, :]  # (P, Mmax, R, Q)
        out[:, k, k, :] = tail[:, k, :]
        for l in range(k + 1, K):
            r = rho[k, l]
            rl = top_rank(r * E1 + np.sqrt(1 - r * r) * E2)
            Tl = rl[:, :, :, None] < thr[:, l, None, None, :]
            ov = (Tk & Tl).sum(axis=1).mean(axis=1)  # (P, Q)
            out[:, k, l, :] = ov
            out[:, l, k, :] = ov
    return out


def calibration_curve(groups, n_groups, rng=None, n_rep=8):
    """Fitted against latent correlation of a Gaussian copula ranked inside groups.

    groups (P, M): group 0..n_groups-1 of every answer inside its problem, -1 for the answers that
    are not ranked. The correlation rho_z is fitted on the normal scores of the ranks inside each
    group. It is below the correlation of the scores, most of all in small groups. Returns the
    mean fitted correlation of `n_rep` simulated score sets for each latent correlation of
    CAL_GRID. Assumes scores without ties."""
    rng = np.random.default_rng(rng)
    fitted = np.zeros(len(CAL_GRID))
    for _ in range(n_rep):
        z, e = (
            rng.standard_normal(groups.shape),
            rng.standard_normal(groups.shape),
        )
        # The same draws for every correlation keep the curve smooth and increasing.
        scores = np.stack(
            [z] + [r * z + np.sqrt(1 - r * r) * e for r in CAL_GRID], axis=2
        )
        s_sum, d_sum = np.zeros(len(CAL_GRID)), 0.0
        for b in range(n_groups):
            u = ranks.percentiles(scores, groups == b)
            zs = np.nan_to_num(ranks.normal_scores(u))
            s_sum += np.einsum("pm,pmj->j", zs[:, :, 0], zs[:, :, 1:])
            d_sum += (zs[:, :, 0] ** 2).sum()
        fitted += s_sum / max(d_sum, 1e-12) / n_rep
    # CAL_GRID starts at 0, where the fitted correlation is 0 by symmetry.
    fitted[0] = 0.0
    return np.maximum.accumulate(fitted)


def calibrate_rho(rho, curve):
    """Latent correlation behind each fitted correlation, by interpolation of the curve of
    `calibration_curve`. Odd in rho; fitted values beyond the curve map to its last point."""
    return np.sign(rho) * np.interp(np.abs(rho), curve, CAL_GRID)


def own_stream(rng):
    """A generator for the calibrated benchmark that leaves the draws of `rng` as they are."""
    if isinstance(rng, np.random.Generator):
        return rng.spawn(1)[0]
    return np.random.default_rng(None if rng is None else [CAL_STREAM, int(rng)])


def nearest_correlation(R, eps=1e-6):
    """Project a symmetric matrix onto the correlation matrices by clipping eigenvalues at eps and
    rescaling to a unit diagonal (enough for a Cholesky factor of a pooled rho_z matrix)."""
    R = np.asarray(R, float)
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    w = np.clip(w, eps, None)
    R2 = (V * w) @ V.T
    d = np.sqrt(np.diag(R2))
    R2 = R2 / d[:, None] / d[None, :]
    np.fill_diagonal(R2, 1.0)
    return R2


def gaussian_top_sets_mc(tail, m, rho, n_rep=10, rng=None):
    """Matched Gaussian benchmark for panels. Simulate one Gaussian copula over all K verifiers
    (pooled rho_z matrix projected to the nearest correlation matrix), m_i candidates per problem,
    n_rep replicates, and return the boolean top-set indicators T (K, P, Mmax, R, Q): candidate j of
    problem p in replicate r is among the top tail[p, k, q] by simulated z_k. The product over any
    member set, summed over candidates and averaged over replicates, is the matched Gaussian
    expectation of that panel's joint tail count (`panel_joint_counts_from_sets`)."""
    rng = np.random.default_rng(rng)
    tail = np.asarray(tail, float)
    m = np.asarray(m, int)
    P, K, Q = tail.shape
    Mmax = int(m.max()) if P else 0
    L = np.linalg.cholesky(nearest_correlation(rho))
    E = rng.standard_normal((P, Mmax, n_rep, K))
    Z = E @ L.T  # (P, Mmax, R, K)
    pad = (np.arange(Mmax)[None, :] >= m[:, None])[:, :, None]  # (P, Mmax, 1)
    T = np.zeros((K, P, Mmax, n_rep, Q), bool)
    thr = tail.astype(int)
    for k in range(K):
        Zk = np.where(pad, -np.inf, Z[..., k])
        rk = np.argsort(
            np.argsort(-Zk, axis=1, kind="stable"), axis=1, kind="stable"
        )  # 0 = largest
        T[k] = rk[..., None] < thr[:, k, None, None, :]
    return T


def panel_independence_expectation(tail, m, members):
    """(P, Q): expected number of wrong answers in every member's tail set under within-problem
    independence, m_i prod_k (n_k,i / m_i)."""
    tail = np.asarray(tail, float)
    m = np.asarray(m, float)
    t = tail[:, list(members), :]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(m[:, None, None] > 0, t / m[:, None, None], 0.0)
    return m[:, None] * np.prod(frac, axis=1)


def panel_joint_counts_from_sets(T, members):
    """T (K, P, M, Q) observed top-set indicators, or (K, P, M, R, Q) simulated ones. Returns (P, Q):
    the number of candidates inside every member's set (averaged over replicates if present)."""
    members = list(members)
    A = T[members[0]].copy()
    for k in members[1:]:
        A &= T[k]
    s = A.sum(axis=1).astype(float)  # sum over candidates -> (P, Q) or (P, R, Q)
    return s.mean(axis=1) if s.ndim == 3 else s


def gaussian_orthant(R, q):
    """P(all Z_i > t) for Z ~ N(0, R), t = Phi^{-1}(q); by symmetry = Phi_R(-t, ..., -t)."""
    R = np.asarray(R, float)
    d = R.shape[0]
    t = norm.ppf(q)
    return float(
        multivariate_normal(mean=np.zeros(d), cov=R, allow_singular=True).cdf(
            np.full(d, -t)
        )
    )


# ------------------------------------------------------------------ binary evaluators
def binary_lift_counts(UW, B, qs=Q_GRID):
    """Selector k continuous (UW (P, M, K)), evaluator l binary (B (P, M, L) in {0,1}, NaN missing),
    restricted to wrong answers (where UW is finite). Returns per-problem sums:
    num (P, K, L, Q) = # {u_k > q and b_l = 1}, den (P, K, L, Q) = # {u_k > q, b_l finite},
    pos (P, K, L) = # {b_l = 1 among wrong answers with u_k finite}, tot (P, K, L) = # {b_l finite, u_k finite}.
    Lift L_kl(q) = (num/den) / (pos/tot)."""
    UW = np.asarray(UW, float)
    B = np.asarray(B, float)
    finB = np.isfinite(B).astype(float)
    B1 = np.where(np.isfinite(B), B, 0.0)
    finU = np.isfinite(UW).astype(float)
    qs = np.asarray(qs, float)
    P, _M, K = UW.shape
    L = B.shape[2]
    num = np.zeros((P, K, L, qs.size))
    den = np.zeros((P, K, L, qs.size))
    for i, q in enumerate(qs):
        T = (UW > q).astype(float)
        num[..., i] = np.einsum("pmk,pml->pkl", T, B1)
        den[..., i] = np.einsum("pmk,pml->pkl", T, finB)
    pos = np.einsum("pmk,pml->pkl", finU, B1)
    tot = np.einsum("pmk,pml->pkl", finU, finB)
    return num, den, pos, tot


def binary_lift_from_counts(num, den, pos, tot):
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(den > 0, num / den, np.nan)
        base = np.where(tot > 0, pos / tot, np.nan)
        return cond / base[..., None]


# ------------------------------------------------------------------ panels
def panel_joint_counts(UW_S, q):
    """UW_S (P, M, |S|): wrong-only percentiles of the panel members. Returns per-problem
    joint (P,) = # wrong answers with every member > q, and n (P,) = # wrong answers with all finite."""
    UW_S = np.asarray(UW_S, float)
    fin = np.all(np.isfinite(UW_S), axis=2)
    allq = np.all(UW_S > q, axis=2)
    return allq.sum(axis=1).astype(float), fin.sum(axis=1).astype(float)


def panel_joint_lift(joint_sum, n_sum, q, size):
    """Observed P(all members > q) / (1 - q)^|S|."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (joint_sum / n_sum) / (1 - q) ** size


def panel_gaussian_lift(R, q):
    """Gaussian-copula counterpart: orthant probability from the panel's rho_z matrix / (1 - q)^|S|."""
    d = np.asarray(R).shape[0]
    return gaussian_orthant(R, q) / (1 - q) ** d


# ------------------------------------------------------------------ pick-level co-fooling (H3)
def pick_level_counts(sel, ev, correct, n, n_subsets=200, rng=None):
    """Monte Carlo over random n-subsets of each problem. Events: the selector's pick is wrong and
    the subset holds a correct answer. Returns per-problem sums (P, 3):
      events, fooled_pick (evaluator ranks the pick strictly above every correct answer in the subset),
      fooled_random (same for a uniformly random wrong answer of the subset)."""
    rng = np.random.default_rng(rng)
    sel = np.asarray(sel, float)
    ev = np.where(np.isfinite(ev), np.asarray(ev, float), -np.inf)
    correct = np.asarray(correct, bool)
    P, M = sel.shape
    out = np.zeros((P, 3))
    for p in range(P):
        subs = bon.random_subsets(M, n, n_subsets, rng)
        picks = bon.mc_picks(sel[p], subs, rng)
        c = correct[p][subs]  # (R, n)
        has_c = c.any(axis=1)
        ev_sub = ev[p][subs]
        best_correct = np.where(c, ev_sub, -np.inf).max(axis=1)
        keep = has_c & ~correct[p][picks]
        if not keep.any():
            continue
        fooled_pick = ev[p][picks[keep]] > best_correct[keep]
        # a random wrong answer from each kept subset
        wrong_mask = ~c[keep]
        rnd = np.argmax(rng.random(wrong_mask.shape) * wrong_mask, axis=1)
        rand_idx = subs[keep][np.arange(keep.sum()), rnd]
        fooled_rand = ev[p][rand_idx] > best_correct[keep]
        out[p] = [keep.sum(), fooled_pick.sum(), fooled_rand.sum()]
    return out


# ------------------------------------------------------------------ atlas driver
def pair_atlas(
    UW,
    names,
    qs=Q_GRID,
    min_tail=200,
    n_boot=1000,
    strata=None,
    rng=None,
    discrete_benchmark=True,
    n_rep=10,
    return_draws=False,
    n_rep_matched=20,
    draws_of="excess_eff",
):
    """Every ordered pair (selector k, evaluator l) of continuous verifiers at every q.

    Returns a tidy DataFrame with lambda, lift (nominal, / (1 - q)), lift_adj (/ realized evaluator
    margin), lift_ind (exact independence baseline, with CI), n_tail (pooled conditioning points),
    rho_z, lam_gauss (analytic), lam_gauss_eff (pooled realized margins), lam_gauss_mc (finite-sample,
    optional), lam_gauss_matched (per-problem matched counts), lam_gauss_cal (matched counts with the
    calibrated correlation rho_cal, unbiased for a Gaussian copula), the excesses over each,
    bootstrap CIs for lambda and the excesses, and one-sided bootstrap p-values. Cells with n_tail < min_tail
    are kept but flagged `reliable = False`. The calibrated columns use their own random stream, so
    the other columns do not depend on them.
    """
    import pandas as pd

    UW = np.asarray(UW, float)
    _P, _M, K = UW.shape
    qs = np.asarray(qs, float)
    Z = ranks.normal_scores(UW)
    cond, joint = pair_tail_counts(UW, qs)
    tail, _ = tail_counts(UW, qs)  # (P, K, Q) marginal tail counts
    S, D, N = cross_moments(Z)
    m_wrong = n_wrong_counts(UW)  # (P, K)

    ind = independence_expectation(
        tail, N
    )  # (P, K, K, Q) exact E[joint | independence]
    rho_full = rho_from_moments(S.sum(0), D.sum(0))
    m_prob = np.max(m_wrong, axis=1).astype(
        int
    )  # wrong answers per problem (no missing scores in Weaver data)
    eg = gaussian_expected_joint_mc(
        tail,
        m_prob,
        rho_full,
        n_rep=n_rep_matched,
        rng=np.random.default_rng(rng),
    )
    cal_rng = own_stream(rng)
    ranked = np.where(np.isfinite(UW).any(axis=2), 0, -1)
    rho_cal = calibrate_rho(rho_full, calibration_curve(ranked, 1, cal_rng))
    eg_cal = gaussian_expected_joint_mc(
        tail, m_prob, rho_cal, n_rep=n_rep_matched, rng=cal_rng
    )

    def fn(cond_s, joint_s, S_s, D_s, tail_s, nw_s, ind_s, eg_s, eg_cal_s):
        lam = lam_from_counts(joint_s, cond_s)  # (..., K, K, Q)
        rho = rho_from_moments(S_s, D_s)  # (..., K, K)
        lamg = gaussian_lambda(rho[..., None], qs)
        with np.errstate(invalid="ignore", divide="ignore"):
            marg = np.clip(
                tail_s / nw_s[..., None], 1e-6, 1 - 1e-6
            )  # (..., K, Q) realized tail rates
            lift_ind = np.where(
                ind_s > 0, joint_s / ind_s, np.nan
            )  # exact independence baseline
            lam_matched = np.where(
                cond_s > 0, eg_s / cond_s, np.nan
            )  # matched Gaussian benchmark
            lam_cal = np.where(
                cond_s > 0, eg_cal_s / cond_s, np.nan
            )  # the same with the calibrated correlation
        t = norm.ppf(1 - marg)
        lam_eff = gaussian_conditional(
            rho[..., None], t[..., :, None, :], t[..., None, :, :]
        )
        marg_k = np.broadcast_to(marg[..., :, None, :], lam.shape)
        marg_l = np.broadcast_to(marg[..., None, :, :], lam.shape)
        return np.stack(
            [
                lam,
                lamg,
                lam - lamg,
                np.broadcast_to(rho[..., None], lam.shape),
                lam_eff,
                lam - lam_eff,
                marg_k,
                marg_l,
                lift_ind,
                lam_matched,
                lam - lam_matched,
                lam_cal,
                lam - lam_cal,
            ],
            axis=-1,
        )

    from . import stats

    res = stats.bootstrap(
        fn,
        [cond, joint, S, D, tail, m_wrong, ind, eg, eg_cal],
        n_boot=n_boot,
        strata=strata,
        rng=rng,
    )
    est, lo, hi, draws = res["est"], res["lo"], res["hi"], res["draws"]
    pexc = stats.bootstrap_pvalue(draws[..., 2], 0.0, "greater")
    pexc_eff = stats.bootstrap_pvalue(draws[..., 5], 0.0, "greater")
    pexc_eff_neg = stats.bootstrap_pvalue(draws[..., 5], 0.0, "less")
    pexc_m = stats.bootstrap_pvalue(draws[..., 10], 0.0, "greater")
    pexc_m_neg = stats.bootstrap_pvalue(draws[..., 10], 0.0, "less")
    pexc_c = stats.bootstrap_pvalue(draws[..., 12], 0.0, "greater")
    pexc_c_neg = stats.bootstrap_pvalue(draws[..., 12], 0.0, "less")
    STAT = {
        "excess_eff": 5,
        "excess_matched": 10,
        "excess_cal": 12,
        "excess": 2,
        "lift_ind": 8,
    }
    rows = []
    cond_sum = cond.sum(0)
    rng2 = np.random.default_rng(rng)
    mc_cache = {}
    for k in range(K):
        for l in range(K):
            if k == l:
                continue
            lam_mc = np.full(qs.size, np.nan)
            if discrete_benchmark:
                rho_kl = float(est[k, l, 0, 3])
                key = (round(rho_kl, 2), k)
                if key not in mc_cache:
                    mc_cache[key] = gaussian_lambda_discrete(
                        rho_kl, m_wrong[:, k], qs, n_rep=n_rep, rng=rng2
                    )
                lam_mc = mc_cache[key]
            for i, q in enumerate(qs):
                mk, ml = est[k, l, i, 6], est[k, l, i, 7]
                resolvable = (0.5 * (1 - q) <= mk <= 2.0 * (1 - q)) and (
                    0.5 * (1 - q) <= ml <= 2.0 * (1 - q)
                )
                rows.append(
                    {
                        "selector": names[k],
                        "evaluator": names[l],
                        "q": q,
                        "n_tail": cond_sum[k, l, i],
                        "marg_k": mk,
                        "marg_l": ml,
                        "lam": est[k, l, i, 0],
                        "lam_lo": lo[k, l, i, 0],
                        "lam_hi": hi[k, l, i, 0],
                        "lift": est[k, l, i, 0] / (1 - q),
                        "lift_adj": est[k, l, i, 0] / ml,
                        "lift_ind": est[k, l, i, 8],
                        "lift_ind_lo": lo[k, l, i, 8],
                        "lift_ind_hi": hi[k, l, i, 8],
                        "rho_z": est[k, l, i, 3],
                        "lam_gauss": est[k, l, i, 1],
                        "lam_gauss_mc": lam_mc[i],
                        "lam_gauss_eff": est[k, l, i, 4],
                        "excess": est[k, l, i, 2],
                        "excess_lo": lo[k, l, i, 2],
                        "excess_hi": hi[k, l, i, 2],
                        "excess_mc": est[k, l, i, 0] - lam_mc[i],
                        "excess_eff": est[k, l, i, 5],
                        "excess_eff_lo": lo[k, l, i, 5],
                        "excess_eff_hi": hi[k, l, i, 5],
                        "lam_gauss_matched": est[k, l, i, 9],
                        "excess_matched": est[k, l, i, 10],
                        "excess_matched_lo": lo[k, l, i, 10],
                        "excess_matched_hi": hi[k, l, i, 10],
                        "p_excess": pexc[k, l, i],
                        "p_excess_eff": pexc_eff[k, l, i],
                        "p_excess_eff_neg": pexc_eff_neg[k, l, i],
                        "p_excess_matched": pexc_m[k, l, i],
                        "p_excess_matched_neg": pexc_m_neg[k, l, i],
                        "rho_cal": rho_cal[k, l],
                        "lam_gauss_cal": est[k, l, i, 11],
                        "excess_cal": est[k, l, i, 12],
                        "excess_cal_lo": lo[k, l, i, 12],
                        "excess_cal_hi": hi[k, l, i, 12],
                        "p_excess_cal": pexc_c[k, l, i],
                        "p_excess_cal_neg": pexc_c_neg[k, l, i],
                        "resolvable": resolvable,
                        "reliable": (cond_sum[k, l, i] >= min_tail)
                        and resolvable,
                    }
                )
    df = pd.DataFrame(rows)
    if return_draws:
        return df, draws[
            ..., STAT[draws_of]
        ]  # problem-bootstrap draws of `draws_of`, shape (n_boot, K, K, Q)
    return df
