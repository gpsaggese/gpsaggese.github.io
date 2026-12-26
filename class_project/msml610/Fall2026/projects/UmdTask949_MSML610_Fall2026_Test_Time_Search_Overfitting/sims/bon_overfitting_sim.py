"""
Step 0 for "Test-Time Search as Backtest Overfitting": a synthetic sandbox.

Each simulated problem has a pool of M candidates with true quality v ~ N(0, 1)
and proxy score v_hat = v + eps. For each N, bon_curve() computes the exact
expectation, over all N-subsets of the pool, of the true and proxy score of the
argmax-proxy pick (the unbiased subset estimator; cf. Nakano et al. 2021, App. I).
bon_curve() works unchanged later on real per-problem (proxy, true) arrays.

Regimes (illustrative parameters, not calibrated to any real verifier):
  gaussian : eps ~ N(0, s^2), so corr(v, v_hat) = RHO everywhere
  heavy    : eps ~ Student-t(2) with the same interquartile range as gaussian
  hackable : gaussian, plus a fraction P_HACK of "hacks" with true quality -1
             and an inflated proxy score (the verifier is fooled)

Run: python bon_overfitting_sim.py  -> prints curves and formula checks, saves bon_sim.png
"""

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.special import gammaln

RHO, M, PROBLEMS, P_HACK, HACK_BONUS, SEED = 0.6, 2048, 300, 0.005, 4.0, 0
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
S_EPS = np.sqrt(
    1 / RHO**2 - 1
)  # noise sd giving corr(v, v_hat) = RHO when sd(v) = 1
T2_SCALE = stats.norm.ppf(0.75) / stats.t.ppf(
    0.75, 2
)  # match IQR of t(2) to N(0, 1)


def log_comb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def bon_curve(proxy, true, ns=NS):
    """Exact expected (true, proxy) score of the argmax-proxy pick among n draws,
    averaged over all n-subsets of one problem's pool; ties broken uniformly."""
    proxy, true = np.asarray(proxy, float), np.asarray(true, float)
    m = len(proxy)
    order = np.argsort(proxy, kind="stable")
    p, t = proxy[order], true[order]
    _, grp = np.unique(p, return_inverse=True)
    cnt = np.bincount(grp)
    rank = np.arange(1, m + 1)
    out_t, out_p = [], []
    for n in ns:
        w = np.exp(
            log_comb(rank - 1, n - 1) - log_comb(m, n)
        )  # P(item at this rank is the max)
        w = (np.bincount(grp, w) / cnt)[
            grp
        ]  # tied items share selection probability
        out_t.append(w @ t)
        out_p.append(w @ p)
    return np.array(out_t), np.array(out_p)


def make_pool(regime, rng):
    v = rng.standard_normal(M)
    if regime == "heavy":
        eps = S_EPS * T2_SCALE * rng.standard_t(2, M)
    else:
        eps = S_EPS * rng.standard_normal(M)
    v_hat = v + eps
    if regime == "hackable":
        hack = rng.random(M) < P_HACK
        v, v_hat = (
            np.where(hack, -1.0, v),
            np.where(hack, v_hat + HACK_BONUS, v_hat),
        )
    return v_hat, v


def e_max(n):
    """Exact E[max of n iid N(0,1)] (the draft uses the asymptotic sqrt(2 ln n))."""
    f = lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    return quad(f, -12, 12, limit=200)[0]


def e_max_bailey(n):
    """Expected-max approximation from Bailey & Lopez de Prado's Deflated Sharpe Ratio."""
    g = np.euler_gamma
    return (1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(
        1 - 1 / (n * np.e)
    )


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    res = {}
    for regime in ["gaussian", "heavy", "hackable"]:
        curves = np.array(
            [bon_curve(*make_pool(regime, rng)) for _ in range(PROBLEMS)]
        )
        true_c, proxy_c = curves[:, 0].mean(0), curves[:, 1].mean(0)
        res[regime] = (true_c, proxy_c)
        print(
            f"{regime:9s} N*={NS[int(np.argmax(true_c))]:4d}  true quality:",
            np.round(true_c, 3),
        )

    # Gaussian regime: simulated Gap(N) = proxy gain - true gain vs closed forms.
    t, p = res["gaussian"]
    s_hat = 1 / RHO  # sd(v_hat) when sd(v) = 1
    print(
        "\n   N  E[max]  sqrt(2lnN)  Bailey |  gap_sim  (1-rho^2)*s_hat*E[max]  draft:(1-rho)*s_hat*sqrt(2lnN)"
    )
    for i, n in enumerate(NS[1:], start=1):
        em, a = e_max(n), np.sqrt(2 * np.log(n))
        gap = (p[i] - p[0]) - (t[i] - t[0])
        print(
            f"{n:4d} {em:7.3f} {a:10.3f} {e_max_bailey(n):7.3f} | {gap:8.3f} "
            f"{(1 - RHO**2) * s_hat * em:20.3f} {(1 - RHO) * s_hat * a:28.3f}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for regime, (t_c, _) in res.items():
        ax[0].plot(NS, t_c, marker="o", label=regime)
    ax[0].set(
        xscale="log",
        xlabel="N",
        ylabel="E[true quality of pick] (sd units)",
        title="True quality of the best-of-N pick",
    )
    ax[0].legend()
    em = np.array([e_max(n) for n in NS[1:]])
    gap = (p[1:] - p[0]) - (t[1:] - t[0])
    ax[1].plot(NS[1:], gap, "o", label="simulated")
    ax[1].plot(
        NS[1:], (1 - RHO**2) * s_hat * em, label="(1-rho^2) * s_hat * E[max]"
    )
    ax[1].plot(
        NS[1:],
        (1 - RHO) * s_hat * np.sqrt(2 * np.log(NS[1:])),
        "--",
        label="draft formula",
    )
    ax[1].set(
        xscale="log",
        xlabel="N",
        ylabel="proxy gain - true gain",
        title="Gaussian regime: Gap(N)",
    )
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("bon_sim.png", dpi=150)
    print("\nsaved bon_sim.png")
