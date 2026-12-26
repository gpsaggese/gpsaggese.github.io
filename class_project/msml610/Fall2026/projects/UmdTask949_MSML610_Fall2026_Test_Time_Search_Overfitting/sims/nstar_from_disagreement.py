"""
Milestone 3 toy example: predicting N* from verifier disagreement, without labels.

Each candidate has a hidden true quality v (within-problem SD units). Four
verifiers score every candidate; none of them sees v:
  A  the reward model you select with; fooled by rare "hack" candidates
  B  an independent verifier (think: LLM judge from another model family)
  C  another independent verifier (think: answer-consensus score)
  D  a verifier that shares A's blind spot (think: another RM from A's family)
Hacks (0.5% of candidates) have true quality -1, but A and D rate them about +3.5.

Label-free recipe:
  1. Triad: if errors are independent, corr(A,B) = rho_A * rho_B, etc., so each
     verifier's correlation with truth comes from pairwise correlations alone:
     rho_A = sqrt(r_AB * r_AC / r_BC). Its scale is lambda = rho * sd(score).
  2. Held-out curve: run best-of-N with A and score A's pick with B. B's errors
     are independent of A's, so B's average on A's picks = shift + lambda_B x
     (true quality of A's picks): same shape as the hidden curve, same peak.
The hidden truth v is used only to check the estimates.
"""

import numpy as np
from scipy.special import gammaln

P, M, HACK_RATE, SEED = 1000, 1024, 0.005, 0
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
RHO = {
    "A": 0.8,
    "B": 0.6,
    "C": 0.5,
    "D": 0.6,
}  # corr with truth on ordinary candidates
HACK_SEEN_AS = {
    "A": 3.5,
    "D": 3.5,
}  # quality A and D perceive in a hack (truth: -1)
COLS = ["truth", "A", "B", "C", "D"]


def log_comb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def bon_eval(selector, evaluators, ns=NS):
    """Expected score, under each evaluator column, of the best-of-n pick by
    `selector`, averaged exactly over all n-subsets of one problem's pool."""
    m = len(selector)
    order = np.argsort(selector, kind="stable")
    ev = np.asarray(evaluators, float)[order]
    _, grp = np.unique(selector[order], return_inverse=True)
    cnt = np.bincount(grp)
    rank = np.arange(1, m + 1)
    rows = []
    for n in ns:
        w = np.exp(log_comb(rank - 1, n - 1) - log_comb(m, n))
        w = (np.bincount(grp, w) / cnt)[
            grp
        ]  # tied candidates share selection probability
        rows.append(w @ ev)
    return np.array(rows)  # shape (len(ns), n_evaluators)


def simulate_problem(rng):
    hack = rng.random(M) < HACK_RATE
    v = np.where(hack, -1.0, rng.standard_normal(M))
    cols = [v]
    for k, rho in RHO.items():
        seen = np.where(hack, HACK_SEEN_AS[k], v) if k in HACK_SEEN_AS else v
        noise = np.sqrt(1 / rho**2 - 1) * rng.standard_normal(M)
        cols.append(
            seen + noise + rng.normal()
        )  # per-problem offset; cancels within problem
    return np.column_stack(cols)  # (M, 5): truth, A, B, C, D


def triad_rho(r, i, j, k):
    """Verifier i's correlation with the shared latent, from pairwise correlations."""
    return np.sqrt(r[i, j] * r[i, k] / r[j, k])


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    pools = [simulate_problem(rng) for _ in range(P)]

    # Step 1: triad on within-problem-centered scores (best-of-N only compares within a problem).
    X = np.vstack([s - s.mean(0) for s in pools])
    r = np.corrcoef(X[:, 1:], rowvar=False)  # verifiers only: 0=A 1=B 2=C 3=D
    sd = X[:, 1:].std(0)
    rho_hat = {
        "A": triad_rho(r, 0, 1, 2),
        "B": triad_rho(r, 1, 0, 2),
        "C": triad_rho(r, 2, 0, 1),
        "D": triad_rho(r, 3, 1, 2),
    }
    lam = {k: rho_hat[k] * sd[i] for i, k in enumerate("ABCD")}
    print("pairwise r_AB, r_AC, r_BC:", np.round([r[0, 1], r[0, 2], r[1, 2]], 3))
    print(
        "triad estimate of corr with truth:",
        {k: round(float(x), 3) for k, x in rho_hat.items()},
    )
    print(
        "actual corr with truth (hidden):  ",
        np.round(np.corrcoef(X, rowvar=False)[0, 1:], 3),
    )
    print(
        "tetrads r_AB*r_CD, r_AC*r_BD, r_AD*r_BC:",
        np.round([r[0, 1] * r[2, 3], r[0, 2] * r[1, 3], r[0, 3] * r[1, 2]], 4),
    )

    # Step 2: best-of-N with A as the selector, scored by every column, in truth units.
    curves = np.mean([bon_eval(s[:, 1], s) for s in pools], axis=0)
    est = (curves - curves[0]) / np.array([1.0] + [lam[k] for k in "ABCD"])
    print("\n   N   truth A(self) B-view  C-view  D-view")
    for n, row in zip(NS, est):
        print(f"{n:4d}" + "".join(f"{x:8.2f}" for x in row))
    for j, name in enumerate(COLS):
        if name != "A":
            print(f"N* read off {name:5s}: {NS[int(np.argmax(est[:, j]))]}")
    print("D-view / B-view:", np.round(est[1:, 4] / est[1:, 2], 2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(NS, est[:, 0], color="0.6", lw=7, alpha=0.5, label="truth (hidden)")
    for j, style in [(1, ":"), (2, "o-"), (3, "s-"), (4, "^--")]:
        ax.plot(
            NS,
            est[:, j],
            style,
            label=f"{COLS[j]}'s view" + (" (its own score)" if j == 1 else ""),
        )
    ax.set(
        xscale="log",
        xlabel="N",
        ylabel="gain of A's pick (SD of true quality)",
        title="Reading N* off independent verifiers",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("nstar_from_disagreement.png", dpi=150)
    print("\nsaved nstar_from_disagreement.png")
