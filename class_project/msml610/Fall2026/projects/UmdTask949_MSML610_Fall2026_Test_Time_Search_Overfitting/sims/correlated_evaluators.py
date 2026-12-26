"""
When does a correlated evaluator still find N*? (companion to nstar_from_disagreement.py)

Selector A picks the best of N; evaluator E scores A's pick. E's reading of the
true gain is  G(N) + beta * Gap(N),  where Gap(N) is A's overfitting (its reported
gain minus the real one) and beta is the share of that gap E also believes.

  shared noise    E's ordinary noise correlates with A's (correlation r), so
                  beta = r * NSR_E / NSR_A with NSR = sqrt(1 - rho^2) / rho.
                  It inflates the measured gain by 1 + r * NSR_A * NSR_E but barely
                  moves N*, because this part of the gap grows slowly.
  shared exploit  E falls for a fraction b of the rare "hacks" that fool A. That
                  part of the gap is what creates the peak, so it moves N* a lot,
                  while hardly registering in the global error correlation.
"""

import numpy as np
from nstar_from_disagreement import bon_eval

P, M, HACK_RATE, SEED = 1000, 1024, 0.005, 2
NS = [
    1,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    45,
    50,
    56,
    64,
    72,
    80,
    90,
    100,
    113,
    128,
    160,
    200,
    256,
]
RHO_A, RHO_E, HACK_SEEN_AS = (
    0.8,
    0.6,
    3.5,
)  # A perceives a hack as +3.5; its true quality is -1
R_NOISE = [0.2, 0.4, 0.6, 0.8]
B_EXPLOIT = [0.1, 0.25, 0.5, 1.0]

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    sA, sE = np.sqrt(1 / RHO_A**2 - 1), np.sqrt(1 / RHO_E**2 - 1)
    names = (
        ["independent"]
        + [f"shared noise r={r}" for r in R_NOISE]
        + [f"shared exploit b={b}" for b in B_EXPLOIT]
    )
    pools = []
    for _ in range(P):
        hack = rng.random(M) < HACK_RATE
        v = np.where(hack, -1.0, rng.standard_normal(M))
        eA = sA * rng.standard_normal(M)
        xi = sE * rng.standard_normal((len(names), M))
        ev = [v + xi[0]]
        ev += [
            v + r * (sE / sA) * eA + np.sqrt(1 - r**2) * xi[1 + k]
            for k, r in enumerate(R_NOISE)
        ]
        ev += [
            np.where(hack, -1 + b * (HACK_SEEN_AS + 1), v)
            + xi[1 + len(R_NOISE) + k]
            for k, b in enumerate(B_EXPLOIT)
        ]
        A = np.where(hack, HACK_SEEN_AS, v) + eA
        pools.append(np.column_stack([v, A] + ev))

    gain = np.mean([bon_eval(p[:, 1], p, NS) for p in pools], axis=0)
    gain -= gain[
        0
    ]  # every evaluator has loading 1 here, so gains are in truth units
    truth, best = gain[:, 0], gain[:, 0].max()
    X = np.vstack(pools)
    err_A = X[:, 1] - X[:, 0]
    nsr_A, nsr_E = np.sqrt(1 - RHO_A**2) / RHO_A, np.sqrt(1 - RHO_E**2) / RHO_E
    j8 = NS.index(8)
    print(
        f"true N* = {NS[int(np.argmax(truth))]}, best true gain = {best:.3f} SD\n"
    )
    print(
        f"{'evaluator':24s}{'global err corr':>16s}{'N* read off':>12s}{'regret':>9s}{'gain x @N=8':>13s}"
    )
    for k, name in enumerate(names):
        curve = gain[:, 2 + k]
        j = int(np.argmax(curve))
        corr = np.corrcoef(err_A, X[:, 2 + k] - X[:, 0])[0, 1]
        pred = (
            f" (pred {1 + float(name.split('=')[1]) * nsr_A * nsr_E:.2f})"
            if "noise" in name
            else ""
        )
        print(
            f"{name:24s}{corr:16.3f}{NS[j]:12d}{(best - truth[j]) / best:9.1%}{curve[j8] / truth[j8]:7.2f}{pred}"
        )
