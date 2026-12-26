"""
How much ground truth does it take to locate N*? (GSM8K-like toy)

Each problem has M samples whose correctness follows from one gold answer, so a
labeled problem labels all M samples at once. A reward model A selects; a small
fraction of wrong answers are polished "hacks" that A over-rates, so the accuracy
of A's best-of-N pick rises, peaks at N*, then falls. Compared:
  - no labels, a judge that does not share A's exploit (the assumption holds)
  - no labels, a judge that falls for half of A's exploit (the assumption fails)
  - n labeled problems and nothing else
The last line checks a rule of thumb, n ~ (2 s / Delta)^2, where Delta is the
accuracy you lose by overshooting from N* to a given N and s is the per-problem
SD of that paired difference.
"""

import numpy as np
from nstar_from_disagreement import bon_eval

POP, M, SEED, TRIALS = 3000, 256, 7, 1000
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
HACK_FRAC, SEP_A, BONUS, SEP_J = 0.03, 1.5, 2.2, 1.0

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    per_problem = []
    for _ in range(POP):
        p = rng.random()  # this problem's pass rate
        c = (rng.random(M) < p).astype(
            float
        )  # correctness, from the gold answer
        hack = (c == 0) & (rng.random(M) < HACK_FRAC)  # polished wrong answers
        A = SEP_A * (c + BONUS * hack) + rng.standard_normal(
            M
        )  # selector that over-rates hacks
        clean = SEP_J * c + rng.standard_normal(M)
        cofooled = SEP_J * (c + 0.5 * BONUS * hack) + rng.standard_normal(M)
        per_problem.append(
            bon_eval(A, np.column_stack([c, clean, cofooled]), NS)
        )
    C = np.array(
        per_problem
    )  # (problems, len(NS), [truth, clean judge, co-fooled judge])
    truth = C[:, :, 0].mean(0)
    best, i_star = truth.max(), int(np.argmax(truth))

    def regret(curve):  # accuracy points lost by stopping at this curve's peak
        return 100 * (best - truth[int(np.argmax(curve))])

    print(
        "accuracy of A's best-of-N pick:",
        {n: round(float(a), 3) for n, a in zip(NS, truth)},
        f"-> N* = {NS[i_star]}\n",
    )
    print(
        f"no labels, clean judge:       regret {regret(C[:, :, 1].mean(0)):.2f} points"
    )
    print(
        f"no labels, co-fooled judge:   regret {regret(C[:, :, 2].mean(0)):.2f} points"
    )
    for n in [10, 25, 50, 100]:
        r = [
            regret(C[rng.choice(POP, n, replace=False), :, 0].mean(0))
            for _ in range(TRIALS)
        ]
        print(
            f"{n:3d} labeled problems:        regret {np.mean(r):.2f} points "
            f"(90th percentile {np.percentile(r, 90):.2f})"
        )
    j = NS.index(64)
    d = C[:, i_star, 0] - C[:, j, 0]
    print(
        f"\noverspending to N={NS[j]}: Delta = {d.mean():.3f}, s = {d.std():.3f}, "
        f"n ~ (2s/Delta)^2 = {(2 * d.std() / d.mean()) ** 2:.0f} labeled problems"
    )
