"""Does a second verifier, used alone, correct the wrong pick of a first verifier?

EXPLORATORY. This module was added on 2026-12-14, after both runs were analyzed. A review of
the paper proposed the check and computed it first. It is computed again here with the code of
this project and with its own computation of the reference. It tests no expectation, writes no
verdict and changes no table of the frozen analyses.

The question. `step2_pairs.py` counts how often a second verifier (the evaluator) scores the
wrong answer picked by a first verifier (the selector) above every correct answer of the draw.
That is sufficient for the evaluator to fail on the draw. It is not necessary: without it the
evaluator can still pick another wrong answer. This module counts the outcome itself.

- The event is the one of `step2_pairs.py`: a draw of N = 25 candidates of a problem has a
  correct answer and the selector picks a wrong one. The draws are the same: `subsets` replays
  the random stream of `step2_pairs.picks`, 128 draws per problem.
- `corrected` is the share of the events in which the evaluator, used alone on the same draw,
  picks a correct answer. The candidates tied at the top share the credit, separately for the
  selector and for the evaluator.
- `reference` is the same share after the scores of the evaluator are permuted among the
  correct candidates of the problem and, separately, among its wrong candidates. All the
  candidates of the problem take part, not only those of the draw: a permutation inside the
  draw would keep the best score of each class and change nothing. The selector, the labels
  and the draws stay fixed. The evaluator keeps its scores of each class, so its exact
  best-of-N accuracy is unchanged, and the draw keeps its number of correct answers. Only the
  link between the scores of the evaluator and the candidates inside a class is broken. The
  reference is the exact mean over all the permutations (`reference`), not a sample of them.
  It needs the labels.
- `endorsed` and `event_rate` repeat the strict rule of `step2_pairs.py` on these draws, to
  check the replay against `pairs_endorsement.csv`.

One row per file and kind of ordered pair (selector first): `pairs` ordered pairs, `prompts` the
smallest number of unique prompts with an event among their selectors, mean over the pairs of
`event_rate`, `endorsed`, `corrected` and `reference` as shares, their difference `gap_pp` in
points with a 95% percentile interval `lo`, `hi` over 1,500 resamples of the unique prompts.
The draws are held fixed in the resamples, so the interval has no part for the sampling of the
draws. Intervals are for one row; the files share prompts and verifiers and no correction for
multiple comparisons is applied. The selectors of each kind fail on different draws, so two
rows with different kinds of selector are not compared.

A second table, `pairs_correction_contrast.csv`, compares the two kinds of evaluator on the
events of the same selectors (`contrast`). It was added later on 2026-12-14, after a review of
the next version of the paper proposed the comparison and computed it first. It is exploratory
like the rest. The selectors of one kind are held fixed, every selector counts the same for
the two kinds of evaluator, and a verifier is never its own evaluator. `gap_orm` and `gap_prm`
are the `gap_pp` of the outcome evaluators and of the process evaluators, each against the
reference of its own evaluators, and `diff_pp` is `gap_prm` minus `gap_orm`. The interval of
`diff_pp` takes the difference inside each resample, with the same resamples for the two
kinds: the difference of the endpoints of two rows of the first table is not that interval.
`evaluators` is `all` for all the process evaluators. For the outcome selectors the table
also has one row for each process evaluator alone and one row without it (`not` and its
name). `diff_pp` is no gain of accuracy: the two references differ.

    python -m tailcofool.experiments.correction
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import common
from . import step2_pairs as sp

BUDGET = 25
DRAWS = 128
N_BOOT = 1500
SEED = 20261214
# Problems per block of the random stream in `step2_pairs.picks`.
STREAM_ROWS = 8
TABLE = "pairs_correction.csv"
ENDORSEMENT = "pairs_endorsement.csv"
COLUMNS = [
    "file",
    "kind",
    "pairs",
    "prompts",
    "event_rate",
    "endorsed",
    "corrected",
    "reference",
    "gap_pp",
    "lo",
    "hi",
]
CONTRAST = "pairs_correction_contrast.csv"
CONTRAST_COLUMNS = [
    "file",
    "selector",
    "evaluators",
    "gap_orm",
    "gap_prm",
    "diff_pp",
    "lo",
    "hi",
]


def subsets(p, m, budget=BUDGET, draws=DRAWS):
    """Yield the rows and the draws that `step2_pairs.picks` used for this budget.

    `picks` takes its draws from one random stream, one budget of `step2_pairs.NS` after the
    other and 8 problems at a time. The draws of the smaller budgets are taken here too, so
    that the stream is at the same place.
    """
    if budget not in sp.NS:
        raise ValueError(f"Expected a budget of step2_pairs.NS, got {budget}")
    rng = np.random.default_rng(sp.SEED)
    for n in sp.NS:
        for start in range(0, p, STREAM_ROWS):
            rows = np.arange(start, min(p, start + STREAM_ROWS))
            u = rng.random((len(rows), draws, m))
            if n == budget:
                yield rows, np.argpartition(u, n - 1, axis=2)[:, :, :n]
        if n == budget:
            return


def binomials(m, n):
    """Table of the binomial coefficients: row a, column j has the a-choose-j."""
    return np.array(
        [[math.comb(a, j) for j in range(n + 1)] for a in range(m + 1)],
        dtype=float,
    )


def reference(score, correct, n, table=None):
    """Chance that one verifier picks a correct answer after a permutation inside the classes.

    `score` and `correct` are the M scores and labels of one problem. After the permutation a
    draw with k correct answers has k of the scores of the correct class and n - k of the
    scores of the wrong class, each a uniform sample without replacement. Entry k of the
    result is the chance that the largest score of the draw belongs to a correct answer,
    where the answers tied at the top share the credit. It is NaN when the classes do not
    have k and n - k candidates.
    """
    score, correct = np.asarray(score), np.asarray(correct, dtype=bool)
    if table is None:
        table = binomials(len(score), n)
    values, block = np.unique(score, return_inverse=True)
    in_c = np.bincount(block[correct], minlength=len(values))
    in_w = np.bincount(block[~correct], minlength=len(values))
    below_c, below_w = np.cumsum(in_c) - in_c, np.cumsum(in_w) - in_w
    # Sets of k correct scores with their largest in a block of equal scores, times sets of
    # n - k wrong scores all below the block. Column k of the reversed table is n - k.
    wins = (
        (table[below_c + in_c] - table[below_c]) * table[below_w][:, ::-1]
    ).sum(axis=0)
    for t in np.flatnonzero((in_c > 0) & (in_w > 0)):
        # u correct and z wrong scores of the draw are tied at the top.
        for u in range(1, min(in_c[t], n - 1) + 1):
            for z in range(1, min(in_w[t], n - u) + 1):
                rest = n - u - z
                j = np.arange(rest + 1)
                wins[u : n - z + 1] += (
                    table[in_c[t], u]
                    * table[in_w[t], z]
                    * (u / (u + z))
                    * table[below_c[t], j]
                    * table[below_w[t], rest - j]
                )
    total = table[in_c.sum()] * table[in_w.sum()][::-1]
    return np.divide(wins, total, out=np.full(n + 1, np.nan), where=total > 0)


def counts(scores, correct, budget=BUDGET, draws=DRAWS):
    """Sums over the draws of each problem, for every selector and ordered pair.

    Returns `events` (problems x verifiers), the mass of the draws with a correct answer in
    which the selector picks a wrong one, and three arrays (problems x selectors x evaluators)
    with the part of that mass that the evaluator endorses strictly, corrects, and corrects
    under the reference.
    """
    p, m, k = scores.shape
    table = binomials(m, budget)
    events = np.zeros((p, k))
    endorsed, corrected, expected = np.zeros((3, p, k, k))
    for rows, idx in subsets(p, m, budget, draws):
        at = rows[:, None, None]
        s, y = scores[at, idx], correct[at, idx]
        top = s == s.max(axis=2, keepdims=True)
        hit = (top & y[..., None]).sum(axis=2) / top.sum(axis=2)
        n_correct = y.sum(axis=2)
        miss = (1 - hit) * (n_correct > 0)[..., None]
        ref = np.array(
            [
                [
                    reference(scores[i, :, v], correct[i], budget, table)
                    for v in range(k)
                ]
                for i in rows
            ]
        )
        # ref is rows x verifiers x number of correct answers; take the number of each draw.
        chance = ref[np.arange(len(rows))[:, None], :, n_correct]
        events[rows] = miss.sum(axis=1)
        endorsed[rows] = sp.endorsements(s, y)[1]
        corrected[rows] = np.einsum("rda,rdb->rab", miss, hit)
        expected[rows] = np.einsum("rda,rdb->rab", miss, chance)
    return events, endorsed, corrected, expected


def summarize(file, roles, groups, sums, draws=DRAWS, n_boot=N_BOOT, seed=SEED):
    """One row per kind of ordered pair, with the interval of observed minus reference."""
    events, endorsed, corrected, expected = sums
    roles = np.asarray(roles)
    a, b = np.where(~np.eye(len(roles), dtype=bool))
    kinds = roles[a] + "-" + roles[b]
    den = events.sum(axis=0)[a]
    w = common.prompt_weights(groups, n_boot, seed)
    den_boot = (w @ events)[:, a]
    if not (den > 0).all() or not (den_boot > 0).all():
        raise ValueError(f"A selector of {file} has no event in a resample")
    gap_boot = 100 * (w @ (corrected - expected)[:, a, b]) / den_boot
    support = np.zeros((groups.max() + 1, len(roles)))
    np.add.at(support, groups, events)
    prompts = (support > 0).sum(axis=0)[a]
    rows = []
    for kind in sorted(set(kinds)):
        of = kinds == kind
        share = {
            name: (x[:, a, b].sum(axis=0) / den)[of].mean()
            for name, x in [
                ("endorsed", endorsed),
                ("corrected", corrected),
                ("reference", expected),
            ]
        }
        lo, hi = np.percentile(gap_boot[:, of].mean(axis=1), [2.5, 97.5])
        rows.append(
            {
                "file": file,
                "kind": kind,
                "pairs": int(of.sum()),
                "prompts": int(prompts[of].min()),
                "event_rate": (den / (len(events) * draws))[of].mean(),
            }
            | share
            | {
                "gap_pp": 100 * (share["corrected"] - share["reference"]),
                "lo": lo,
                "hi": hi,
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def contrast(file, roles, names, groups, sums, n_boot=N_BOOT, seed=SEED):
    """Process against outcome evaluators on the events of the same selectors.

    One row per kind of selector for all the process evaluators and, for the outcome
    selectors, one row for each process evaluator alone and one row without it. Each selector
    has the same number of evaluators in a row, so it counts the same on both sides of the
    difference. The resamples are those of `summarize`.
    """
    events, _, corrected, expected = sums
    roles, names = np.asarray(roles), np.asarray(names)
    a, b = np.where(~np.eye(len(roles), dtype=bool))
    w = np.vstack(
        [np.ones(len(events)), common.prompt_weights(groups, n_boot, seed)]
    )
    den = (w @ events)[:, a]
    if not (den > 0).all():
        raise ValueError(f"A selector of {file} has no event in a resample")
    # Row 0 is the estimate, the other rows are the resamples.
    gap = 100 * (w @ (corrected - expected)[:, a, b]) / den
    process = roles[b] == "prm"
    rows = []
    for selector in ("orm", "prm"):
        of = roles[a] == selector
        sets = {"all": process}
        if selector == "orm":
            # A process model is not its own evaluator. One process evaluator alone keeps
            # all the selectors only when the selectors are outcome models.
            for name in sorted(names[roles == "prm"]):
                sets[name] = names[b] == name
                sets["not " + name] = process & (names[b] != name)
        outcome = gap[:, of & ~process]
        for label, evaluators in sets.items():
            chosen = gap[:, of & evaluators]
            if not outcome.shape[1] or not chosen.shape[1]:
                continue
            diff = chosen.mean(axis=1) - outcome.mean(axis=1)
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            rows.append(
                {
                    "file": file,
                    "selector": selector,
                    "evaluators": label,
                    "gap_orm": outcome[0].mean(),
                    "gap_prm": chosen[0].mean(),
                    "diff_pp": diff[0],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows, columns=CONTRAST_COLUMNS)


def analyze(file):
    """The table of the kinds of pair and the table of the contrasts of one file."""
    scores, correct, groups, meta, *_ = sp.load_pairs(file)
    roles, sums = meta.role.to_numpy(), counts(scores, correct)
    return (
        summarize(file, roles, groups, sums),
        contrast(file, roles, meta.index.to_numpy(), groups, sums),
    )


def check_contrast(table, paired):
    """The gaps of the rows for all the evaluators must be those of the first table."""
    gap = table.set_index(["file", "kind"]).gap_pp
    rows = paired[paired.evaluators == "all"]
    for kind in ("orm", "prm"):
        keys = list(zip(rows.file, rows.selector + "-" + kind))
        if not np.allclose(
            rows["gap_" + kind], gap.loc[keys], rtol=0, atol=1e-9
        ):
            raise ValueError(
                f"The contrast differs from the first table: {kind}"
            )


def check_replay(table, endorsement):
    """The event rate and the strict endorsement must equal those of `step2_pairs.py`."""
    old = pd.read_csv(endorsement)
    old = old[(old.n == BUDGET) & (old.tie == "strict")]
    both = table.merge(old, on=["file", "kind"], validate="one_to_one")
    if len(both) != len(table):
        raise ValueError(f"Rows of {endorsement} are missing")
    for new, stored in [
        ("event_rate_x", "event_rate_y"),
        ("endorsed", "selected"),
        ("pairs_x", "pairs_y"),
    ]:
        if not np.allclose(both[new], both[stored], rtol=2e-5, atol=0):
            raise ValueError(f"The replay differs from {endorsement}: {stored}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    ap.add_argument(
        "--endorsement",
        help=f"table of step2_pairs.py to check the replay against; default is "
        f"{ENDORSEMENT} in the folder of the tables, when it is there",
    )
    a = ap.parse_args()
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    tables, contrasts = zip(*[analyze(file) for file in common.FILES])
    table = pd.concat(tables, ignore_index=True)
    paired = pd.concat(contrasts, ignore_index=True)
    check_contrast(table, paired)
    endorsement = summary / ENDORSEMENT
    if a.endorsement:
        endorsement = Path(a.endorsement)
    if a.endorsement or endorsement.exists():
        check_replay(table, endorsement)
        print(f"event rate and strict endorsement equal {endorsement}")
    else:
        print(f"no {endorsement}: the replay was not checked")
    table.to_csv(summary / TABLE, index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))
    means = table.groupby("kind")[COLUMNS[4:9]].mean()
    print("mean over the files, each file with the same weight")
    print(means.round(4).to_string())
    paired.to_csv(summary / CONTRAST, index=False, float_format="%.6g")
    print("process minus outcome evaluators, events of the same selectors")
    print(paired.round(4).to_string(index=False))
    by_row = paired.assign(
        positive=paired.diff_pp > 0, above=paired.lo > 0, below=paired.hi < 0
    ).groupby(["selector", "evaluators"], sort=False)
    means = by_row[["gap_orm", "gap_prm", "diff_pp"]].mean()
    files = by_row[["positive", "above", "below"]].sum()
    print("mean over the files; files with a positive difference or interval")
    print(means.round(4).join(files).to_string())
    print(f"wrote {TABLE} and {CONTRAST} to {summary}")


if __name__ == "__main__":
    main()
