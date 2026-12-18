"""Checks of the comparison of the mean and of the last step reward of the process model.

EXPLORATORY. This module was added on 2026-12-14, after both runs were analyzed. A review of
the paper proposed these checks and computed them first.
They are computed again here with the code of this project. They test no expectation, write no
verdict and change no table of the frozen analyses.

The comparison (`process_followup.py`). The process model gives a reward to every step of a
response. Read as the mean of its step rewards it shares fewer top wrong answers with the two
reward models than read as its last step reward, and each reward model adds more accuracy to the
mean than to the last step. Four checks:

1. Ranks inside the draw (`gpu_readout_within_draw.csv`). `process_followup.py` ranks a score
   over all the candidates of a problem and then meets subsets of N of them, so a rank sum uses
   candidates that are not in the subset. Here `DRAWS` random subsets of N = 25 candidates are
   drawn per problem, without replacement, the same subsets for every selector. Every score is
   ranked inside the subset (ties share a rank), a pair selects by the sum of its two ranks and
   the candidates tied at the top share the credit. The shuffle is also inside the subset: the
   two process scores of a wrong answer (mean and last step) move together to another wrong
   answer of the subset and the correct answers keep theirs. Each reading alone then selects
   with the same accuracy in every subset, and only what the process scores share with a reward
   model on the wrong answers of the subset changes. The shuffle needs the labels.
   Columns as in `process_followup.py`: `comparison`, `n`, `first`, `second`, `diff`, `lo`, `hi`.
2. Other summaries of the step rewards (`gpu_readout_summaries.csv`): the minimum, the maximum,
   the product (ranked by the sum of the logarithms), the geometric mean (the mean of the
   logarithms) and the mean without the last step (the only step of a response with one step).
   One row per summary: `lift`, the shared top 10% of the finished wrong answers over
   independence inside 3 length bands, mean of the two pairs with a reward model, as in
   `process_model.py`, with its interval; the exact best-of-N accuracy `alone` and in a rank sum
   with each reward model (`pair_0.6B`, `pair_8B`), ranks over all the candidates as in
   `process_followup.py`; the gain of each pair over the summary alone and the pair minus the
   same pair of the last step, with their intervals. Accuracy in percent, differences in points.
3. Overlap against the Gaussian reference (`gpu_readout_overlap.csv`), read from the tail tables
   that `process_model.py` wrote for the two readings (`--tails`): for the top 10% of the
   finished wrong answers inside length bands, mean of the two pairs with a reward model in both
   directions, the fitted and the calibrated correlation of the normal scores, the observed
   conditional `overlap`, its value under `independence` and under the calibrated `gaussian`
   reference, and the `excess` of the overlap over that reference, in percent and points.
4. The gain of the 8B reward model next to the process model in the Weaver files
   (`readout_weaver_partner.csv`, `--weaver`): the exact best-of-N accuracy of the stored mean of
   the step rewards alone and in a rank sum with `Skywork`, with the paired difference and its
   interval over the resamples of the unique prompts. The Weaver files have no last step reward,
   so this tests the gain of a partner and not the comparison of the two readings.

Intervals are 95% percentile intervals over 3,000 resamples of the problems, with the subsets
and the shuffles held fixed. No correction for multiple comparisons is applied.

    python -m tailcofool.experiments.readout_checks --run runs/full_math500_llama8b \\
        --scores runs/prm_qwen7b/prm_QwenPRM.parquet --tails results/process_model
    python -m tailcofool.experiments.readout_checks --weaver
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..metrics import bon, cofool, ranks
from . import common
from . import deep_tail as dt
from . import process_followup as pf
from . import process_model as pm

BUDGET = 25
DRAWS = 512  # random subsets per problem
SEED = pf.SEED + 1
WITHIN = "gpu_readout_within_draw.csv"
SUMMARIES = "gpu_readout_summaries.csv"
OVERLAP = "gpu_readout_overlap.csv"
WEAVER = "readout_weaver_partner.csv"
PARTNERS = {"0.6B": pf.SMALL, "8B": pf.BIG}
SUMMARY_NAMES = (
    "mean",
    "last",
    "minimum",
    "maximum",
    "product",
    "geometric mean",
    "mean without the last step",
)
WEAVER_PRM = "s__QwenPRM_avg"
WEAVER_PARTNER = "s__Skywork"
WEAVER_COLUMNS = ["file", "problems", "n", "mean", "pair", "diff", "lo", "hi"]
READINGS = {"mean": "", "last": "_last"}
OVERLAP_COLUMNS = [
    "reading",
    "pairs",
    "rho",
    "rho_cal",
    "overlap",
    "independence",
    "gaussian",
    "excess",
    "lift",
]


# ------------------------------------------------------------- 1. inside the draw
def top_credit(score, correct):
    """Share of the correct answers among the candidates tied at the top of each draw: (D, N)
    arrays, returns (D,)."""
    top = score == score.max(axis=1, keepdims=True)
    return (top & correct).sum(axis=1) / top.sum(axis=1)


def wrong_permutation(correct, rng):
    """Index (D, N) that moves the wrong answers of each draw among themselves at random and
    keeps every correct answer in its place."""
    d, n = correct.shape
    key = np.where(correct, np.inf, rng.random((d, n)))
    # The wrong answers in a random order and in the order of the draw, the correct ones after.
    order = np.argsort(key, axis=1)
    slots = np.argsort(correct, axis=1, kind="stable")
    k = (~correct).sum(axis=1, keepdims=True)
    out = np.empty((d, n), dtype=int)
    np.put_along_axis(
        out, slots, np.where(np.arange(n) < k, order, slots), axis=1
    )
    return out


def within_draw(data, budget=BUDGET, draws=DRAWS, n_boot=pf.N_BOOT):
    """The comparisons of the two readings with the ranks and the shuffle inside each draw of
    `budget` candidates. `data` holds the arrays of `process_followup.load`.

    One generator draws the resamples first, then the subsets and the shuffle of each problem.
    """
    correct = data["correct"]
    p, m = correct.shape
    if not 1 <= budget <= m:
        raise ValueError(f"Expected a budget in [1, {m}], got {budget}")
    rng = np.random.default_rng(SEED)
    w = pf.boot_weights(rng, p, n_boot)
    cols = [*PARTNERS.values(), "score", "score_last"]
    x = np.stack([data[c] for c in cols], axis=-1)
    acc = {}
    for i in range(p):
        idx = np.argsort(rng.random((draws, m)), axis=1)[:, :budget]
        c = correct[i][idx]
        small, big, mean, last = np.moveaxis(rankdata(x[i][idx], axis=1), -1, 0)
        perm = wrong_permutation(c, rng)
        moved = {
            "mean": np.take_along_axis(mean, perm, axis=1),
            "last": np.take_along_axis(last, perm, axis=1),
        }
        sel = {"mean": mean, "last": last, "mean + last": mean + last}
        for rm, r in (("0.6B", small), ("8B", big)):
            for agg, v in (("mean", mean), ("last", last)):
                sel[f"{agg} + {rm}"] = v + r
                sel[f"{agg} + {rm}, wrong shuffled"] = moved[agg] + r
        for name, score in sel.items():
            acc.setdefault(name, np.zeros(p))[i] = (
                100 * top_credit(score, c).mean()
            )
    rows = []

    def add(name, first, second):
        rows.extend(
            pf.compare(name, first[:, None], second[:, None], [budget], w)
        )

    add("last minus mean, alone", acc["last"], acc["mean"])
    add("mean + last minus mean", acc["mean + last"], acc["mean"])
    for rm in PARTNERS:
        gap = acc[f"mean + {rm}"] - acc[f"last + {rm}"]
        moved_gap = (
            acc[f"mean + {rm}, wrong shuffled"]
            - acc[f"last + {rm}, wrong shuffled"]
        )
        add(
            f"pair with {rm}: mean minus last",
            acc[f"mean + {rm}"],
            acc[f"last + {rm}"],
        )
        add(f"gain from adding {rm}: mean", acc[f"mean + {rm}"], acc["mean"])
        add(f"gain from adding {rm}: last", acc[f"last + {rm}"], acc["last"])
        add(
            f"gain from adding {rm}: mean minus last",
            acc[f"mean + {rm}"] - acc["mean"],
            acc[f"last + {rm}"] - acc["last"],
        )
        add(
            f"pair with {rm}, wrong shuffled in the draw: mean minus last",
            acc[f"mean + {rm}, wrong shuffled"],
            acc[f"last + {rm}, wrong shuffled"],
        )
        add(
            f"pair with {rm}: mean minus last, observed minus shuffled",
            gap,
            moved_gap,
        )
    add("mean + 0.6B minus mean + last", acc["mean + 0.6B"], acc["mean + last"])
    return pd.DataFrame(rows, columns=pf.COLUMNS)


# ------------------------------------------------- 2. other summaries of the steps
def step_summaries(scores):
    """One column per summary of the step rewards of every candidate, next to the key columns.
    `scores` is the file of `score_prm.py` with its list of step rewards (`steps`)."""
    n = scores.n_steps.to_numpy()
    if (scores.n_scored.to_numpy() != n).any() or n.min() < 1:
        raise ValueError("Expected a reward for every step of every candidate")
    steps = np.concatenate([np.asarray(v, float) for v in scores.steps])
    if len(steps) != n.sum() or steps.min() <= 0 or steps.max() > 1:
        raise ValueError("Expected step rewards in (0, 1]")
    starts = np.cumsum(n) - n
    total = np.add.reduceat(steps, starts)
    logs = np.add.reduceat(np.log(steps), starts)
    last = steps[starts + n - 1]
    out = scores[dt.KEY].copy()
    out["mean"] = total / n
    out["last"] = last
    out["minimum"] = np.minimum.reduceat(steps, starts)
    out["maximum"] = np.maximum.reduceat(steps, starts)
    out["product"] = logs
    out["geometric mean"] = logs / n
    out["mean without the last step"] = np.where(
        n > 1, (total - last) / np.maximum(n - 1, 1), last
    )
    stored = {
        "mean": "score",
        "last": "score_last",
        "minimum": "score_min",
        "maximum": "score_max",
    }
    for name, col in stored.items():
        if not np.allclose(out[name], scores[col], rtol=0, atol=1e-9):
            raise ValueError(f"The steps do not give the stored column {col}")
    return out


def band_counts(first, second, band):
    """Per problem, the number of wrong answers in the top 10% of both scores and its expectation
    under independence, summed over the bands. `band` (P, M) is -1 outside the wrong answers."""
    scores = np.stack([first, second], axis=-1)
    joint, expected = np.zeros(len(first)), np.zeros(len(first))
    for b in range(dt.N_BANDS):
        mask = band == b
        u = ranks.percentiles(scores, mask)
        tail, both = cofool.tail_counts(u, [pm.TOP])
        size = np.broadcast_to(mask.sum(axis=1)[:, None, None], both.shape[:3])
        expected += cofool.independence_expectation(tail, size)[:, 0, 1, 0]
        joint += both[:, 0, 1, 0]
    return joint, expected


def summaries(table, scores, budget=BUDGET, n_boot=pf.N_BOOT):
    """The table of the summaries of the step rewards for the table of a run and the file of
    `score_prm.py`."""
    extra = step_summaries(scores)
    t = table.merge(extra, on=dt.KEY, validate="1:1").sort_values(dt.KEY)
    sizes = t.groupby("problem_id").size()
    if len(t) != len(table) or sizes.nunique() != 1:
        raise ValueError(
            "Expected the steps of every candidate and the same number of candidates "
            "in every problem"
        )
    shape = (len(sizes), int(sizes.iloc[0]))

    def dense(col):
        return t[col].to_numpy().reshape(shape)

    correct = dense("correct").astype(bool)
    finished = dense("finish_reason") != "length"
    partner = {}
    for rm, col in PARTNERS.items():
        x = dense(col).astype(float)
        missing = ~np.isfinite(x)
        # A missing score never wins.
        partner[rm] = np.where(missing, x[~missing].min() - 1.0, x)
    # The population and the bands of the tails of `deep_tail.py`.
    ok = (finished & correct).any(axis=1) & (finished & ~correct).any(axis=1)
    wrong = (finished & ~correct)[ok]
    band = dt.length_bands(
        dense("n_tokens").astype(float)[ok], wrong, dt.N_BANDS
    )
    rng = np.random.default_rng(SEED)
    w = pf.boot_weights(rng, shape[0], n_boot)

    def acc(x):
        return 100 * bon.bon_accuracy(x, correct, [budget])[:, 0]

    def lift(score):
        counts = [band_counts(v[ok], score[ok], band) for v in partner.values()]
        point = np.mean([j.sum() / e.sum() for j, e in counts])
        draws = np.mean([(w[:, ok] @ j) / (w[:, ok] @ e) for j, e in counts], 0)
        return (point, *np.quantile(draws, [0.025, 0.975]))

    def diff(a, b):
        d = a - b
        return (d.mean(), *np.quantile(w @ d, [0.025, 0.975]))

    value = {k: dense(k).astype(float) for k in SUMMARY_NAMES}
    rank = {k: rankdata(v, axis=1) for k, v in (value | partner).items()}
    last_pair = {rm: acc(rank["last"] + rank[rm]) for rm in PARTNERS}
    rows = []
    for name in SUMMARY_NAMES:
        alone = acc(value[name])
        row = {"summary": name, "n": budget}
        row["lift"], row["lift_lo"], row["lift_hi"] = lift(value[name])
        row["alone"] = alone.mean()
        for rm in PARTNERS:
            pair = acc(rank[name] + rank[rm])
            row[f"pair_{rm}"] = pair.mean()
            for key, d in (
                (f"gain_{rm}", diff(pair, alone)),
                (f"minus_last_pair_{rm}", diff(pair, last_pair[rm])),
            ):
                row[key], row[key + "_lo"], row[key + "_hi"] = d
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------- 3. the Gaussian reference
def overlap(tails_dir):
    """One row per reading from the tail tables of `process_model.py` in `tails_dir`."""
    rows = []
    for reading, tag in READINGS.items():
        path = Path(tails_dir) / f"{pm.SUMMARY}{tag}_finished_tails.parquet"
        t = pd.read_parquet(path)
        x = t[
            (t.q == pm.TOP)
            & (t.control == pm.BANDS)
            & t.kind.isin(["orm-prm", "prm-orm"])
        ]
        if len(x) != 4 or not x.reliable.all():
            raise ValueError(
                f"Expected four reliable rows of mixed pairs in {path}"
            )
        rows.append(
            {
                "reading": reading,
                "pairs": len(x),
                "rho": x.rho.mean(),
                "rho_cal": x.rho_cal.mean(),
                "overlap": 100 * x.lam.mean(),
                "independence": 100 * x.lam_ind.mean(),
                "gaussian": 100 * x.lam_gauss_cal.mean(),
                "excess": 100 * x.excess_cal.mean(),
                "lift": x.lift.mean(),
            }
        )
    return pd.DataFrame(rows, columns=OVERLAP_COLUMNS)


# ------------------------------------------------------------ 4. the Weaver files
def partner_row(problem_ids, correct, mean, partner, budget, n_boot=pf.N_BOOT):
    """The exact best-of-N accuracy of `mean` alone and in a rank sum with `partner`, and their
    paired difference with its interval over the resamples of the unique prompts. Arrays (P, M)."""
    correct = np.asarray(correct, bool)
    filled = []
    for x in (mean, partner):
        x = np.asarray(x, float)
        missing = ~np.isfinite(x)
        # A missing score never wins.
        filled.append(np.where(missing, x[~missing].min() - 1.0, x))
    alone = 100 * bon.bon_accuracy(filled[0], correct, [budget])[:, 0]
    rank_sum = rankdata(filled[0], axis=1) + rankdata(filled[1], axis=1)
    pair = 100 * bon.bon_accuracy(rank_sum, correct, [budget])[:, 0]
    d = pair - alone
    groups = common.prompt_groups(problem_ids)
    w = common.prompt_weights(groups, n_boot, np.random.default_rng(SEED))
    lo, hi = np.quantile(w @ d / len(d), [0.025, 0.975])
    return {
        "problems": len(correct),
        "n": budget,
        "mean": alone.mean(),
        "pair": pair.mean(),
        "diff": d.mean(),
        "lo": lo,
        "hi": hi,
    }


def weaver_partner(files=None, budget=BUDGET, n_boot=pf.N_BOOT):
    """`partner_row` for the Weaver files, with their stored labels and scores."""
    rows = []
    for file in files or common.FILES:
        t = pd.read_parquet(
            common.CANONICAL / f"{file}.parquet",
            columns=[
                "problem_id",
                "problem_idx",
                "sample_idx",
                "correct",
                WEAVER_PRM,
                WEAVER_PARTNER,
            ],
        ).sort_values(["problem_idx", "sample_idx"])
        sizes = t.groupby("problem_idx").size()
        if sizes.nunique() != 1:
            raise ValueError(
                "Expected the same number of candidates in every problem"
            )
        shape = (len(sizes), int(sizes.iloc[0]))
        row = partner_row(
            t.problem_id.to_numpy().reshape(shape)[:, 0],
            t.correct.to_numpy(bool).reshape(shape),
            t[WEAVER_PRM].to_numpy(float).reshape(shape),
            t[WEAVER_PARTNER].to_numpy(float).reshape(shape),
            budget,
            n_boot,
        )
        rows.append({"file": file} | row)
    return pd.DataFrame(rows, columns=WEAVER_COLUMNS)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", help="run directory of the harness")
    ap.add_argument("--scores", help="file of score_prm.py")
    ap.add_argument(
        "--tails",
        help="folder with the tail tables of process_model.py for the two readings",
    )
    ap.add_argument(
        "--weaver",
        action="store_true",
        help="the gain of the 8B reward model in the Weaver files instead of a run",
    )
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    a = ap.parse_args()
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    if a.weaver:
        frames = {WEAVER: weaver_partner()}
    else:
        if not (a.run and a.scores):
            ap.error("--run and --scores are needed without --weaver")
        table = pd.read_parquet(Path(a.run) / "table.parquet")
        scores = pd.read_parquet(a.scores)
        frames = {
            WITHIN: within_draw(pf.load(table, scores)),
            SUMMARIES: summaries(table, scores),
        }
        if a.tails:
            frames[OVERLAP] = overlap(a.tails)
    for name, frame in frames.items():
        frame.to_csv(summary / name, index=False, float_format="%.6g")
        print(frame.round(3).to_string(index=False))
    print(f"wrote {', '.join(frames)} to {summary}")


if __name__ == "__main__":
    main()
