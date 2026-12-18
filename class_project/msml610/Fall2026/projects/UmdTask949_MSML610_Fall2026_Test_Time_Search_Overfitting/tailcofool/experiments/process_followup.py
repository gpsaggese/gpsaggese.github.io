"""Follow-up of the process-model analysis: the process model as a member of a selector.

EXPLORATORY. This module was added on 2026-12-13, after the results of `process_model.py` were
known. It tests no expectation and writes no verdict, and its tables are to be read as
descriptions of one run.
- The comparison of the mean and of the last step reward of the process model was found in a
  review, after the results. It is recomputed here.
- The addendum of the same day (docs/process_model_addendum.md), written before any score of
  the process model was read, had announced the comparisons of each pair with its members: the
  process model alone, each mixed pair against both of its members and the three verifiers
  against the reward pair, with paired intervals. It recorded a guess and predicted no size.
  The other comparisons of this module were chosen after the results.

Input: the table of a harness run and the file of `harness/score_prm.py`, which has for every
candidate the mean of the step rewards (`score`, the pre-specified score of `process_model.py`)
and their minimum, maximum and last value. Every selector meets all the candidates of a problem.
A pair or a trio selects by the sum of the ranks of its members, ranks over the candidates of
the problem (as in `deep_tail.py`). A missing score is ranked below every real score of its
verifier.

Tables:
- accuracy (`gpu_process_followup_accuracy.csv`), one row per selector and budget: `selector`,
  `n` and `accuracy`, the exact best-of-N accuracy in percent, mean over the problems.
  The selectors come in two groups, each with its own names, and some are the same selector
  under two names (`8B` and `8B reward model`, `mean + 0.6B` and `0.6B + process`).
  Group 1, members: the reward models (8B and 0.6B), the judge and the process model (mean,
  min, max, last step) alone, and the rank sums of the reward pair, of each reward model with
  the process model (mean), of the 0.6B reward model with the judge, of the process model with
  the judge and of the trios.
  Group 2, the two readings of the process model: `mean`, `last` and `min` alone, each with a
  reward model, `mean + last` and `mean + last + 0.6B`. The rows `..., wrong shuffled` are the
  pairs of `mean` or `last` with a reward model after the process score is shuffled among the
  wrong answers of each problem (mean of 20 shuffles): the process score keeps its accuracy
  alone and loses what it shares with the reward model on the wrong answers.
- comparisons (`gpu_process_followup.csv`), one row per paired comparison and budget:
  `comparison`, `n`, the accuracy of the `first` and of the `second` term, their `diff` and its
  95% percentile interval `lo`, `hi` over 3,000 resamples of the problems. In a comparison of
  two gains, `first` and `second` are the gains. Group 1: each pair or trio minus a member, the
  process model minus another verifier, and min, max and last step minus the mean. Group 2:
  last minus mean alone and in a pair with a reward model, the gain from adding a reward model
  to each reading and the difference of the two gains, the same pairs after the shuffle, and
  `mean + last` against its neighbours.

Budgets: N = 25 and the largest budget of `deep_tail.NS` that is at most a quarter of the
candidates per problem (64 with 256 candidates, 32 with 128). No correction for multiple
comparisons is applied. The intervals hold the shuffles fixed.

    python -m tailcofool.experiments.process_followup --run runs/full_math500_llama8b \\
        --scores runs/prm_qwen7b/prm_QwenPRM.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..metrics import bon
from . import common
from . import deep_tail as dt

BIG = "rm_Skywork"
SMALL = "rm_Skywork-Reward-V2-Qwen3-0.6B"
JUDGE = "judge_Qwen7B"
PRM_COLUMNS = ("score", "score_min", "score_max", "score_last")
BUDGET = 25
SEED = 20261213
N_BOOT = 3000  # resamples of the problems
REPS = 20  # shuffles of a process score among the wrong answers
ACCURACY = "gpu_process_followup_accuracy{tag}.csv"
SUMMARY = "gpu_process_followup{tag}.csv"
ACCURACY_COLUMNS = ["selector", "n", "accuracy"]
COLUMNS = ["comparison", "n", "first", "second", "diff", "lo", "hi"]
# The comparisons of group 1, first term minus second term.
MEMBER_PAIRS = (
    ("8B + process", "process model (mean)"),
    ("0.6B + process", "process model (mean)"),
    ("8B + process", "8B reward model"),
    ("0.6B + process", "0.6B reward model"),
    ("reward pair + process", "reward pair"),
    ("reward pair + process", "process model (mean)"),
    ("reward pair + process", "0.6B + process"),
    ("process model (mean)", "0.6B reward model"),
    ("process model (mean)", "judge"),
    ("0.6B + process", "0.6B + judge"),
    ("process + judge", "process model (mean)"),
    ("0.6B + process + judge", "0.6B + process"),
    ("process model (min)", "process model (mean)"),
    ("process model (max)", "process model (mean)"),
    ("process model (last step)", "process model (mean)"),
)


def default_budgets(m):
    """N = 25 and the largest budget of `deep_tail.NS` within a quarter of `m` candidates."""
    trusted = [n for n in dt.NS if n <= m // 4]
    if not trusted:
        raise ValueError(
            f"Expected at least {4 * min(dt.NS)} candidates, got {m}"
        )
    largest = max(trusted)
    return list(dict.fromkeys([min(BUDGET, largest), largest]))


def load(table, scores):
    """Dense (P, M) arrays of a run with its process scores: `correct` and one array per score
    column."""
    prm = scores[[*dt.KEY, *PRM_COLUMNS]]
    t = table.merge(prm, on=dt.KEY, validate="1:1").sort_values(dt.KEY)
    sizes = t.groupby("problem_id").size()
    if len(t) != len(table) or sizes.nunique() != 1:
        raise ValueError(
            "Expected a process score for every candidate and the same number of "
            "candidates in every problem"
        )
    shape = (len(sizes), int(sizes.iloc[0]))
    data = {"correct": t.correct.to_numpy(bool).reshape(shape)}
    # A run without a judge has no selector with it.
    judge = (JUDGE,) if JUDGE in t.columns else ()
    for c in (BIG, SMALL, *judge, *PRM_COLUMNS):
        x = t[c].to_numpy(float).reshape(shape)
        missing = ~np.isfinite(x)
        if missing.all():
            raise ValueError(f"Expected scores in the column {c}")
        # A missing score never wins: it goes below every real score of its verifier.
        data[c] = np.where(missing, x[~missing].min() - 1.0, x)
    return data


def boot_weights(rng, p, n_boot):
    """Weights of `n_boot` resamples of the `p` problems, shape (n_boot, p)."""
    return rng.multinomial(p, np.full(p, 1 / p), size=n_boot) / p


def shuffled_wrong(score, correct, rng):
    """The scores of a verifier shuffled among the wrong answers of each problem."""
    out = score.copy()
    for i in range(len(score)):
        idx = np.flatnonzero(~correct[i])
        out[i, idx] = score[i, rng.permutation(idx)]
    return out


def accuracy_table(acc, budgets):
    """Tidy table of the mean accuracy of every selector of `acc` at every budget."""
    rows = []
    for name, value in acc.items():
        mean = value.mean(axis=0)
        rows += [(name, n, mean[j]) for j, n in enumerate(budgets)]
    return pd.DataFrame(rows, columns=ACCURACY_COLUMNS)


def compare(name, first, second, budgets, weights):
    """Rows of the paired difference `first - second` of two (P, budgets) arrays, with its
    percentile interval over the resamples of the problems."""
    rows = []
    for j, n in enumerate(budgets):
        a, b = first[:, j], second[:, j]
        d = a - b
        lo, hi = np.quantile(weights @ d, [0.025, 0.975])
        rows.append((name, n, a.mean(), b.mean(), d.mean(), lo, hi))
    return rows


def members(data, budgets, n_boot=N_BOOT):
    """Group 1, the process model next to the other verifiers: each verifier alone and the rank
    sums against their members. Returns (accuracy, comparisons)."""
    correct = data["correct"]
    cols = [c for c in (BIG, SMALL, JUDGE, "score") if c in data]
    rank = {c: rankdata(data[c], axis=1) for c in cols}
    sel = {
        "8B reward model": data[BIG],
        "0.6B reward model": data[SMALL],
        "process model (mean)": data["score"],
        "process model (min)": data["score_min"],
        "process model (max)": data["score_max"],
        "process model (last step)": data["score_last"],
        "reward pair": rank[BIG] + rank[SMALL],
        "8B + process": rank[BIG] + rank["score"],
        "0.6B + process": rank[SMALL] + rank["score"],
        "reward pair + process": rank[BIG] + rank[SMALL] + rank["score"],
    }
    if JUDGE in data:
        sel |= {
            "judge": data[JUDGE],
            "0.6B + judge": rank[SMALL] + rank[JUDGE],
            "process + judge": rank["score"] + rank[JUDGE],
            "0.6B + process + judge": rank[SMALL] + rank["score"] + rank[JUDGE],
        }
    acc = {
        k: 100 * bon.bon_accuracy(v, correct, budgets) for k, v in sel.items()
    }
    rng = np.random.default_rng(SEED)
    w = boot_weights(rng, len(correct), n_boot)
    rows = []
    for a, b in MEMBER_PAIRS:
        if a in acc and b in acc:
            rows += compare(f"{a} minus {b}", acc[a], acc[b], budgets, w)
    return accuracy_table(acc, budgets), pd.DataFrame(rows, columns=COLUMNS)


def aggregation(data, budgets, n_boot=N_BOOT, reps=REPS):
    """Group 2, the process model read as the mean or as the last of its step rewards, alone and
    with a reward model. Returns (accuracy, comparisons).

    One generator draws the resamples first and then the shuffles, in the order of the loops.
    """
    correct = data["correct"]
    s = {
        "8B": data[BIG],
        "0.6B": data[SMALL],
        "mean": data["score"],
        "last": data["score_last"],
        "min": data["score_min"],
    }
    r = {k: rankdata(v, axis=1) for k, v in s.items()}

    def acc(x):
        return 100 * bon.bon_accuracy(x, correct, budgets)

    sel = {k: acc(v) for k, v in s.items()}
    for agg in ("mean", "last", "min"):
        for rm in ("0.6B", "8B"):
            sel[f"{agg} + {rm}"] = acc(r[agg] + r[rm])
    sel["mean + last"] = acc(r["mean"] + r["last"])
    sel["mean + last + 0.6B"] = acc(r["mean"] + r["last"] + r["0.6B"])
    sel["reward pair"] = acc(r["0.6B"] + r["8B"])
    rng = np.random.default_rng(SEED)
    w = boot_weights(rng, len(correct), n_boot)
    # The same pairs after the process score is shuffled among the wrong answers.
    for agg in ("mean", "last"):
        for rm in ("0.6B", "8B"):
            total = 0
            for _ in range(reps):
                shuffled = shuffled_wrong(s[agg], correct, rng)
                total = total + acc(rankdata(shuffled, axis=1) + r[rm])
            sel[f"{agg} + {rm}, wrong shuffled"] = total / reps
    rows = []

    def add(name, first, second):
        rows.extend(compare(name, first, second, budgets, w))

    add("last minus mean, alone", sel["last"], sel["mean"])
    for rm in ("0.6B", "8B"):
        add(
            f"pair with {rm}: mean minus last",
            sel[f"mean + {rm}"],
            sel[f"last + {rm}"],
        )
        gain_mean = sel[f"mean + {rm}"] - sel["mean"]
        gain_last = sel[f"last + {rm}"] - sel["last"]
        add(f"gain from adding {rm}: mean", sel[f"mean + {rm}"], sel["mean"])
        add(f"gain from adding {rm}: last", sel[f"last + {rm}"], sel["last"])
        add(f"gain from adding {rm}: mean minus last", gain_mean, gain_last)
        add(
            f"pair with {rm}, wrong shuffled: mean minus last",
            sel[f"mean + {rm}, wrong shuffled"],
            sel[f"last + {rm}, wrong shuffled"],
        )
    add("mean + 0.6B minus mean + last", sel["mean + 0.6B"], sel["mean + last"])
    add("mean + last minus last", sel["mean + last"], sel["last"])
    add(
        "mean + last + 0.6B minus mean + last",
        sel["mean + last + 0.6B"],
        sel["mean + last"],
    )
    return accuracy_table(sel, budgets), pd.DataFrame(rows, columns=COLUMNS)


def followup(table, scores, budgets=None, n_boot=N_BOOT, reps=REPS):
    """The two tables of the follow-up, (accuracy, comparisons), for the table of a run and its
    process scores. Each group has its own generator, so its numbers do not depend on the other
    group."""
    data = load(table, scores)
    if budgets is None:
        budgets = default_budgets(data["correct"].shape[1])
    budgets = [int(n) for n in budgets]
    parts = [
        members(data, budgets, n_boot),
        aggregation(data, budgets, n_boot, reps),
    ]
    # The reward pair is in both groups, with the same accuracy.
    accuracy = pd.concat([a for a, _ in parts]).drop_duplicates(
        ["selector", "n"], ignore_index=True
    )
    comparisons = pd.concat([c for _, c in parts], ignore_index=True)
    return accuracy, comparisons


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run directory of the harness")
    ap.add_argument("--scores", required=True, help="file of score_prm.py")
    ap.add_argument(
        "--tag", default="", help="suffix of the names of the tables"
    )
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    ap.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        help="budgets N (default: 25 and the largest trusted budget)",
    )
    a = ap.parse_args()
    table = pd.read_parquet(Path(a.run) / "table.parquet")
    scores = pd.read_parquet(a.scores, columns=[*dt.KEY, *PRM_COLUMNS])
    accuracy, comparisons = followup(table, scores, a.budgets)
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    names = [ACCURACY.format(tag=a.tag), SUMMARY.format(tag=a.tag)]
    for name, frame in zip(names, (accuracy, comparisons)):
        frame.to_csv(summary / name, index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    wide = accuracy.pivot(index="selector", columns="n", values="accuracy")
    wide = wide.loc[accuracy.selector.unique()]
    wide.columns = [f"N={n}" for n in wide.columns]
    print(wide.round(2).to_string())
    print(comparisons.round(2).to_string(index=False))
    print(f"wrote {' and '.join(names)} to {summary}")


if __name__ == "__main__":
    main()
