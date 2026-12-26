"""A free feature of the text next to the process model: does the response end with a boxed answer?

`box` is 1 when the last non-empty line of a response holds a complete \\boxed{...}. It needs
no model. This module asks how much of what the last step reward of the process model adds to
the mean of the step rewards is this one feature.

STATUS.
- First run (`runs/full_math500_llama8b`): EXPLORATORY. The feature was found in a
  review on 2026-12-13, after the results of `process_followup.py` were known,
  and is recomputed here.
- Fresh run (`runs/fresh_math_llama8b`): four predictions, block B of
  docs/fresh_run_execution_note.md, were recorded before any problem of that run was drawn,
  on a script that this module reproduces to the last digit (same seed, same draws):
  B1. `mean + box` minus `mean` is above 0, with its interval.
  B2. `reward pair + box` minus `reward pair` is within 0.5 points of 0.
  B3. `mean + box` minus `last + box` is above 0, with its interval.
  B4. `mean + box` minus `mean + last` and minus `mean + 0.6B` are both positive (no interval
      was predicted to clear 0 at N = 25).
  The frozen script printed the intervals at the larger budget only. The intervals at N = 25
  use the same resamples and were not part of what was frozen.
- The stratified shuffle (below) is exploratory on both runs.

Input: the table of a harness run, its candidates (for the text) and the file of
`harness/score_prm.py`. Every selector meets all the candidates of a problem. A rank sum uses
ranks over the candidates of the problem, as in `process_followup.py`, and the indicator
enters a rank sum through its ranks (two tied groups).

Tables:
- share (`gpu_box_indicator_share.csv`): `group`, its number of `candidates` and the `share`
  of them with a final-line box, in percent. `correct` and `wrong` are over all the
  responses; the other groups say when they are restricted to the finished ones.
- accuracy (`gpu_box_indicator_accuracy.csv`): `selector`, `n` and `accuracy`, the exact
  best-of-N accuracy in percent. `mean` and `last` are the two readings of the process model,
  `0.6B` and `8B` the reward models.
- comparisons (`gpu_box_indicator.csv`): `comparison`, `n`, the accuracy of the `first` and
  of the `second` term, their `diff` and its 95% percentile interval `lo`, `hi` over 3,000
  resamples of the problems. Two kinds of rows:
  the paired differences of the selectors with and without the indicator;
  `pair with <reward model>, ...: mean minus last`: the pair of each reading with a reward
  model, as observed and after the process score is shuffled among the wrong answers of each
  problem (mean of 20 shuffles), with no strata, inside completion status (cut at the token
  cap or not), inside completion status and box, and inside completion status, box and 3
  bands of response length. A shuffle inside strata keeps what the process score shares with
  the strata and removes the rest of what it shares with the reward model on the wrong
  answers.
- lift (`gpu_box_indicator_lift.csv`): shared top 10% of the finished wrong answers of a
  problem over independence, pooled over the problems (`tail_lift`, no length
  bands), for all of them and for those with and without a final-line box.

- transfer (`box_indicator_weaver.csv`, with `--weaver`): does the rule carry over to another
  pipeline? For each Weaver file, with its stored labels and its stored mean of the step
  rewards of the same process model: the `share` of the answers with a final-line box among
  all, `share_correct` and `share_wrong`, the exact best-of-25 accuracy of the `mean` alone
  and of `mean_box`, its rank sum with the indicator over the 100 candidates, and their
  `diff` with its interval over 3,000 resamples of the unique prompts. Exploratory. The Weaver
  files differ from the runs of the harness in the prompt, the generation, the grading and
  the share of finished answers, all at once.

Budgets: as in `process_followup.py` (N = 25 and 64 with 256 candidates, 25 and 32 with 128).
No correction for multiple comparisons is applied. The intervals hold the shuffles fixed.

    python -m tailcofool.experiments.box_indicator --run runs/full_math500_llama8b \\
        --scores runs/prm_qwen7b/prm_QwenPRM.parquet
    python -m tailcofool.experiments.box_indicator --weaver
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..metrics import bon
from . import common
from . import deep_tail as dt
from . import process_followup as pf

PAT = re.compile(r"\\boxed\s*\{")
N_BANDS = 3  # bands of response length among the wrong answers of a problem
SHARE = "gpu_box_indicator_share.csv"
ACCURACY = "gpu_box_indicator_accuracy.csv"
SUMMARY = "gpu_box_indicator.csv"
LIFT = "gpu_box_indicator_lift.csv"
WEAVER = "box_indicator_weaver.csv"
WEAVER_PRM = (
    "s__QwenPRM_avg"  # mean of the step rewards of the same process model
)
WEAVER_BUDGET = 25
WEAVER_COLUMNS = [
    "file",
    "problems",
    "candidates",
    "share",
    "share_correct",
    "share_wrong",
    "n",
    "mean",
    "mean_box",
    "diff",
    "lo",
    "hi",
]
# Paired differences, first selector minus second selector.
PAIRS = (
    ("mean + box", "mean + last"),
    ("mean + box", "mean + 0.6B"),
    ("mean + box", "mean"),
    ("last + box", "last"),
    ("0.6B + box", "0.6B"),
    ("8B + box", "8B"),
    ("reward pair + box", "reward pair"),
    ("mean + 0.6B + box", "mean + box"),
    ("mean + box", "last + box"),
)
LIFT_PAIRS = (
    ("0.6B", "8B"),
    ("0.6B", "mean"),
    ("8B", "mean"),
    ("0.6B", "last"),
    ("8B", "last"),
)


def boxes(text):
    """(start of \\boxed, start of the content, content, end) of every balanced box."""
    out = []
    for m in PAT.finditer(text):
        start, depth = m.end(), 1
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                out.append((m.start(), start, text[start:i].strip(), i + 1))
                break
    return out


def tail_lift(s1, s2, mask, q=0.9):
    """Shared top wrong answers of two models over independence, pooled over the problems."""
    joint = expected = 0.0
    for x, y, m in zip(s1, s2, mask):
        n = int(m.sum())
        k = int(np.ceil((1 - q) * n))
        if n < 10:
            continue
        top_x = rankdata(-x[m], method="ordinal") <= k
        top_y = rankdata(-y[m], method="ordinal") <= k
        joint += (top_x & top_y).sum()
        expected += k * k / n
    return joint / expected


def final_box(text):
    """True when the last non-empty line of `text` holds a complete \\boxed{...}."""
    lines = [x for x in str(text).split("\n") if x.strip()]
    return bool(lines) and bool(boxes(lines[-1]))


def read_box(run):
    """The indicator of every candidate of a run directory: `problem_id`, `sample_idx`, `box`."""
    files = sorted((Path(run) / "candidates").glob("*.parquet"))
    if not files:
        raise ValueError(
            f"Expected the candidates of the run in {run}/candidates"
        )
    c = pd.concat(
        [pd.read_parquet(f, columns=[*dt.KEY, "response"]) for f in files]
    )
    c["box"] = c.response.map(final_box)
    return c[[*dt.KEY, "box"]]


def load(table, scores, box):
    """The arrays of `process_followup.load` with three more: `box`, `finished` (not cut at the
    token cap) and `n_tokens`, all (P, M) in the same order."""
    t = table.merge(box, on=dt.KEY, validate="1:1")
    if len(t) != len(table):
        raise ValueError("Expected the indicator of every candidate")
    data = pf.load(table, scores)
    t = t.sort_values(dt.KEY)
    shape = data["correct"].shape
    data["box"] = t.box.to_numpy(bool).reshape(shape)
    data["finished"] = t.finish_reason.ne("length").to_numpy().reshape(shape)
    data["n_tokens"] = t.n_tokens.to_numpy(float).reshape(shape)
    return data


def shares(data):
    """Share of the candidates with a final-line box, by group."""
    box, correct, finished = data["box"], data["correct"], data["finished"]
    groups = {
        "all candidates": np.ones_like(box),
        "correct": correct,
        "wrong": ~correct,
        "finished": finished,
        "finished wrong": finished & ~correct,
        "finished correct": finished & correct,
        "cut at the token cap": ~finished,
    }
    rows = [
        (k, int(m.sum()), 100 * box[m].mean() if m.any() else np.nan)
        for k, m in groups.items()
    ]
    return pd.DataFrame(rows, columns=["group", "candidates", "share"])


def selectors(data, budgets, n_boot=pf.N_BOOT):
    """The selectors with and without the indicator. Returns (accuracy, comparisons)."""
    correct = data["correct"]
    s = {
        "mean": data["score"],
        "last": data["score_last"],
        "0.6B": data[pf.SMALL],
        "8B": data[pf.BIG],
        "box": data["box"].astype(float),
    }
    r = {k: rankdata(v, axis=1) for k, v in s.items()}

    def acc(x):
        return 100 * bon.bon_accuracy(x, correct, budgets)

    sel = {
        "box alone": acc(s["box"]),
        "mean": acc(s["mean"]),
        "last": acc(s["last"]),
        "mean + last": acc(r["mean"] + r["last"]),
        "mean + 0.6B": acc(r["mean"] + r["0.6B"]),
        "mean + box": acc(r["mean"] + r["box"]),
        "last + box": acc(r["last"] + r["box"]),
        "0.6B + box": acc(r["0.6B"] + r["box"]),
        "8B + box": acc(r["8B"] + r["box"]),
        "0.6B": acc(s["0.6B"]),
        "8B": acc(s["8B"]),
        "reward pair": acc(r["0.6B"] + r["8B"]),
        "reward pair + box": acc(r["0.6B"] + r["8B"] + r["box"]),
        "mean + 0.6B + box": acc(r["mean"] + r["0.6B"] + r["box"]),
        "mean + last + box": acc(r["mean"] + r["last"] + r["box"]),
    }
    rng = np.random.default_rng(pf.SEED)
    w = pf.boot_weights(rng, len(correct), n_boot)
    rows = []
    for a, b in PAIRS:
        rows += pf.compare(f"{a} minus {b}", sel[a], sel[b], budgets, w)
    comparisons = pd.DataFrame(rows, columns=pf.COLUMNS)
    return pf.accuracy_table(sel, budgets), comparisons


def length_bands(n_tokens, wrong):
    """Band 0 to `N_BANDS` - 1 of every wrong answer by its length among the wrong answers of
    its problem, in bands of equal size. The other answers are in band 0."""
    band = np.zeros(n_tokens.shape, dtype=int)
    for i in range(len(n_tokens)):
        idx = np.flatnonzero(wrong[i])
        order = np.argsort(n_tokens[i, idx], kind="stable")
        band[i, idx[order]] = (np.arange(len(idx)) * N_BANDS) // max(1, len(idx))
    return band


def strata(data):
    """The strata of the shuffles: a label per candidate, -1 for the correct answers, which are
    never moved."""
    wrong = ~data["correct"]
    finished = data["finished"].astype(int)
    box = data["box"].astype(int)
    band = length_bands(data["n_tokens"], wrong)
    labels = {
        "no strata": np.zeros_like(finished),
        "completion": finished,
        "completion and box": finished * 2 + box,
        "completion, box and length band": (finished * 2 + box) * N_BANDS + band,
    }
    return {k: np.where(wrong, v, -1) for k, v in labels.items()}


def shuffled(score, labels, rng):
    """The scores shuffled inside every stratum (label >= 0) of each problem."""
    out = score.copy()
    for i in range(len(score)):
        for k in np.unique(labels[i]):
            if k < 0:
                continue
            idx = np.flatnonzero(labels[i] == k)
            out[i, idx] = score[i, rng.permutation(idx)]
    return out


def stratified_shuffle(data, budgets, n_boot=pf.N_BOOT, reps=pf.REPS):
    """Mean minus last in a pair with a reward model, as observed and after the process score
    is shuffled among the wrong answers inside each kind of strata. Returns the comparisons.

    One generator draws the resamples first and then the shuffles, in the order of the loops.
    """
    correct = data["correct"]
    s = {
        "mean": data["score"],
        "last": data["score_last"],
        "0.6B": data[pf.SMALL],
        "8B": data[pf.BIG],
    }
    r = {k: rankdata(v, axis=1) for k, v in s.items()}

    def acc(x):
        return 100 * bon.bon_accuracy(x, correct, budgets)

    kinds = strata(data)
    rng = np.random.default_rng(pf.SEED)
    w = pf.boot_weights(rng, len(correct), n_boot)
    rows = []
    for rm in ("0.6B", "8B"):
        name = f"pair with {rm}, as observed: mean minus last"
        first, second = acc(r["mean"] + r[rm]), acc(r["last"] + r[rm])
        rows += pf.compare(name, first, second, budgets, w)
        for kind, labels in kinds.items():
            first = second = 0
            for _ in range(reps):
                x = shuffled(s["mean"], labels, rng)
                first = first + acc(rankdata(x, axis=1) + r[rm]) / reps
                x = shuffled(s["last"], labels, rng)
                second = second + acc(rankdata(x, axis=1) + r[rm]) / reps
            name = (
                f"pair with {rm}, wrong shuffled inside {kind}: mean minus last"
            )
            rows += pf.compare(name, first, second, budgets, w)
    return pd.DataFrame(rows, columns=pf.COLUMNS)


def lifts(data):
    """Pooled lift at the top 10% of the finished wrong answers, by box status."""
    wrong = data["finished"] & ~data["correct"]
    s = {
        "mean": data["score"],
        "last": data["score_last"],
        "0.6B": data[pf.SMALL],
        "8B": data[pf.BIG],
    }
    groups = {
        "finished wrong answers": wrong,
        "with a final-line box": wrong & data["box"],
        "without a final-line box": wrong & ~data["box"],
    }
    rows = [
        (k, int(m.sum()), f"{a} and {b}", tail_lift(s[a], s[b], m))
        for k, m in groups.items()
        for a, b in LIFT_PAIRS
    ]
    return pd.DataFrame(rows, columns=["group", "answers", "pair", "lift"])


def box_indicator(
    table, scores, box, budgets=None, n_boot=pf.N_BOOT, reps=pf.REPS
):
    """The four tables (share, accuracy, comparisons, lift) for the table of a run, its process
    scores and the indicator of its candidates. The selectors and the shuffles have each their
    own generator, so the numbers of one do not depend on the other."""
    data = load(table, scores, box)
    if budgets is None:
        budgets = pf.default_budgets(data["correct"].shape[1])
    budgets = [int(n) for n in budgets]
    accuracy, comparisons = selectors(data, budgets, n_boot)
    shuffles = stratified_shuffle(data, budgets, n_boot, reps)
    comparisons = pd.concat([comparisons, shuffles], ignore_index=True)
    return shares(data), accuracy, comparisons, lifts(data)


def transfer_row(problem_ids, correct, mean, box, budget, n_boot=pf.N_BOOT):
    """The box rule on one pool of candidates: the share of the answers with a final-line box
    (all, correct, wrong, in percent), the exact best-of-N accuracy of the mean of the step
    rewards alone and in a rank sum with the indicator, and their paired difference with its
    interval over the resamples of the unique prompts. All arrays are (P, M)."""
    correct = np.asarray(correct, bool)
    box = np.asarray(box, bool)
    mean = np.asarray(mean, float)
    missing = ~np.isfinite(mean)
    if missing.any():
        # A missing score never wins.
        mean = np.where(missing, mean[~missing].min() - 1.0, mean)
    rank_sum = rankdata(mean, axis=1) + rankdata(box.astype(float), axis=1)
    alone = 100 * bon.bon_accuracy(mean, correct, [budget])[:, 0]
    paired = 100 * bon.bon_accuracy(rank_sum, correct, [budget])[:, 0]
    diff = paired - alone
    groups = common.prompt_groups(problem_ids)
    w = common.prompt_weights(groups, n_boot, np.random.default_rng(pf.SEED))
    lo, hi = np.quantile(w @ diff / len(diff), [0.025, 0.975])

    def share(mask):
        return 100 * box[mask].mean() if mask.any() else np.nan

    return {
        "problems": len(correct),
        "candidates": correct.size,
        "share": share(np.ones_like(box)),
        "share_correct": share(correct),
        "share_wrong": share(~correct),
        "n": budget,
        "mean": alone.mean(),
        "mean_box": paired.mean(),
        "diff": diff.mean(),
        "lo": lo,
        "hi": hi,
    }


def weaver_transfer(files=None, budget=WEAVER_BUDGET, n_boot=pf.N_BOOT):
    """`transfer_row` for the Weaver files, with their stored labels and their stored mean of
    the step rewards of the process model."""
    keys = ["problem_id", "sample_idx"]
    rows = []
    for file in files or common.FILES:
        table = pd.read_parquet(
            common.CANONICAL / f"{file}.parquet",
            columns=[*keys, "problem_idx", "correct", WEAVER_PRM],
        )
        texts = pd.read_parquet(
            common.CANONICAL / f"{file}_texts.parquet",
            columns=[*keys, "response"],
        )
        t = table.merge(texts, on=keys, how="left", validate="one_to_one")
        if t.response.isna().any():
            raise ValueError("Some candidates have no text row")
        t = t.sort_values(["problem_idx", "sample_idx"])
        sizes = t.groupby("problem_idx").size()
        if sizes.nunique() != 1:
            raise ValueError(
                "Expected the same number of candidates in every problem"
            )
        shape = (len(sizes), int(sizes.iloc[0]))
        row = transfer_row(
            t.problem_id.to_numpy().reshape(shape)[:, 0],
            t.correct.to_numpy(bool).reshape(shape),
            t[WEAVER_PRM].to_numpy(float).reshape(shape),
            t.response.map(final_box).to_numpy(bool).reshape(shape),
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
        "--weaver",
        action="store_true",
        help="apply the box rule to the Weaver files instead of a run",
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
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    if a.weaver:
        frame = weaver_transfer()
        frame.to_csv(summary / WEAVER, index=False, float_format="%.6g")
        print(frame.round(2).to_string(index=False))
        print(f"wrote {WEAVER} to {summary}")
        return
    if not (a.run and a.scores):
        ap.error("--run and --scores are needed without --weaver")
    table = pd.read_parquet(Path(a.run) / "table.parquet")
    scores = pd.read_parquet(a.scores, columns=[*dt.KEY, *pf.PRM_COLUMNS])
    frames = box_indicator(table, scores, read_box(a.run), a.budgets)
    names = [SHARE, ACCURACY, SUMMARY, LIFT]
    for name, frame in zip(names, frames):
        frame.to_csv(summary / name, index=False, float_format="%.6g")
        print(frame.round(2).to_string(index=False))
    print(f"wrote {', '.join(names)} to {summary}")


if __name__ == "__main__":
    main()
