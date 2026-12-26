"""A process reward model on a harness run: do outcome and process models share their mistakes?

H2 and Step 2 found, in the 8 Weaver files, that two outcome reward models share their top wrong
answers and endorse each other's selected mistakes, and that an outcome model and a process model
do not. The deep-tail analysis of the first harness run could not test this contrast, because the
run had no process model. Here the candidates of that run are scored with one
(`harness/score_prm.py`: Qwen2.5-Math-PRM-7B, built as the `QwenPRM` verifier of Weaver), and the
read-outs of `deep_tail.py` and of `blocked_draws.py` are computed for three verifiers: the two
outcome reward models of the run and the process model.

PRE-SPECIFICATION. This docstring and the constants below were fixed on 2026-12-13, before any
candidate of the run had a score of a process model. Known at that time:
- every result of the Weaver files. There, at the top 10%, the lift of the pairs of an outcome and
  a process model is 1.2 to 2.1 by file (0.57 to 1.37 for Skywork with QwenPRM_avg), against 2.8 to
  5.9 for the pairs of outcome models. At N = 25 their endorsement gap is -0.8 to 10.5 points
  (15 to 42), the gain of shuffling the wrong answers -1.2 to 1.1 points (0.8 to 12.3) and the
  excess of blocked draws -0.4 to 0.9 points (0.8 to 10.0);
- every result of the run for its two reward models: lift 5.68 inside length bands at the top
  10%, endorsement gap of 41.5 points at N = 25 and 42.3 at N = 64, gain of 9.9 points at N = 25
  when the wrong answers are shuffled, excess of blocked draws of 9.3 points at N = 64. Also the
  repeated-box test;
- of the process model on this run, only the number of lines of the responses (24 on average),
  which is read from the text.

Verifiers. `rm_Skywork` (Skywork-Reward-Llama-3.1-8B-v0.2, on the base family of the generator)
and `rm_Skywork-Reward-V2-Qwen3-0.6B` are the outcome reward models: the REWARD PAIR. The process
model is the column `score` of the file of `score_prm.py`, the mean of the step rewards, named
QwenPRM_avg as in Weaver. A MIXED PAIR is one reward model with the process model. The judge, the
agreement of the answers and the confidence of the generator are left out. A missing score never
wins.

Read-outs. The code of `deep_tail.py` and `blocked_draws.py` is used as it is, with their
populations ("finished": ended before the token cap; "all"), budgets, length bands and
reliability rule. Every value of the mixed pairs is reported next to the value of the reward
pair from the same computation, with their difference. Intervals are 95% percentile intervals
over 1,000 resamples of the problems, the same resamples for both members of a difference.
1. lift: shared top wrong answers over independence, inside 3 length bands (tails).
2. endorsement gap: how often the evaluator scores the selected mistake above every correct
   answer of the subset, minus the same for the other wrong answers of its length band (picks).
   Two directions: a reward model selects and the process model evaluates, and the reverse.
3. shuffle: gain in accuracy of the rank sum of a pair when the ranks of one member are shuffled
   among the wrong answers (shuffle).
4. blocked excess: share of the draws where every correct answer is dominated by a wrong answer,
   minus the same share when the members are made independent inside each class (blocked draws).

Expected, with the direction fixed in advance. An expectation has two parts. CONTRAST: the value
of the mixed pairs is below the value of the reward pair, with the interval of the difference
below 0. LEVEL: the value of the mixed pairs is below a fixed bound, set just above the largest
value of its kind in the 8 Weaver files.
P1. lift, finished, inside length bands, top 10%, mean of the two mixed pairs. Level: below 2.5.
P2. endorsement gap, finished, at N = 25 and at the largest budget, in each of the two
    directions (4 values). Level: each below 12 points.
P3. shuffle of the wrong answers, all, N = 25, mean of the two mixed pairs. Level: below 2
    points.
P4. blocked excess, all, largest budget, mean of the two mixed pairs. Level: below 2 points.
P5. family. The process model and the 0.6B reward model are both built on Qwen models (of
    different generations); the 8B reward model is built on Llama 3.1. The reward pair therefore
    mixes two families and one mechanism, and the pair of the 0.6B reward model with the process
    model has one family and two mechanisms. Expected: the lift of that mixed pair (finished,
    inside length bands, top 10%) is below the lift of the reward pair, with the interval of the
    difference below 0. The opposite order would say that the base family matters more than the
    mechanism. One pair of each kind cannot separate the family from everything else that
    differs between these three models.
An expectation whose level is not reliable for one of its pairs (rule of H1) is reported as not
testable. Each part is reported as held or failed, whatever the sign.

Open, with no prediction:
O1. Accuracy: best-of-N of the process model alone, of the rank sum of the mixed pairs and of the
    reward pair, and the limit `oracle - blocked` of each.
O2. Depth: the lift and the calibrated excess of the mixed pairs at the top 5%, 2% and 1%.
O3. The panel of the three verifiers: blocked draws and accuracy against the reward pair.
Sensitivity, not part of the expectations: the other population of each read-out; the ranks over
all the wrong answers of a problem; the minimum, the maximum and the last step reward in place
of the mean (`--column`); the steps taken as paragraphs (a second pass of `score_prm.py`).
No correction for multiple comparisons is applied.

Not tested: other process models, other generators and other tasks. The labels are those of the
run (in the audit of the deep-tail analysis 0 of 50 top-ranked wrong answers were correct).

    python -m tailcofool.experiments.process_model --run runs/full_math500_llama8b \\
        --scores runs/prm_qwen7b/prm_QwenPRM.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import blocked_draws as bd
from . import common
from . import deep_tail as dt
from . import step2_pairs as s2

SEED = s2.SEED + 43
PRM_COLUMN = "score"
PRM_NAMES = {
    "score": "QwenPRM_avg",
    "score_min": "QwenPRM_min",
    "score_max": "QwenPRM_max",
    "score_last": "QwenPRM_last",
}
# The reward model that is built on a model of the family of the process model (P5).
SAME_FAMILY = "Skywork-Reward-V2-Qwen3-0.6B"
BUDGET = 25
TOP = 0.9
BANDS = "length bands"
LEVELS = {
    "lift": 2.5,
    "endorsement gap": 12.0,
    "shuffle": 2.0,
    "blocked excess": 2.0,
}
REWARD, MIXED = "reward pair", "mixed pairs"
EVALUATES, SELECTS = "process model evaluates", "process model selects"
TRIO = "reward pair and process model"
OUT = "process_model"
SUMMARY = "gpu_process_model"
COLUMNS = [
    "readout",
    "population",
    "control",
    "level",
    "group",
    "pairs",
    "estimate",
    "lo",
    "hi",
    "reward_pair",
    "diff",
    "diff_lo",
    "diff_hi",
    "reliable",
]
VERDICTS = [
    "expectation",
    "readout",
    "population",
    "level",
    "group",
    "estimate",
    "reward_pair",
    "diff",
    "diff_lo",
    "diff_hi",
    "bound",
    "contrast",
    "below_bound",
]


# ------------------------------------------------------------------------ data
def add_scores(table, scores, column=PRM_COLUMN):
    """The table of the run with the reward models and the process model as its only scores."""
    drop = [
        c
        for c in table.columns
        if c.startswith(("judge_", "exec_", "prm_")) or c in dt.COLUMN_ROLES
    ]
    new = scores[[*dt.KEY, column]].rename(
        columns={column: "prm_" + PRM_NAMES[column]}
    )
    out = table.drop(columns=drop).merge(
        new, on=dt.KEY, how="left", validate="one_to_one", indicator=True
    )
    if len(new) != len(table) or not out["_merge"].eq("both").all():
        raise ValueError("Expected one process score per candidate of the run")
    return out.drop(columns="_merge")


def members(data):
    """Indices of the two reward models and of the process model."""
    orm = np.flatnonzero(data["roles"] == "orm")
    prm = np.flatnonzero(data["roles"] == "prm")
    if len(orm) != 2 or len(prm) != 1:
        raise ValueError(
            f"Expected two reward models and one process model among {data['names']}"
        )
    return [int(k) for k in orm], int(prm[0])


def pair_label(data, k):
    orm, prm = members(data)
    return f"{data['names'][orm[k]]} + {data['names'][prm]}"


# ------------------------------------------------------------------- contrasts
def contrasts(frame, boot, col, groups, by, head):
    """Rows with the mean of `col` over the rows of each group, its interval from the draws
    `boot` (B, rows of frame), and its difference to the group of the reward pair. One block of
    rows per value of the column `by`. `head(value)` gives (control, level) of a block."""
    rows = []
    for value, idx in frame.groupby(by, sort=False).indices.items():
        value = value if isinstance(value, tuple) else (value,)
        sub = frame.iloc[idx]
        ref = np.flatnonzero(groups[REWARD][idx])
        base = boot[:, idx[ref]].mean(axis=1)
        for label, mask in groups.items():
            at = np.flatnonzero(mask[idx])
            if not len(at):
                continue
            draws = boot[:, idx[at]].mean(axis=1)
            control, level = head(value)
            row = {
                "control": control,
                "level": level,
                "group": label,
                "pairs": len(at),
                "estimate": sub[col].to_numpy()[at].mean(),
                "reward_pair": sub[col].to_numpy()[ref].mean(),
            }
            row["lo"], row["hi"] = dt.interval(draws)
            if label != REWARD:
                row["diff"] = row["estimate"] - row["reward_pair"]
                row["diff_lo"], row["diff_hi"] = dt.interval(draws - base)
            if "reliable" in sub:
                both = np.concatenate([at, ref])
                row["reliable"] = bool(sub.reliable.to_numpy()[both].all())
            rows.append(row)
    return rows


def ordered_groups(data, frame):
    """Groups of the rows of a table of ordered pairs (selector, evaluator)."""
    orm, prm = members(data)
    names = data["names"]
    sel, ev = frame.selector.to_numpy(), frame.evaluator.to_numpy()
    groups = {
        REWARD: frame.kind.eq("orm-orm").to_numpy(),
        MIXED: frame.kind.isin(["orm-prm", "prm-orm"]).to_numpy(),
        EVALUATES: frame.kind.eq("orm-prm").to_numpy(),
        SELECTS: frame.kind.eq("prm-orm").to_numpy(),
    }
    for k in range(2):
        one = np.isin(sel, [names[orm[k]], names[prm]])
        one &= np.isin(ev, [names[orm[k]], names[prm]])
        groups[pair_label(data, k)] = one
    return groups


def tail_rows(data, pop, weights, rng, n_random=dt.N_RANDOM, n_rep=dt.N_REP):
    keep = dt.population(data, pop)
    frame, boot = dt.tails(
        data, keep, weights, rng, n_random=n_random, n_rep=n_rep
    )
    groups = ordered_groups(data, frame)
    for label in (EVALUATES, SELECTS):
        del groups[label]  # the tails do not depend on the direction
    rows = []
    for readout, col in (("lift", "lift"), ("calibrated excess", "excess_cal")):
        scale = 100 if col == "excess_cal" else 1
        part = contrasts(
            frame.assign(**{col: scale * frame[col]}),
            scale * boot[col],
            col,
            groups,
            ["control", "q"],
            lambda v: (v[0], dt.level_q(v[1])),
        )
        rows += [{"readout": readout, "population": pop} | r for r in part]
    return frame, rows


def pick_rows(data, pop, weights, ns, draws=dt.DRAWS):
    keep = dt.population(data, pop)
    frame, boot = dt.picks(data, keep, weights, ns, draws)
    groups = ordered_groups(data, frame)
    control = dt.PICK_CONTROLS["gap_band"][0]
    part = contrasts(
        frame,
        boot["gap_band"],
        "gap_band",
        groups,
        ["n"],
        lambda v: (control, f"N={v[0]}"),
    )
    rows = [{"readout": "endorsement gap", "population": pop} | r for r in part]
    return frame, rows


def shuffle_rows(data, pop, weights, ns, reps=dt.REPS):
    orm, prm = members(data)
    names = data["names"]
    keep = dt.population(data, pop)
    frame, boot, accuracy = dt.shuffles(data, keep, weights, ns, reps)
    groups = {
        REWARD: frame.kind.eq("orm-orm").to_numpy(),
        MIXED: frame.kind.eq("orm-prm").to_numpy(),
    }
    for k in range(2):
        one = frame.a.isin([names[orm[k]], names[prm]])
        one &= frame.b.isin([names[orm[k]], names[prm]])
        groups[pair_label(data, k)] = one.to_numpy()
    rows = []
    for cond, label in dt.CONDITIONS.items():
        part = contrasts(
            frame,
            boot[cond],
            cond,
            groups,
            ["n"],
            lambda v, label=label: (label, f"N={v[0]}"),
        )
        rows += [{"readout": "shuffle", "population": pop} | r for r in part]
    for r in accuracy.itertuples():
        rows.append(
            {
                "readout": "accuracy",
                "population": pop,
                "control": "none",
                "level": f"N={r.n}",
                "group": r.kind,
                "pairs": r.members,
                "estimate": r.accuracy,
                "lo": r.lo,
                "hi": r.hi,
            }
        )
    return frame, rows


def blocked_rows(data, keys, pop, stream, ns, n_boot, draws, reps):
    """Blocked draws of the reward pair, of the two mixed pairs and of the three verifiers."""
    orm, prm = members(data)
    panels = [orm, [orm[0], prm], [orm[1], prm], [*orm, prm]]
    groups = {
        REWARD: [0],
        MIXED: [1, 2],
        pair_label(data, 0): [1],
        pair_label(data, 1): [2],
        TRIO: [3],
    }
    rng = np.random.default_rng([SEED, stream])
    keep = dt.population(data, pop)
    use, out = bd.analyze(
        data["scores"],
        data["correct"],
        keys,
        keep,
        panels,
        range(len(panels)),
        ns,
        draws,
        reps,
        rng,
    )
    prompt = common.prompt_groups(data["problem_ids"])
    w = common.prompt_weights(prompt[use], n_boot, rng)
    w = w / w.sum(axis=1, keepdims=True)
    stats = {
        "blocked excess": out["blocked"] - out["blocked_indep"],
        "blocked draws": out["blocked"],
        "limit of the panel": out["oracle"][:, :, None] - out["blocked"],
        "accuracy of the rank sum": out["rank_mean"],
    }
    rows = []
    for readout, values in stats.items():
        for t, n in enumerate(ns):
            base = 100 * values[:, t, groups[REWARD]].mean(axis=1)
            for label, js in groups.items():
                v = 100 * values[:, t, js].mean(axis=1)
                row = {
                    "readout": readout,
                    "population": pop,
                    "control": "none",
                    "level": f"N={n}",
                    "group": label,
                    "pairs": len(js),
                    "estimate": v.mean(),
                    "reward_pair": base.mean(),
                }
                row["lo"], row["hi"] = dt.interval(w @ v)
                if label != REWARD:
                    row["diff"] = row["estimate"] - row["reward_pair"]
                    row["diff_lo"], row["diff_hi"] = dt.interval(w @ (v - base))
                rows.append(row)
    return rows


# -------------------------------------------------------------------- analysis
def analyze(
    data,
    keys,
    n_boot=dt.N_BOOT,
    draws=dt.DRAWS,
    reps=dt.REPS,
    n_random=dt.N_RANDOM,
    n_rep=dt.N_REP,
    blocked_draws=bd.DRAWS,
    blocked_reps=bd.REPS,
):
    """Every read-out on both populations. Returns the detail tables of the deep-tail code by
    name and the tidy table of the contrasts."""
    m = data["correct"].shape[1]
    ns = tuple(n for n in dt.NS if n <= m // 4)
    rng = np.random.default_rng(SEED)
    groups = common.prompt_groups(data["problem_ids"])
    weights = common.prompt_weights(groups, n_boot, rng)
    tables, rows = {}, []
    for stream, pop in enumerate(dt.POPULATIONS):
        tables[f"{pop}_tails"], part = tail_rows(
            data, pop, weights, rng, n_random, n_rep
        )
        rows += part
        tables[f"{pop}_picks"], part = pick_rows(data, pop, weights, ns, draws)
        rows += part
        tables[f"{pop}_shuffle"], part = shuffle_rows(
            data, pop, weights, ns, reps
        )
        rows += part
        rows += blocked_rows(
            data, keys, pop, stream, ns, n_boot, blocked_draws, blocked_reps
        )
    return tables, pd.DataFrame(rows, columns=COLUMNS)


def verdicts(detail, data):
    """The expectations P1 to P5: one row per value, with the two parts of its verdict."""
    largest = max(
        int(x[2:]) for x in detail.level[detail.level.str.startswith("N=")]
    )
    budgets = list(dict.fromkeys([min(BUDGET, largest), largest]))
    top = dt.level_q(TOP)
    same = [k for k in range(2) if SAME_FAMILY in pair_label(data, k)]
    wanted = [("P1", "lift", "finished", BANDS, top, MIXED, LEVELS["lift"])]
    for n in budgets:
        for group in (EVALUATES, SELECTS):
            bound = LEVELS["endorsement gap"]
            control = dt.PICK_CONTROLS["gap_band"][0]
            wanted.append(
                (
                    "P2",
                    "endorsement gap",
                    "finished",
                    control,
                    f"N={n}",
                    group,
                    bound,
                )
            )
    control = dt.CONDITIONS["wrong"]
    level = f"N={budgets[0]}"
    wanted.append(
        ("P3", "shuffle", "all", control, level, MIXED, LEVELS["shuffle"])
    )
    bound = LEVELS["blocked excess"]
    level = f"N={largest}"
    wanted.append(("P4", "blocked excess", "all", "none", level, MIXED, bound))
    for k in same:
        group = pair_label(data, k)
        wanted.append(("P5", "lift", "finished", BANDS, top, group, np.nan))
    rows = []
    for name, readout, pop, control, level, group, bound in wanted:
        hit = detail[
            (detail.readout == readout)
            & (detail.population == pop)
            & (detail.control == control)
            & (detail.level == level)
            & (detail.group == group)
        ]
        if len(hit) != 1:
            raise ValueError(f"Expected one row for {name}: {readout}, {group}")
        r = hit.iloc[0]
        testable = pd.isna(r.reliable) or bool(r.reliable)
        contrast = "not testable"
        below = "not testable" if not np.isnan(bound) else ""
        if testable:
            contrast = "held" if r.diff_hi < 0 else "failed"
            if not np.isnan(bound):
                below = "held" if r.estimate < bound else "failed"
        rows.append(
            {
                "expectation": name,
                "readout": readout,
                "population": pop,
                "level": level,
                "group": group,
                "estimate": r.estimate,
                "reward_pair": r.reward_pair,
                "diff": r["diff"],
                "diff_lo": r.diff_lo,
                "diff_hi": r.diff_hi,
                "bound": bound,
                "contrast": contrast,
                "below_bound": below,
            }
        )
    return pd.DataFrame(rows, columns=VERDICTS)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run directory of the harness")
    ap.add_argument("--scores", required=True, help="file of score_prm.py")
    ap.add_argument(
        "--column",
        default=PRM_COLUMN,
        choices=sorted(PRM_NAMES),
        help="score of the process model (default: the mean of the step rewards)",
    )
    ap.add_argument(
        "--tag",
        default="",
        help="suffix of the output files of a sensitivity pass (none for the "
        "pre-specified one)",
    )
    ap.add_argument("--out", default=OUT, help="folder under results/")
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the two summary tables",
    )
    a = ap.parse_args()
    if (a.column != PRM_COLUMN) and not a.tag:
        raise SystemExit("A pass with another score needs a --tag")
    run = Path(a.run)
    out = common.out_dir(a.out)
    stem = SUMMARY + (f"_{a.tag}" if a.tag else "")
    table = add_scores(
        pd.read_parquet(run / "table.parquet"),
        pd.read_parquet(a.scores),
        a.column,
    )
    path = out / f"{stem}_table.parquet"
    table.to_parquet(path, index=False)
    data = dt.load_table(path)
    answers = pd.read_parquet(
        run / "answers.parquet", columns=[*dt.KEY, "answer_key"]
    ).sort_values(dt.KEY)
    if len(answers) != data["correct"].size:
        raise ValueError("Expected one answer per row of the table")
    keys = bd.answer_ids(answers.answer_key, data["correct"].shape)
    print(
        f"{data['correct'].shape[0]} problems x {data['correct'].shape[1]} candidates | "
        "verifiers: "
        + ", ".join(
            f"{n} ({r}, missing {x:.1%})"
            for n, r, x in zip(data["names"], data["roles"], data["missing"])
        )
    )
    tables, detail = analyze(data, keys)
    for name, frame in tables.items():
        frame.to_parquet(out / f"{stem}_{name}.parquet", index=False)
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    detail.to_csv(
        summary / f"{stem}_detail.csv", index=False, float_format="%.6g"
    )
    top = verdicts(detail, data)
    top.to_csv(summary / f"{stem}.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print(top.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"wrote {len(tables)} tables to {out} and the summary to {summary}")


if __name__ == "__main__":
    main()
