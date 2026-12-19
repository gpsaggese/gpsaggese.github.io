"""Controls of the process-model contrast: what a low rate of shared mistakes can mean.

`process_model.py` compares the pairs of a reward model with the process model against the pair
of the two reward models. A score that knows nothing also shares no mistakes with a reward model,
so it meets the same expectations. This module puts two controls in the place of the process
model, through the same code, and reads the competence condition of the addendum.

ADDENDUM of 2026-12-13 18:04 EST (docs/process_model_addendum.md), written before any score of
the process model was read. It does not change `process_model.py` or its verdicts P1 to P5.
- C0, competence: P1 to P5 are read as support of the claim only if the process model alone, at
  N = 25 and at the largest budget, among all the candidates, is at least as accurate as the
  weaker of the two reward models alone.
- If C0 fails and the interval of the accuracy of the process model alone at the largest budget
  is above the accuracy of a random finished candidate, the verdicts need a reference with the
  same amount of noise. Otherwise P1 to P5 say nothing about the claim.
- Controls: `random`, one independent uniform score per candidate (seed 20261213), and `judge`,
  the score `judge_Qwen7B` of the run. The random control shows what a score without knowledge
  does; the judge is a second score of the outcome kind.

Table (`gpu_process_model_controls.csv`), one row per third score and quantity:
- the eight values of P1 to P5 with the two parts of their verdict, and their counts;
- the accuracy of the third score alone, exact best-of-N among all the candidates, and C0;
- the three verifiers together at the largest budget: the limit `oracle - blocked` and the
  accuracy of the rank sum, each against the pair of reward models. A limit that rises does not
  mean a better panel: the random score raises it and lowers the accuracy.

    python -m tailcofool.experiments.process_controls --run runs/full_math500_llama8b \\
        --scores runs/prm_qwen7b/prm_QwenPRM.parquet
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import bon
from . import blocked_draws as bd
from . import common
from . import deep_tail as dt
from . import process_model as pm

RANDOM_SEED = 20261213
JUDGE = "judge_Qwen7B"
PROCESS = "process model"
SUMMARY = "gpu_process_model_controls.csv"
COLUMNS = [
    "third",
    "quantity",
    "level",
    "estimate",
    "lo",
    "hi",
    "reward_pair",
    "diff",
    "diff_lo",
    "diff_hi",
    "verdict",
]


def control_scores(table, kind):
    """The score of a control for every candidate, in the place of the process score."""
    key = table[dt.KEY]
    if kind == "random":
        rng = np.random.default_rng(RANDOM_SEED)
        return key.assign(score=rng.random(len(table)))
    if kind == "judge":
        return key.assign(score=table[JUDGE].to_numpy())
    raise ValueError(kind)


def run_analysis(table, answers, scores, column=pm.PRM_COLUMN, **kw):
    """The frozen analysis with `scores` as the third verifier: (detail, verdicts, data)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "table.parquet"
        pm.add_scores(table, scores, column).to_parquet(path, index=False)
        data = dt.load_table(path)
    keys = bd.answer_ids(
        answers.sort_values(dt.KEY).answer_key, data["correct"].shape
    )
    _, detail = pm.analyze(data, keys, **kw)
    return detail, pm.verdicts(detail, data), data


def alone(data, budgets):
    """Exact best-of-N accuracy (percent) of each verifier alone, among all the candidates, and
    the same for a random candidate of the finished population."""
    acc = {
        name: 100
        * bon.bon_accuracy(
            data["scores"][:, :, k], data["correct"], budgets
        ).mean(axis=0)
        for k, name in enumerate(data["names"])
    }
    keep = ~data["truncated"]
    chance = 100 * np.mean(
        [c[k].mean() for c, k in zip(data["correct"], keep) if k.any()]
    )
    return acc, chance


def rows_of(third, detail, verdicts, data):
    """The rows of one third score."""
    largest = max(int(x[2:]) for x in detail.level if str(x).startswith("N="))
    budgets = list(dict.fromkeys([min(pm.BUDGET, largest), largest]))
    rows = []
    for r in verdicts.itertuples():
        parts = [r.contrast] + ([r.below_bound] if r.below_bound else [])
        rows.append(
            {
                "quantity": f"{r.expectation} {r.readout}, {r.group}",
                "level": r.level,
                "estimate": r.estimate,
                "reward_pair": r.reward_pair,
                "diff": r.diff,
                "diff_lo": r.diff_lo,
                "diff_hi": r.diff_hi,
                "verdict": " / ".join(parts),
            }
        )
    bounds = verdicts[verdicts.below_bound != ""]
    for name, col, part in (
        ("contrasts held", "contrast", verdicts),
        ("bounds held", "below_bound", bounds),
    ):
        rows.append(
            {
                "quantity": name,
                "level": f"of {len(part)}",
                "estimate": int((part[col] == "held").sum()),
            }
        )
    # C0: the third score alone against the weaker reward model alone.
    acc, chance = alone(data, budgets)
    orm, _ = pm.members(data)
    names = data["names"]
    weaker = np.minimum(acc[names[orm[0]]], acc[names[orm[1]]])
    mine = detail[
        (detail.readout == "accuracy")
        & (detail.population == "all")
        & (detail.group == "prm")
    ].set_index("level")
    held = []
    for t, n in enumerate(budgets):
        r = mine.loc[f"N={n}"]
        held.append(bool(r.estimate >= weaker[t]))
        rows.append(
            {
                "quantity": "accuracy of the third score alone",
                "level": f"N={n}",
                "estimate": r.estimate,
                "lo": r.lo,
                "hi": r.hi,
                "reward_pair": weaker[t],
                "diff": r.estimate - weaker[t],
                "verdict": "at least the weaker reward model"
                if held[-1]
                else "below it",
            }
        )
    above = bool(mine.loc[f"N={largest}"].lo > chance)
    if all(held):
        verdict = "held"
    elif above:
        verdict = "failed: needs a reference with the same noise"
    else:
        verdict = "failed: P1 to P5 say nothing"
    rows.append(
        {
            "quantity": "C0 competence",
            "level": "N=" + " and ".join(str(n) for n in budgets),
            "estimate": float(all(held)),
            "reward_pair": chance,
            "verdict": verdict,
        }
    )
    # The three verifiers together against the reward pair.
    for readout in (
        "limit of the panel",
        "accuracy of the rank sum",
        "blocked draws",
    ):
        hit = detail[
            (detail.readout == readout)
            & (detail.population == "all")
            & (detail.level == f"N={largest}")
            & (detail.group == pm.TRIO)
        ]
        r = hit.iloc[0]
        rows.append(
            {
                "quantity": f"{readout}, three verifiers",
                "level": r.level,
                "estimate": r.estimate,
                "lo": r.lo,
                "hi": r.hi,
                "reward_pair": r.reward_pair,
                "diff": r["diff"],
                "diff_lo": r.diff_lo,
                "diff_hi": r.diff_hi,
            }
        )
    frame = pd.DataFrame(rows, columns=COLUMNS[1:])
    frame.insert(0, "third", third)
    return frame


def controls(table, answers, scores=None, column=pm.PRM_COLUMN, **kw):
    """The table of the controls, with the process model first when its scores are given, and
    the detail table of every third score."""
    thirds = {} if scores is None else {PROCESS: (scores, column)}
    # A run without a judge has the random control only.
    kinds = ("judge", "random") if JUDGE in table.columns else ("random",)
    thirds |= {
        kind: (control_scores(table, kind), pm.PRM_COLUMN) for kind in kinds
    }
    frames, details = [], {}
    for third, (frame, col) in thirds.items():
        detail, verdicts, data = run_analysis(table, answers, frame, col, **kw)
        frames.append(rows_of(third, detail, verdicts, data))
        details[third] = detail
    return pd.concat(frames, ignore_index=True), details


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run directory of the harness")
    ap.add_argument(
        "--scores", help="file of score_prm.py (none: controls only)"
    )
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the tables",
    )
    a = ap.parse_args()
    run = Path(a.run)
    table = pd.read_parquet(run / "table.parquet")
    answers = pd.read_parquet(
        run / "answers.parquet", columns=[*dt.KEY, "answer_key"]
    )
    scores = pd.read_parquet(a.scores) if a.scores else None
    frame, details = controls(table, answers, scores)
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    frame.to_csv(summary / SUMMARY, index=False, float_format="%.6g")
    for third, detail in details.items():
        if third != PROCESS:
            name = f"gpu_process_model_control_{third}_detail.csv"
            detail.to_csv(summary / name, index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    wide = frame.pivot(
        index=["quantity", "level"], columns="third", values="estimate"
    )
    print(wide[list(details)].round(2).to_string())
    print(
        frame[frame.verdict.notna()][
            ["third", "quantity", "level", "verdict"]
        ].to_string(index=False)
    )
    print(f"wrote {SUMMARY} to {summary}")


if __name__ == "__main__":
    main()
