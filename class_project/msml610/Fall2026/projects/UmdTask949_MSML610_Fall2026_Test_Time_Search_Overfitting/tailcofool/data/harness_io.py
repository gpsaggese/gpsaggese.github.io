"""harness.py run directory -> canonical long table.

After `harness.py assemble`, <run>/table.parquet holds one row per (problem_id, sample_idx) with
`correct`, `has_answer`, `n_tokens`, `finish_reason`, `gen_mean_logprob` and one column per scorer
file in <run>/scores (`consensus`, `rm_<name>`, `judge_<name>`, `prm_<name>`, `exec_<name>`, ...).
This maps it to the canonical schema (Section 8 of the handoff): dataset, generator, problem_id,
problem_idx, sample_idx, subset, correct, answer_key, s__<verifier>.

Verifier names: `rm_X` -> X, `judge_X` -> J_X (continuous P(Yes) judges), `prm_X` -> X, `exec_X` -> X,
`consensus` -> consensus, `gen_mean_logprob` -> gen_logprob, `n_tokens` -> length. Rows for own-run
verifiers must be added to data/metadata.csv before the experiment scripts can use them.
"""

import json
from pathlib import Path

import pandas as pd

KEY = ["problem_id", "sample_idx"]


def load_run(run_dir, dataset=None, generator=None):
    run = Path(run_dir)
    t = pd.read_parquet(run / "table.parquet")
    if (
        t.empty
        or t.duplicated(KEY).any()
        or t[KEY + ["correct"]].isna().any().any()
    ):
        raise ValueError(
            "Expected unique, complete candidate keys and truth labels"
        )
    man = (
        json.loads((run / "manifest.json").read_text())
        if (run / "manifest.json").exists()
        else []
    )
    args = {e["stage"]: e.get("args", {}) for e in man}
    dataset = dataset or args.get("problems", {}).get("dataset", "unknown")
    generator = (
        generator
        or args.get("generate", {})
        .get("model", "unknown")
        .split("/")[-1]
        .lower()
    )
    probs = pd.read_parquet(
        run / "problems.parquet",
        columns=["problem_id", "question"]
        + (
            ["level"]
            if "level" in pd.read_parquet(run / "problems.parquet").columns
            else []
        ),
    )
    probs = probs.sort_values("problem_id").reset_index(drop=True)
    if probs.problem_id.duplicated().any() or set(t.problem_id) != set(
        probs.problem_id
    ):
        raise ValueError("Problem keys do not match the assembled table")
    pidx = {p: i for i, p in enumerate(probs.problem_id)}
    ans = (
        pd.read_parquet(run / "answers.parquet", columns=KEY + ["answer_key"])
        if (run / "answers.parquet").exists()
        else None
    )
    out = pd.DataFrame(
        {
            "dataset": dataset,
            "generator": generator,
            "problem_id": t.problem_id.values,
            "problem_idx": t.problem_id.map(pidx).values,
            "sample_idx": t.sample_idx.values,
            "subset": t.problem_id.map(
                dict(zip(probs.problem_id, probs["level"].astype(str)))
            ).values
            if "level" in probs.columns
            else "",
            "correct": t.correct.astype(bool).values,
        }
    )
    if ans is not None:
        out = out.merge(ans, on=KEY, how="left", validate="one_to_one")
    else:
        out["answer_key"] = None
    rename = {
        "gen_mean_logprob": "s__gen_logprob",
        "n_tokens": "s__length",
        "consensus": "s__consensus",
    }
    for c in t.columns:
        if c.startswith(("rm_", "prm_", "exec_")):
            rename[c] = "s__" + c.split("_", 1)[1]
        elif c.startswith("judge_"):
            rename[c] = "s__J_" + c.split("_", 1)[1]
    rename = {k: v for k, v in rename.items() if k in t}
    if len(set(rename.values())) != len(rename):
        raise ValueError("Two score names map to the same verifier")
    scores = t[list(rename)].rename(columns=rename).astype(float)
    out = pd.concat(
        [out.reset_index(drop=True), scores.reset_index(drop=True)], axis=1
    )
    return out.sort_values(["problem_idx", "sample_idx"]).reset_index(drop=True)
