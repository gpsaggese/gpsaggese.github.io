"""Weaver release (hazyresearch, Hugging Face) -> canonical long table.

Files: one row per problem with list columns `samples`, `answer_correct`, `extracted_answers` and
one list column per verifier (`<name>_scores` continuous, `<name>_verdicts` binary 0/1).

Facts established on 2026-10-13 (see results/data_report/weaver_enumeration.md):
  * 100 samples per problem in every file; no NaN scores.
  * Reward-model scores are released after winsorizing across all samples of a file (per verifier:
    5th/95th percentile in the 70B-generator files, ~2.5th-7th in the 8B files) and min-max scaling
    to [0, 1]. Exactly 5% of a verifier's pooled values sit at 1.0, concentrated in the 25-40% of
    problems that hold high-scoring samples (mostly correct ones). The median problem has a unique top
    score, and the top WRONG answer is tied in only 2-4% of informative problems, so wrong-answer rank
    tails are resolved up to the m/(m+1) limit set by the number m of wrong answers. Ties are shared
    (average ranks, uniform tie-breaking in best-of-N) wherever they occur.
  * 8B-generator files carry 19 reward/process models and no LM judges; 70B files carry 27 RMs plus
    8 binary judges. Judge verdicts are strictly 0/1.
  * MATH500_with_Llama_3.1_8B_Instruct_v1 duplicates MATH-500_with_Llama_3.1_8B_Instruct_v1 minus
    weaver_scores; only the latter is used. Its `internlm_scores` is a second run of InternLM2Reward7B
    (r = 0.9987): kept as the control `InternLM2Reward7B_rerun`.
  * GPQA files hold main (448) + diamond (198); the `type` column tells them apart. Eight questions
    appear in both subsets, and MMLU repeats a few questions, each time with independent generations;
    repeats are kept as separate problems (id suffix -dupN).
  * The 70B files are named Llama_3.1_70B but the paper and FUSE describe Llama 3.3 70B generations.

Usage: python -m tailcofool.data.weaver [--out data/canonical] [--raw data/raw/weaver]
"""

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

HF_FILE = "data/data-00000-of-00001.parquet"

WEAVER_FILES = [
    {
        "dataset": "math500",
        "generator": "llama-3.1-8b-instruct",
        "repo": "hazyresearch/MATH-500_with_Llama_3.1_8B_Instruct_v1",
    },
    {
        "dataset": "math500",
        "generator": "llama-3.1-70b-instruct",
        "repo": "hazyresearch/MATH500_with_Llama_3.1_70B_Instruct_v1",
    },
    {
        "dataset": "gpqa",
        "generator": "llama-3.1-8b-instruct",
        "repo": "hazyresearch/GPQA_with_Llama_3.1_8B_Instruct_v1",
    },
    {
        "dataset": "gpqa",
        "generator": "llama-3.1-70b-instruct",
        "repo": "hazyresearch/GPQA_with_Llama_3.1_70B_Instruct_v1",
    },
    {
        "dataset": "mmlu",
        "generator": "llama-3.1-8b-instruct",
        "repo": "hazyresearch/MMLU_with_Llama_3.1_8B_Instruct_v1",
    },
    {
        "dataset": "mmlu",
        "generator": "llama-3.1-70b-instruct",
        "repo": "hazyresearch/MMLU_with_Llama_3.1_70B_Instruct_v1",
    },
    {
        "dataset": "mmlu_pro",
        "generator": "llama-3.1-8b-instruct",
        "repo": "hazyresearch/MMLU-Pro_with_Llama_3.1_8B_Instruct_v1",
    },
    {
        "dataset": "mmlu_pro",
        "generator": "llama-3.1-70b-instruct",
        "repo": "hazyresearch/MMLU-Pro_with_Llama_3.1_70B_Instruct_v1",
    },
]

# Weaver column -> verifier name used after the s__ prefix (joined to data/metadata.csv on `name`).
VERIFIER_RENAME = {
    "ArmorRM_scores": "ArmoRM",
    "GRM_scores": "GRM",
    "GRMLlama32_scores": "GRMLlama32",
    "GRMGemma_scores": "GRMGemma",
    "Skyworks_scores": "Skywork",
    "SkyworksGemma_scores": "SkyworkGemma27B",
    "URM_scores": "URM",
    "QRM_scores": "QRM",
    "QRMGemma_scores": "QRMGemma27B",
    "GPM_scores": "GPM",
    "OffsetBias_scores": "OffsetBias",
    "LDLRewardGemma_scores": "LDLRewardGemma27B",
    "InternLM2Reward7B_scores": "InternLM2Reward7B",
    "internlm_scores": "InternLM2Reward7B_rerun",
    "InternLM2RewardModel_scores": "InternLM2Reward20B",
    "INFORM_scores": "INFORM70B",
    "Qwen72B_scores": "QwenMathRM72B",
    "DecisionTreeReward8B_scores": "DecisionTree8B",
    "DecisionTreeReward27B_scores": "DecisionTree27B",
    "QwenPRM_min_scores": "QwenPRM_min",
    "QwenPRM_max_scores": "QwenPRM_max",
    "QwenPRM_avg_scores": "QwenPRM_avg",
    "EurusPRMStage1_min_scores": "EurusPRM1_min",
    "EurusPRMStage1_max_scores": "EurusPRM1_max",
    "EurusPRMStage1_avg_scores": "EurusPRM1_avg",
    "EurusPRMStage2_min_scores": "EurusPRM2_min",
    "EurusPRMStage2_max_scores": "EurusPRM2_max",
    "EurusPRMStage2_avg_scores": "EurusPRM2_avg",
    "DeepSeekLlama70B_verdicts": "J_DeepSeekR1Llama70B",
    "DeepSeekQwen32B_verdicts": "J_DeepSeekR1Qwen32B",
    "Llama-3.3-70B-Instruct_verdicts": "J_Llama33_70B",
    "Meta-Llama-3.1-405B-Instruct-quantized.w8a16_verdicts": "J_Llama31_405B",
    "Mixtral-8x22B-Instruct-v0.1_verdicts": "J_Mixtral8x22B",
    "Qwen/Qwen2.5-72B-Instruct_verdicts": "J_Qwen25_72B",
    "SkyT1_verdicts": "J_SkyT1_32B",
    "WizardLM-2-8x22B_verdicts": "J_WizardLM2_8x22B",
    "weaver_scores": "weaver",
}
DERIVED = ["consensus", "length"]  # computed here from the samples
SUBSET_COLUMN = {
    "math500": "level",
    "gpqa": "type",
    "mmlu": "subject",
    "mmlu_pro": "category",
}


def problem_ids(dataset, instructions):
    """Stable ids shared by the 8B and 70B files (same row order): hash of the prompt. Repeated
    prompts (8 GPQA questions in both main and diamond, a few MMLU duplicates; all generated
    independently) get an occurrence suffix and stay separate problems."""
    seen, out = {}, []
    for s in instructions:
        h = hashlib.sha1(s.encode()).hexdigest()[:10]
        k = seen.get(h, 0)
        seen[h] = k + 1
        out.append(f"{dataset}-{h}" + (f"-dup{k}" if k else ""))
    return out


def answer_key(ans):
    """Light canonical form of an extracted answer, for agreement counting only (gold-free)."""
    if ans is None or (isinstance(ans, float) and np.isnan(ans)):
        return None
    t = str(ans).strip()
    if not t:
        return None
    t = re.sub(r"\\left|\\right|\\[,;:! ]|\s+|\\text\{\s*\}", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")
    t = re.sub(r"^\\boxed\{(.*)\}$", r"\1", t)
    return t or None


def consensus_share(extracted):
    """Share of the other samples whose extracted answer agrees; unparseable answers score 0."""
    keys = [answer_key(a) for a in extracted]
    m = len(keys)
    counts = {}
    for k in keys:
        if k is not None:
            counts[k] = counts.get(k, 0) + 1
    return np.array(
        [(counts[k] - 1) / (m - 1) if k is not None else 0.0 for k in keys]
    )


def raw_path(raw_dir, repo):
    return Path(raw_dir) / repo.split("/")[1] / HF_FILE


def download(raw_dir="data/raw/weaver"):
    from huggingface_hub import hf_hub_download

    for f in WEAVER_FILES:
        for fn in [HF_FILE, "README.md"]:
            hf_hub_download(
                repo_id=f["repo"],
                repo_type="dataset",
                filename=fn,
                local_dir=Path(raw_dir) / f["repo"].split("/")[1],
            )


def load_file(spec, raw_dir="data/raw/weaver"):
    """One Weaver file -> (scores long table, texts long table, problems table)."""
    df = pd.read_parquet(raw_path(raw_dir, spec["repo"]))
    ds, gen = spec["dataset"], spec["generator"]
    score_cols = [c for c in df.columns if c in VERIFIER_RENAME]
    unknown = [
        c
        for c in df.columns
        if (c.endswith(("_scores", "_verdicts"))) and c not in VERIFIER_RENAME
    ]
    if unknown:
        raise ValueError(
            f"unmapped verifier columns in {spec['repo']}: {unknown}"
        )
    M = df["samples"].map(len)
    if M.nunique() != 1:
        raise ValueError(
            f"ragged sample counts in {spec['repo']}: {sorted(M.unique())}"
        )
    M = int(M.iloc[0])
    subset_col = SUBSET_COLUMN[ds]
    subset = (
        df[subset_col].astype(str).values
        if subset_col in df.columns
        else np.array([""] * len(df))
    )
    pids = problem_ids(ds, df["instruction"])
    P = len(df)
    base = pd.DataFrame(
        {
            "dataset": ds,
            "generator": gen,
            "problem_id": np.repeat(pids, M),
            "problem_idx": np.repeat(np.arange(P), M),
            "sample_idx": np.tile(np.arange(M), P),
            "subset": np.repeat(subset, M),
            "correct": np.concatenate(
                [np.asarray(a, bool) for a in df["answer_correct"]]
            ),
        }
    )
    extracted = [list(e) for e in df["extracted_answers"]]
    base["answer_key"] = [answer_key(a) for e in extracted for a in e]
    scores = {}
    for c in score_cols:
        scores["s__" + VERIFIER_RENAME[c]] = np.concatenate(
            [np.asarray(x, float) for x in df[c]]
        )
    scores["s__consensus"] = np.concatenate(
        [consensus_share(e) for e in extracted]
    )
    scores["s__length"] = np.array(
        [len(s) for ss in df["samples"] for s in ss], float
    )
    table = pd.concat([base, pd.DataFrame(scores)], axis=1)
    texts = base[["dataset", "generator", "problem_id", "sample_idx"]].copy()
    texts["response"] = [s for ss in df["samples"] for s in ss]
    texts["extracted_answer"] = [a for e in extracted for a in e]
    problems = pd.DataFrame(
        {
            "dataset": ds,
            "generator": gen,
            "problem_id": pids,
            "problem_idx": np.arange(P),
            "subset": subset,
            "instruction": df["instruction"].values,
            "gold": df["answer"].astype(str).values,
        }
    )
    return table, texts, problems


def verifier_columns(table):
    return [c for c in table.columns if c.startswith("s__")]


def to_dense(table, verifiers=None):
    """Long table -> dict(S (P, M, K), correct (P, M), names, problem_ids, subset)."""
    t = table.sort_values(["problem_idx", "sample_idx"])
    cols = verifiers or verifier_columns(t)
    pid = t["problem_id"].values
    P = len(np.unique(pid))
    if (
        not P
        or t[["problem_id", "problem_idx", "sample_idx", "correct"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Missing candidate keys or correctness labels")
    M = len(t) // P
    if (
        P * M != len(t)
        or t.problem_idx.nunique() != P
        or not np.array_equal(pid, np.repeat(pd.unique(pid), M))
        or not np.array_equal(
            t.problem_idx, np.repeat(pd.unique(t.problem_idx), M)
        )
        or not np.array_equal(t.sample_idx, np.tile(np.arange(M), P))
    ):
        raise ValueError(
            "Expected one row per problem and candidate index from zero"
        )
    S = t[cols].to_numpy(float).reshape(P, M, len(cols))
    correct = t["correct"].to_numpy(bool).reshape(P, M)
    probs = t.drop_duplicates("problem_id")
    return {
        "S": S,
        "correct": correct,
        "names": [c[3:] for c in cols],
        "problem_ids": probs["problem_id"].values,
        "subset": probs["subset"].values,
        "dataset": t["dataset"].iloc[0],
        "generator": t["generator"].iloc[0],
    }


def canonical_name(spec):
    return f"weaver_{spec['dataset']}_{spec['generator'].split('-')[2]}"


def build_all(raw_dir="data/raw/weaver", out_dir="data/canonical"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    built = {}
    for spec in WEAVER_FILES:
        name = canonical_name(spec)
        table, texts, problems = load_file(spec, raw_dir)
        table.to_parquet(out / f"{name}.parquet", index=False)
        texts.to_parquet(out / f"{name}_texts.parquet", index=False)
        problems.to_parquet(out / f"{name}_problems.parquet", index=False)
        built[name] = table
        print(
            f"{name}: {table.problem_id.nunique()} problems x {table.sample_idx.max() + 1} samples, "
            f"{len(verifier_columns(table))} score columns"
        )
    return built


def load_canonical(dataset, generator_size, out_dir="data/canonical"):
    return pd.read_parquet(
        Path(out_dir) / f"weaver_{dataset}_{generator_size}.parquet"
    )


# ---------------------------------------------------------------------------- report
def auroc_within(S, correct):
    """Mean within-problem AUROC over informative problems, per verifier (K,)."""
    from ..metrics import ranks

    u = ranks.percentiles(S) * (S.shape[1] + 1)  # average ranks
    c = correct[..., None]
    n1 = c.sum(axis=1)
    n0 = (~c).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (np.where(c, u, 0).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    info = ranks.informative(correct)
    return np.nanmean(a[info], axis=0)


def file_report(table, ns=(1, 4, 10, 25)):
    from ..metrics import bon, ranks

    d = to_dense(table)
    S, C, names = d["S"], d["correct"], d["names"]
    P, M, K = S.shape
    acc = C.mean(axis=1)
    info = ranks.informative(C)
    summary = {
        "problems": P,
        "M": M,
        "first_sample_acc": C[:, 0].mean(),
        "mean_acc": acc.mean(),
        "pass_at_M": (acc > 0).mean(),
        "informative": info.mean(),
        "n_wrong_median": np.median((~C).sum(1)),
    }
    rows = []
    bon_acc = np.stack(
        [bon.bon_accuracy(S[:, :, k], C, ns).mean(axis=0) for k in range(K)]
    )
    pass_n = bon.pass_at_n(C, ns).mean(axis=0)
    au = auroc_within(S, C)
    tie = ranks.top_tie_size(S)
    nun = ranks.n_unique(S)
    for k, name in enumerate(names):
        col = S[:, :, k]
        binary = set(np.unique(col[np.isfinite(col)])) <= {0.0, 1.0}
        with np.errstate(invalid="ignore"):
            Sw = np.where(C, np.nan, col)  # wrong answers only
            top_w = np.nanmax(np.where(np.isnan(Sw), -np.inf, Sw), axis=1)
        tie_w = np.sum(Sw == top_w[:, None], axis=1)
        rows.append(
            dict(
                verifier=name,
                binary=binary,
                nan_rate=np.isnan(col).mean(),
                share_at_max=np.mean(
                    col == np.nanmax(col, axis=1, keepdims=True)
                ),
                top_tie_median=np.median(tie[:, k]),
                top_wrong_tied=np.mean(tie_w[info] > 1),
                n_unique_median=np.median(nun[:, k]),
                auroc=au[k],
                **{f"bon@{n}": bon_acc[k, i] for i, n in enumerate(ns)},
            )
        )
    rep = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    return summary, rep, dict(zip([f"pass@{n}" for n in ns], pass_n))


def write_report(built, path="results/data_report/weaver_enumeration.md"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Weaver release: enumeration and diagnostics",
        "",
        "Generated by `python -m tailcofool.data.weaver`. Scores are Weaver's released values: winsorized",
        "across all samples of a file (5%/95% for 70B files, roughly 2.5%/93% for 8B files) then min-max",
        "scaled, so 5% of each verifier's pooled values sit at exactly 1.0, concentrated in the problems with",
        "high-scoring (mostly correct) samples. `share_at_max` is the share of samples equal to their problem's",
        "maximum, `top_tie_median` the median size of the top tie group, `top_wrong_tied` the share of",
        "informative problems whose top WRONG answer is tied (what limits a wrong-answer rank tail).",
        "`bon@N` is the exact best-of-N accuracy with uniform tie-breaking; `auroc` is the mean within-problem",
        "AUROC over informative problems. `consensus` (share of other samples with the same extracted answer)",
        "and `length` (characters) are derived here; `weaver` is the released ensemble score, which does not",
        "reproduce the paper's Weaver numbers on the 70B GPQA file (constant within most problems).",
        "",
    ]
    summ = []
    presence = {}
    for name, table in built.items():
        summary, rep, passn = file_report(table)
        summ.append(
            dict(
                file=name,
                **{
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in summary.items()
                },
                **{k: round(v, 3) for k, v in passn.items()},
            )
        )
        for v in rep.verifier:
            presence.setdefault(v, set()).add(name)
        lines += [
            f"## {name}",
            "",
            rep.to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    head = [
        "## Summary per file",
        "",
        pd.DataFrame(summ).to_markdown(index=False),
        "",
        "## Verifier presence (file count out of 8)",
        "",
    ]
    files = list(built)
    pres = pd.DataFrame(
        [
            {
                "verifier": v,
                "n_files": len(s),
                **{
                    f.replace("weaver_", ""): ("x" if f in s else "")
                    for f in files
                },
            }
            for v, s in sorted(
                presence.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )
        ]
    )
    head += [pres.to_markdown(index=False), ""]
    Path(path).write_text("\n".join(lines[:13] + head + lines[13:]))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", default="data/raw/weaver")
    ap.add_argument("--out", default="data/canonical")
    ap.add_argument(
        "--download", action="store_true", help="download the Weaver files first"
    )
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    if a.download or not all(
        raw_path(a.raw, f["repo"]).exists() for f in WEAVER_FILES
    ):
        download(a.raw)
    built = build_all(a.raw, a.out)
    if not a.no_report:
        write_report(built)


if __name__ == "__main__":
    main()
