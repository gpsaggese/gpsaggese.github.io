"""
Build the Hugging Face model card (README.md) for a released checkpoint.

The evaluation table comes from `results/eval/<run>/*/eval_metrics.json`;
training cost comes from the run ledger `results/runs.jsonl` (only real runs:
records with SU > 0 whose name matches this model's runs).

Import as:

import deploy.model_card as dmc
"""

import glob
import json
import os
from typing import Dict, List, Optional

SIZES = {
    "q1m": ("~1M", "128 hidden, 5 layers, 4 heads (2 KV), FFN 384", "0.5B"),
    "q10m": ("~10M", "320 hidden, 8 layers, 5 heads (1 KV), FFN 1,040", "1B"),
    "q50m": ("~50M", "576 hidden, 13 layers, 9 heads (3 KV), FFN 1,728", "2B"),
    "q125m": ("~119M", "768 hidden, 18 layers, 12 heads (4 KV), FFN 2,176", "5B"),
    "q0.5b": ("~358M", "896 hidden, 24 layers, 14 heads (2 KV), FFN 4,864 (Qwen2.5-0.5B shape)", "8B"),
    "q1.5b": ("~1.31B", "1,536 hidden, 28 layers, 12 heads (2 KV), FFN 8,960 (Qwen2.5-1.5B shape)", "12B"),
}
STAGES = {
    "pretrain": "pretrained only (base model)",
    "sft": "pretrained, then supervised fine-tuning (SFT)",
    "sft-fixes": "pretrained, then SFT with targeted fixes (ProofWriter proofs, state-tracking arithmetic)",
    "rft": "SFT, then rejection-sampling fine-tuning (RFT)",
    "grpo": ("pretrained, then SFT with targeted fixes, then rejection-sampling fine-tuning (RFT), "
             "then GRPO reinforcement learning with exact-match rewards"),
}
# Size key -> label used in results/analysis/training_cost.json.
SIZE_LABELS = {"q1m": "1M", "q10m": "10M", "q50m": "50M", "q125m": "119M", "q0.5b": "358M", "q1.5b": "1.31B"}
# Stages of the released lineage, in training order: (key in the cost file, display name).
LINEAGE = [("pretrain", "Pretraining"), ("sft_fixes", "SFT + fixes"), ("rft", "RFT"), ("grpo", "GRPO")]
LINEAGE_UPTO = {"pretrain": 1, "sft-fixes": 2, "rft": 3, "grpo": 4}
# Released model family "Logi" (for logic): size key -> (repository name, display name). The second
# part of each name is a nickname after the Straw Hat crew of the manga One Piece (a fan reference;
# the project is not affiliated with it).
FAMILY = {
    "q1m": ("logi-chopper-1M", "Logi-Chopper"),
    "q10m": ("logi-nami-10M", "Logi-Nami"),
    "q50m": ("logi-sanji-50M", "Logi-Sanji"),
    "q125m": ("logi-robin-119M", "Logi-Robin"),
    "q0.5b": ("logi-zoro-358M", "Logi-Zoro"),
    "q1.5b": ("logi-luffy-1.3B", "Logi-Luffy"),
}


def family_table(user: str, current: str = "") -> str:
    """
    Table of the six released models with their Hub ids; the current one is marked.
    """
    rows = ["| Model | Parameters | Hub id |", "|---|---|---|"]
    for size, (repo, name) in FAMILY.items():
        mark = " (this model)" if size == current else ""
        rows.append(f"| {name}{mark} | {SIZES[size][0]} | `{user}/{repo}` |")
    return "\n".join(rows)
# Eval set -> display name (in table order).
SETS = [
    ("real_gsm8k-test", "GSM8K (1,319)"),
    ("real_svamp", "SVAMP (300)"),
    ("real_math500@1024", "MATH-500 (500, 1,024 tokens)"),
    ("real_math500", "MATH-500 (500, 512 tokens)"),
    ("real_pw-depth5", "ProofWriter depth-5 (2,100)"),
    ("m1_test_id", "Synthetic arithmetic, 1-4 steps"),
    ("m1_test_extrap", "Synthetic arithmetic, 5-8 steps"),
    ("l3_test_id", "Synthetic English logic"),
]
DATA = [
    ("FineMath-4+", "HuggingFaceTB/finemath", "ODC-By 1.0"),
    ("TinyGSM", "TinyGSM/TinyGSM", "MIT"),
    ("OpenMathInstruct-2", "nvidia/OpenMathInstruct-2", "CC-BY-4.0"),
    ("MetaMathQA", "meta-math/MetaMathQA", "MIT"),
    ("Orca-Math", "microsoft/orca-math-word-problems-200k", "MIT"),
    ("GSM8K (train)", "openai/gsm8k", "MIT"),
    ("ProofWriter (train, SFT + fixes only)", "tasksource/proofwriter", "CC-BY-4.0"),
]


def load_eval(eval_run: str, root: str = "results/eval") -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for path in sorted(glob.glob(os.path.join(root, eval_run, "*", "eval_metrics.json"))):
        sub = os.path.basename(os.path.dirname(path))
        for s, m in json.load(open(path))["per_set"].items():
            out[f"{s}@1024" if sub == "math1024" else s] = m
    return out


def ledger_costs(size: str, path: str = "results/runs.jsonl") -> List[dict]:
    """
    Real training runs of this size (pretraining and fine-tuning), latest per kind/name.
    """
    if not os.path.exists(path):
        return []
    runs: Dict[tuple, dict] = {}
    for line in open(path):
        r = json.loads(line)
        if (r.get("su") or 0) <= 1 or not str(r.get("name", "")).endswith(size):
            continue
        if r.get("kind") in ("pretrain", "sft"):
            runs[(r["kind"], r["name"])] = r
    return list(runs.values())


def lineage_cost_table(size: str, stage: str, path: str = "results/analysis/training_cost.json") -> str:
    """
    Cost of the training stages that led to this checkpoint, from the scheduler's accounting.

    Returns "" when the cost file or the stage is not available (the caller falls back to the ledger).
    """
    label = SIZE_LABELS.get(size)
    if not os.path.exists(path) or stage not in LINEAGE_UPTO or label is None:
        return ""
    with open(path) as f:
        costs = json.load(f)["models"].get(label)
    if not costs:
        return ""
    rows = ["| Stage | GPU-hours (H100) | Zaratan SU |", "|---|---|---|"]
    tot_h = tot_su = 0.0
    for key, name in LINEAGE[: LINEAGE_UPTO[stage]]:
        c = costs.get(key)
        if not c:
            return ""
        rows.append(f"| {name} | {c['gpu_hours']:.1f} | {c['su']:,.0f} |")
        tot_h += c["gpu_hours"]
        tot_su += c["su"]
    rows.append(f"| **Total** | **{tot_h:.1f}** | **{tot_su:,.0f}** |")
    return "\n".join(rows)


# Open baselines evaluated with our scorer: (results/eval run, display name, parameters).
BASELINES = [
    ("base_smollm2-135m", "SmolLM2-135M", "135M"),
    ("base_smollm2-360m", "SmolLM2-360M", "360M"),
    ("base_qwen2.5-0.5b", "Qwen2.5-0.5B", "0.5B"),
    ("base_smollm2-1.7b", "SmolLM2-1.7B", "1.7B"),
    ("base_qwen2.5-1.5b", "Qwen2.5-1.5B", "1.5B"),
]
# Evaluation run of each released model (the valid 1M GRPO run is the lower-learning-rate rerun).
RELEASE_RUNS = {"q1m": "grpo2_q1m_lr2e-5", "q10m": "grpo2_q10m", "q50m": "grpo2_q50m",
                "q125m": "grpo2_q125m", "q0.5b": "grpo2_q0.5b", "q1.5b": "grpo2_q1.5b"}
_CMP_SETS = [("real_gsm8k-test", "GSM8K"), ("real_svamp", "SVAMP"), ("real_pw-depth5", "ProofWriter depth-5")]


def comparison_table(current: str = "", root: str = "results/eval") -> str:
    """
    Greedy accuracy of the released family and of the open baselines on the three real benchmarks.

    Returns "" when no baseline result is available.
    """
    rows = ["| Model | Parameters | " + " | ".join(n for _, n in _CMP_SETS) + " |", "|---|---|" + "---|" * len(_CMP_SETS)]
    found = 0
    for run, name, params in BASELINES:
        ev = load_eval(run, root)
        if not ev:
            continue
        found += 1
        rows.append(f"| {name} | {params} | " + " | ".join(_pct((ev.get(k) or {}).get("exact_match")) for k, _ in _CMP_SETS) + " |")
    if not found:
        return ""
    for size, (_, name) in FAMILY.items():
        ev = load_eval(RELEASE_RUNS[size], root)
        if not ev:
            continue
        label = f"**{name}**" + (" (this model)" if size == current else "")
        rows.append(f"| {label} | {SIZES[size][0]} | " + " | ".join(_pct((ev.get(k) or {}).get("exact_match")) for k, _ in _CMP_SETS) + " |")
    return "\n".join(rows)


def seed_spread(size: str, root: str = "results/seeds") -> str:
    """
    One sentence with the spread of the sampled GSM8K metrics over seeds ("" if not measured).
    """
    path = os.path.join(root, RELEASE_RUNS.get(size, ""), "seed_metrics.json")
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        d = json.load(f)
    g = d["sets"].get("real_gsm8k-test", {}).get("over_seeds")
    if not g:
        return ""
    n = d["n_samples"]
    parts = [f"{k} {100 * g[k]['mean']:.1f} ± {100 * g[k]['std']:.1f}" for k in ("pass@1", f"majority@{n}", f"pass@{n}") if k in g]
    return (f"Sampled metrics vary little with the random seed: on GSM8K over {len(d['seeds'])} seeds, "
            + ", ".join(parts) + " (mean ± standard deviation).")


# Confidence-interval file: benchmark key -> display name; stage key -> display name.
_CI_SETS = [("GSM8K", "GSM8K"), ("SVAMP", "SVAMP"), ("MATH-500", "MATH-500"), ("ProofWriter-d5", "ProofWriter depth-5")]
_CI_STAGES = [("pretrained", "Pretrained"), ("sft_fixes", "SFT + fixes"), ("rft", "RFT"), ("grpo", "GRPO (released)")]
_CI_DIFFS = [("sft_fixes-pretrained", "SFT + fixes vs pretrained"), ("rft-sft_fixes", "RFT vs SFT + fixes"),
             ("grpo-rft", "GRPO vs RFT")]
_CI_PATH = "results/analysis/confidence.json"


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def stage_table(size: str, path: str = _CI_PATH) -> str:
    """
    Greedy accuracy with its 95% interval after each training stage of this size ("" if not measured).
    """
    acc = _load_json(path).get("accuracy", {})
    label = SIZE_LABELS.get(size)
    rows = ["| Benchmark | " + " | ".join(n for _, n in _CI_STAGES) + " |", "|---|" + "---|" * len(_CI_STAGES)]
    for key, name in _CI_SETS:
        stages = acc.get(key, {}).get(label)
        if not stages:
            continue
        cells = []
        for st, _ in _CI_STAGES:
            c = stages.get(st)
            cells.append("–" if not c else f"{c['acc']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows) if len(rows) > 2 else ""


def stage_changes(size: str, path: str = _CI_PATH) -> str:
    """
    One sentence listing the stage-to-stage changes of this size whose 95% interval excludes zero.
    """
    diffs = _load_json(path).get("paired_difference", {})
    label = SIZE_LABELS.get(size)
    parts = []
    seen = False
    for key, name in _CI_SETS:
        for dk, dname in _CI_DIFFS:
            d = diffs.get(key, {}).get(label, {}).get(dk)
            if not d:
                continue
            seen = True
            if d.get("significant"):
                parts.append(f"{name}, {dname}: {d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]")
    if not seen:
        return ""
    if not parts:
        return "For this model no change between consecutive stages is larger than the noise."
    return ("Changes between consecutive stages that are larger than the noise for this model (points, paired "
            "over the same problems, 95% interval): " + "; ".join(parts) + ". Every other step is within noise.")


def matched_compute_table(path: str = _CI_PATH) -> str:
    """
    GRPO against supervised training with the same GPU time (the sizes where the control was run).
    """
    d = _load_json(path)
    acc, diffs = d.get("accuracy", {}), d.get("paired_difference", {})
    rows = ["| Model | Benchmark | RFT (start) | Supervised control | GRPO | GRPO minus control |", "|---|---|---|---|---|---|"]
    for size, (_, name) in FAMILY.items():
        label = SIZE_LABELS[size]
        for key, bench in _CI_SETS:
            a = acc.get(key, {}).get(label, {})
            diff = diffs.get(key, {}).get(label, {}).get("grpo-e11")
            if "e11" not in a or not diff:
                continue
            rows.append(f"| {name} | {bench} | {a['rft']['acc']:.1f} | {a['e11']['acc']:.1f} | {a['grpo']['acc']:.1f} | "
                        f"{diff['diff']:+.1f} [{diff['lo']:+.1f}, {diff['hi']:+.1f}] |")
    return "\n".join(rows) if len(rows) > 2 else ""


def depth_table(current: str = "", root: str = "results/eval", eval_dir: str = "data/processed/corpus_v2/eval") -> str:
    """
    ProofWriter accuracy of the released models by proof depth ("" without the prediction files).
    """
    rec_path = os.path.join(eval_dir, "real_pw-depth5.jsonl")
    if not os.path.exists(rec_path):
        return ""
    with open(rec_path) as f:
        depth = {r["prompt"]: r.get("qdep") for r in map(json.loads, f)}
    depths = sorted({d for d in depth.values() if d is not None})
    rows = ["| Model | " + " | ".join(f"Depth {d}" for d in depths) + " |", "|---|" + "---|" * len(depths)]
    for size, (_, name) in FAMILY.items():
        pred = os.path.join(root, RELEASE_RUNS[size], "pw-depth5", "pred_real_pw-depth5.jsonl")
        if not os.path.exists(pred):
            continue
        tally = {d: [0, 0] for d in depths}
        with open(pred) as f:
            for p in map(json.loads, f):
                d = depth.get(p["prompt"])
                if d is not None:
                    tally[d][0] += int(p["correct"])
                    tally[d][1] += 1
        if not all(t for _, t in tally.values()):
            continue
        label = f"**{name}** (this model)" if size == current else name
        rows.append(f"| {label} | " + " | ".join(f"{100 * c / t:.0f}" for c, t in tally.values()) + " |")
    return "\n".join(rows) if len(rows) > 2 else ""


_FINDINGS = """### Findings across the six sizes

The six models share one recipe, so the same experiments answer questions about all of them. Numbers are
greedy accuracy (%).

- **Real math data is what makes the model work.** A first version of this project, trained only on
  generated problems (125M parameters), scores 0.6 on GSM8K and 1.7 on SVAMP. The 119M model pretrained on
  open math data scores 36.5 and 45.3, and also handles longer generated arithmetic better (5–8 steps:
  4.2 vs 22.2).
- **Size.** After pretraining alone, GSM8K goes 2.1 / 13.4 / 26.8 / 36.5 / 43.0 / 47.5 from 1M to 1.31B.
  Two-step arithmetic reaches 95% and three-step 87% at about 50M parameters.
- **Fixes aimed at observed failures.** Reading the wrong answers of the early models showed two
  failures: on ProofWriter they answered "unknown" most of the time, and in long arithmetic they lost
  track of the remaining expression (a bookkeeping error, not a calculation error). Compared with plain
  fine-tuning, adding worked ProofWriter proofs and arithmetic solutions that rewrite the remaining
  expression after each step moved the 119M model from 8.1 to 60.4 on ProofWriter depth-5 and from 16.6
  to 58.8 on 5–8-step arithmetic, with GSM8K unchanged within noise.
- **Supervised fine-tuning does not raise GSM8K.** Neither SFT nor rejection-sampling fine-tuning (training
  on the model's own correct samples) raised GSM8K at any size: every change is within noise except a
  2.4-point drop after SFT at 10M. Our reading is that the pretraining data already covers this kind of
  problem.
- **GRPO is the only stage after pretraining that raised GSM8K at every size**, clearly at 10M (+4.8) and
  119M (+3.0) and within noise at the other sizes; the gain shrinks as the model grows. It has a cost:
  5–8-step arithmetic dropped 5 to 7 points at 10M, 50M and 119M.
- **Easy-to-hard ordering of the pretraining data did not help** (GSM8K 11.3 vs 13.4 at 10M, 25.5 vs 26.8
  at 50M).
- **Logic practice does not transfer to arithmetic.** Models pretrained without the logic problems are
  slightly better at math (GSM8K 14.0 vs 13.4 at 10M, 28.7 vs 26.8 at 50M; close to the noise level) and
  cannot answer logic questions at all.
- **Typical wrong answers.** An irrelevant number in a word problem misleads almost every model, and a
  logic question using words outside ProofWriter's vocabulary gets its rule rewritten with familiar words."""


def analysis_section(size: str, stage: str) -> str:
    """
    The "Analysis" part of the card: what each stage added to this model, and the family-wide findings.
    """
    out = ["## Analysis", ""]
    table = stage_table(size) if stage == "grpo" else ""
    if table:
        out += ["### What each training stage added to this model", "",
                "Greedy accuracy (%) with a 95% bootstrap interval over the test problems, after each stage of "
                "this model's training.", "", table, "", stage_changes(size), ""]
    out += [_FINDINGS, ""]
    control = matched_compute_table()
    if control:
        out += ["### Reinforcement learning against supervised training at the same compute", "",
                "To check that the GRPO gain is not just extra training, a control model was trained from the "
                "same starting point (RFT) on the same problems with ordinary supervised learning on the "
                "datasets' solutions, for about 20% more GPU time than GRPO. Greedy accuracy (%):", "",
                control, "",
                "GRPO is clearly ahead on GSM8K, SVAMP and ProofWriter. The control ended below its own "
                "starting point (about 21 passes over 25k problems overfit), so the fair summary has two "
                "parts: GRPO beats supervised training at matched compute by a wide margin, and it beats its "
                "starting point by the smaller amounts shown in the stage table.", ""]
    depths = depth_table(size)
    if depths:
        out += ["### ProofWriter by proof depth", "",
                "Greedy accuracy (%) of the released models on 350 questions per proof depth.", "", depths, "",
                "Accuracy falls as the proof gets longer, and a bigger model does not fix the deepest questions.",
                ""]
    return "\n".join(out)


def _pct(v: Optional[float]) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def eval_table(ev: Dict[str, Dict[str, float]]) -> str:
    rows = ["| Benchmark | Greedy | Majority@8 | Pass@8 |", "|---|---|---|---|"]
    shown = set()
    for key, name in SETS:
        m = ev.get(key)
        if not m:
            continue
        if key == "real_math500" and "real_math500@1024" in shown:
            continue
        shown.add(key)
        rows.append(f"| {name} | {_pct(m.get('exact_match'))} | {_pct(m.get('majority@8'))} | "
                    f"{_pct(m.get('pass@8'))} |")
    return "\n".join(rows) if len(rows) > 2 else "_Evaluation results not available yet._"


def cost_table(runs: List[dict]) -> str:
    if not runs:
        return "_Training cost not recorded._"
    rows = ["| Stage | GPU | GPU-hours | Zaratan SU |", "|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: r.get("slurm_start_time", "")):
        rows.append(f"| {r['kind']} ({r['name']}) | {r.get('gpu', '?')} x {r.get('world', 1)} | "
                    f"{r.get('gpu_hours', 0):.1f} | {r.get('su', 0):,.0f} |")
    return "\n".join(rows)


def build_card(*, size: str, stage: str, eval_run: str, license_id: str, repo_id: str,
               model_dir: str = "", family: bool = False) -> str:
    """
    :param family: use the family display name as the title and list the sibling models
    """
    params, shape, tokens = SIZES[size]
    title = repo_id
    family_section = ""
    cmp_table = comparison_table(size)
    comparison = "" if not cmp_table else f"""
## Comparison with open models

Greedy accuracy (%), all measured with this project's scorer. The open models were given a few
worked examples in our answer format (8 for math, 6 for logic); ours are used as trained.

{cmp_table}

ProofWriter favors our models: they were fine-tuned on its training split, the open models only saw
the 6 examples.
"""
    spread = seed_spread(size)
    if family:
        title = f"{FAMILY[size][1]} ({params} parameters)"
        user = repo_id.split("/")[0]
        family_section = f"""
## Model family

The Logi models (for *logic*) are the same recipe at six sizes. The second part of each name is a
nickname after the Straw Hat crew of *One Piece*, smallest to largest (a fan reference, not
affiliated with the series):

{family_table(user, size)}
"""
    ev = load_eval(eval_run) if eval_run else {}
    costs = lineage_cost_table(size, stage) or cost_table(ledger_costs(size))
    datasets = "\n".join(f"- {hf}" for _, hf, _ in DATA)
    data_rows = "\n".join(f"| {n} | `{hf}` | {lic} |" for n, hf, lic in DATA)
    return f"""---
license: {license_id}
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- math
- reasoning
- small-language-model
- from-scratch
datasets:
{datasets}
---

# {title}

A **{params}-parameter** decoder-only language model for **math word problems and
logical reasoning**, trained **from scratch** for the MSML610 (Advanced Machine
Learning, University of Maryland, Fall 2026) class project "Small Language Models
for Math and Logic". This checkpoint is **{STAGES.get(stage, stage)}**.

- Architecture: Qwen2-style (RMSNorm, RoPE, SwiGLU, grouped-query attention, QKV
  bias, tied embeddings); {shape}
- Context: 2,048 tokens. Tokenizer: 32k BPE with single-digit numbers.
- Pretraining: {tokens} tokens, ~90% open math data + ~10% synthetic
  step-by-step arithmetic and logic problems.

## How to use

The model expects this exact prompt format and writes a worked solution that ends
with `#### <answer>`:

```python
import transformers

tok = transformers.AutoTokenizer.from_pretrained("{repo_id}")
model = transformers.AutoModelForCausalLM.from_pretrained("{repo_id}")
prompt = "Problem: A baker makes 24 muffins and sells 3/4 of them. How many are left?\\nSolution:\\n"
ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
print(text)                                   # steps, then "#### 6"
print(text.rsplit("####", 1)[-1].strip())    # final answer
```

Logic questions use `Premises: <facts and rules>\\nQuestion: <statement>?\\nSolution:\\n`
and are answered `#### yes`, `#### no` or `#### unknown`.

Requires `transformers >= 5.0`.

## Evaluation (accuracy, %)

Greedy decoding; Majority@8 and Pass@8 use 8 samples at temperature 0.7.

{eval_table(ev)}

{spread}
{comparison}
{analysis_section(size, stage)}
## Training cost

Trained on the University of Maryland Zaratan cluster (NVIDIA H100 80GB).

{costs}

Training runs only (evaluations and discarded runs are not included).

## Training data

All training data was 13-gram decontaminated against every evaluation set.

| Dataset | Hub id | License |
|---|---|---|
{data_rows}
| Synthetic arithmetic / logic | generated by the project (z3-checked logic labels) | — |

## Limitations

- Math and logic only; not a chat or general-purpose model.
- Weak on problems longer than those seen in training (e.g. 5–8-step arithmetic),
  and on competition-level math (MATH-500).
- Easily misled by irrelevant numbers in a word problem.
- English logic was learned from ProofWriter: with words outside that vocabulary the
  model may misquote the rules and answer `unknown`.
- Answers can be confidently wrong; check the steps.
- English only; 2,048-token context.
{family_section}
## Authors

Gokulakannan Sakthivel and Basil Varghese (University of Maryland).
"""
