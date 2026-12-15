"""
Build the Hugging Face model card (README.md) for a released checkpoint.

A card describes its own model only: an overview of the architecture (read from
the checkpoint's `config.json`), how to use it, its evaluation results
(`results/eval/<run>/*/eval_metrics.json`, the seed spread in `results/seeds/`)
and a comparison with open models of similar size, plus training data and
limitations.

Import as:

import deploy.model_card as dmc
"""

import glob
import json
import os
from typing import Any, Dict, Optional

# Size key -> (parameter label, non-embedding parameters, pretraining tokens).
SIZES = {
    "q1m": ("~1M", 985_728, "0.5B"),
    "q10m": ("~10M", 9_962_304, "1B"),
    "q50m": ("~50M", 50_347_392, "2B"),
    "q125m": ("~119M", 118_606_080, "5B"),
    "q0.5b": ("~358M", 357_898_112, "8B"),
    "q1.5b": ("~1.31B", 1_310_340_608, "12B"),
}
# Shape notes for the two sizes that copy an existing layer stack.
SHAPE_NOTES = {"q0.5b": "same layer stack as Qwen2.5-0.5B", "q1.5b": "same layer stack as Qwen2.5-1.5B"}
STAGES = {
    "pretrain": "pretraining only (base model)",
    "sft": "pretraining, supervised fine-tuning (SFT)",
    "sft-fixes": "pretraining, SFT with targeted fixes (ProofWriter proofs, state-tracking arithmetic)",
    "rft": "pretraining, SFT with targeted fixes, rejection-sampling fine-tuning (RFT)",
    "grpo": ("pretraining, SFT with targeted fixes, rejection-sampling fine-tuning (RFT), "
             "GRPO reinforcement learning with an exact-match reward"),
}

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


def count_params(cfg: Dict[str, Any]) -> Dict[str, int]:
    """
    Parameter counts of a Qwen2-style model from its `config.json`.

    Per layer: Q / K / V projections with bias, output projection without bias,
    a SwiGLU MLP (three matrices) and two RMSNorm weights; plus a final norm.
    The word embedding is tied to the output layer, so it is counted once.

    :return: `non_embedding`, `embedding` and `total` parameter counts
    """
    h, ffn, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"] * head_dim
    per_layer = (h * h + h) + 2 * (h * kv + kv) + h * h + 3 * h * ffn + 2 * h
    non_emb = layers * per_layer + h
    emb = cfg["vocab_size"] * h * (1 if cfg.get("tie_word_embeddings", True) else 2)
    return {"non_embedding": non_emb, "embedding": emb, "total": non_emb + emb}


def _millions(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def overview_section(size: str, stage: str, model_dir: str) -> str:
    """
    The "Model Overview" list: model type, training stages and the architecture from `config.json`.

    :param model_dir: release folder with `config.json`; without it only the
        size-level facts are listed
    """
    label, non_emb, tokens = SIZES[size]
    cfg_path = os.path.join(model_dir, "config.json") if model_dir else ""
    lines = ["- **Type:** causal (decoder-only) language model, trained from scratch",
             f"- **Training stages:** {STAGES.get(stage, stage)}",
             "- **Domain:** grade-school math word problems, arithmetic, and deductive logic in English"]
    if cfg_path and os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        n = count_params(cfg)
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        note = f" ({SHAPE_NOTES[size]})" if size in SHAPE_NOTES else ""
        lines += [
            "- **Architecture:** Transformer decoder (Qwen2 style) with rotary position embeddings (RoPE), "
            "SwiGLU feed-forward layers, RMSNorm, attention QKV bias and tied input / output embeddings",
            f"- **Number of parameters:** {_millions(n['total'])} in total, "
            f"{_millions(n['non_embedding'])} non-embedding",
            f"- **Number of layers:** {cfg['num_hidden_layers']}{note}",
            f"- **Hidden size:** {cfg['hidden_size']:,}; feed-forward size {cfg['intermediate_size']:,}",
            f"- **Attention heads (GQA):** {cfg['num_attention_heads']} for Q and "
            f"{cfg['num_key_value_heads']} for KV, head dimension {head_dim}",
            f"- **Vocabulary:** {cfg['vocab_size']:,} tokens (byte-level BPE, one token per digit, "
            "reserved logic symbols)",
            f"- **Context length:** {cfg['max_position_embeddings']:,} tokens",
            f"- **Weights:** {cfg.get('dtype') or cfg.get('torch_dtype') or 'float32'}",
        ]
    else:
        lines.append(f"- **Number of parameters:** {_millions(non_emb)} non-embedding")
    lines.append(f"- **Pretraining data:** {tokens} tokens, about 90% open math text and problems and 10% "
                 "generated step-by-step arithmetic and logic problems")
    return "\n".join(lines)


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


def comparison_table(current: str, root: str = "results/eval") -> str:
    """
    Greedy accuracy of this model next to the open baselines on the three real benchmarks.

    Only `current` is listed among our models: a card describes its own model.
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
    ev = load_eval(RELEASE_RUNS[current], root)
    if ev:
        name = FAMILY[current][1]
        rows.append(f"| **{name}** (this model) | {SIZES[current][0]} | "
                    + " | ".join(_pct((ev.get(k) or {}).get("exact_match")) for k, _ in _CMP_SETS) + " |")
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


def depth_table(current: str, root: str = "results/eval", eval_dir: str = "data/processed/corpus_v2/eval") -> str:
    """
    This model's ProofWriter accuracy by proof depth ("" without the prediction files).
    """
    rec_path = os.path.join(eval_dir, "real_pw-depth5.jsonl")
    if not os.path.exists(rec_path):
        return ""
    with open(rec_path) as f:
        depth = {r["prompt"]: r.get("qdep") for r in map(json.loads, f)}
    depths = sorted({d for d in depth.values() if d is not None})
    rows = ["| " + " | ".join(f"Depth {d}" for d in depths) + " |", "|" + "---|" * len(depths)]
    pred = os.path.join(root, RELEASE_RUNS[current], "pw-depth5", "pred_real_pw-depth5.jsonl")
    if not os.path.exists(pred):
        return ""
    tally = {d: [0, 0] for d in depths}
    with open(pred) as f:
        for p in map(json.loads, f):
            d = depth.get(p["prompt"])
            if d is not None:
                tally[d][0] += int(p["correct"])
                tally[d][1] += 1
    if not all(t for _, t in tally.values()):
        return ""
    rows.append("| " + " | ".join(f"{100 * c / t:.0f}" for c, t in tally.values()) + " |")
    return "\n".join(rows) if len(rows) > 2 else ""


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


def build_card(*, size: str, stage: str, eval_run: str, license_id: str, repo_id: str,
               model_dir: str = "", family: bool = False) -> str:
    """
    Build the model card of one released checkpoint.

    :param model_dir: release folder; its `config.json` fills the overview
    :param family: use the family display name (e.g. "Logi-Robin") as the title
    """
    label = SIZES[size][0]
    title = f"{FAMILY[size][1]} ({label} parameters)" if family else repo_id
    name_note = ""
    if family:
        name_note = (f"\n*{FAMILY[size][1]}*: \"Logi\" stands for logic; the second part is a nickname "
                     "after a character of *One Piece* (a fan reference, not affiliated with the series).\n")
    ev = load_eval(eval_run) if eval_run else {}
    spread = seed_spread(size)
    depths = depth_table(size) if eval_run else ""
    depth_part = "" if not depths else f"""
**ProofWriter by proof depth** (greedy accuracy, %, 350 questions per depth):

{depths}
"""
    cmp_table = comparison_table(size)
    comparison = "" if not cmp_table else f"""
## Comparison with Open Models

Greedy accuracy (%), all measured with this project's scorer. The open models were given a few
worked examples in our answer format (8 for math, 6 for logic); this model is used as trained.

{cmp_table}

ProofWriter favors this model: it was fine-tuned on ProofWriter's training split, while the open
models only saw the 6 examples.
"""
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

A {label}-parameter language model for **math word problems and logical reasoning**, trained
**from scratch** for the MSML610 (Advanced Machine Learning, University of Maryland, Fall 2026)
class project "Small Language Models for Math and Logic". It writes a worked, step-by-step solution
and ends it with the final answer.
{name_note}
## Model Overview

{overview_section(size, stage, model_dir)}

## How to Use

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

## Evaluation

Greedy decoding unless noted; Majority@8 and Pass@8 use 8 samples at temperature 0.7. All
test sets are held out: every training source was 13-gram decontaminated against them.

{eval_table(ev)}

{spread}
{depth_part}{comparison}
## Training Data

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

## Authors

Gokulakannan Sakthivel and Basil Varghese (University of Maryland).
"""
