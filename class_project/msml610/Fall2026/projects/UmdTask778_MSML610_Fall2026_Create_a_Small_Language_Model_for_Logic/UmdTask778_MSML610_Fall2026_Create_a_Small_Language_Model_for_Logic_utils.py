"""
Helpers for the project notebooks: small demos of each component and the
loading / plotting of the committed results.

- `UmdTask778_..._API.ipynb` uses the "Components" functions: data generators,
  the solution format, step checking, the tokenizer, model sizes, pass@k and a
  tiny CPU training run.
- `UmdTask778_..._example.ipynb` uses the "Results" functions: it reads the
  evaluation summaries in `results/` (committed, so no GPU or checkpoint is
  needed) and plots accuracy by size and stage, cost, generalization and the
  comparison with open models. If a trained checkpoint is available it also
  solves problems with it.

Notebooks call these functions instead of writing logic inline, so the
notebooks stay short and the logic is unit tested
(`test/test_notebook_utils.py`).

Import as:

import UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils as ut
"""

import glob
import json
import logging
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

import logic_slm_format as lsform
import logic_slm_scorers as lssco

_LOG = logging.getLogger(__name__)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIGURES_DIR = os.path.join(PROJECT_DIR, "reports", "figures")


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Route this module's log messages to the notebook logger.
    """
    import helpers.hnotebook as hnotebo

    global _LOG
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Components: data and format
# #############################################################################

# Generator name -> (module, default keyword arguments, short description).
GENERATORS: Dict[str, Tuple[str, Dict[str, Any], str]] = {
    "M1": ("logic_slm_math_m1", {"n_ops_range": (2, 3)},
           "arithmetic expressions, one operation per step"),
    "M1-state": ("logic_slm_math_m1", {"n_ops_range": (3, 3), "state_steps": True},
                 "M1 with state-tracking steps (fix C: each step rewrites the rest)"),
    "M2": ("logic_slm_math_m2", {"n_steps_range": (2, 3)},
           "symbolic math: linear equations, functions, comparisons"),
    "M3": ("logic_slm_math_m3", {"n_steps_range": (2, 3)},
           "word problems from a computation graph"),
    "L1": ("logic_slm_logic", {"level": "L1", "depth_range": (2, 2)},
           "propositional logic, forward chaining"),
    "L2": ("logic_slm_logic", {"level": "L2", "depth_range": (2, 2)},
           "first-order fragment (forall rules over constants)"),
    "L3": ("logic_slm_logic", {"level": "L3", "depth_range": (2, 2)},
           "L1 / L2 rendered in English templates"),
}


def generate_examples(name: str, n: int = 3, seed: int = 0, **kwargs: Any) -> List[lsform.Example]:
    """
    Generate `n` examples from one of the synthetic generators.

    :param name: key of `GENERATORS` (e.g. "M1", "L3")
    :param n: number of examples
    :param seed: random seed (same seed, same examples)
    :param kwargs: overrides of the generator's keyword arguments
    :return: examples with problem, steps and answer
    """
    import importlib

    module, defaults, _ = GENERATORS[name]
    gen = importlib.import_module(module)
    return list(gen.generate_dataset(n, seed, **{**defaults, **kwargs}))


def generators_table() -> pd.DataFrame:
    """
    Describe the synthetic generators (name, module, what they produce).
    """
    rows = [{"generator": k, "module": m, "content": d} for k, (m, _, d) in GENERATORS.items()]
    return pd.DataFrame(rows).set_index("generator")


def check_steps(text: str, task: str, symbolic: bool = True) -> pd.DataFrame:
    """
    Check every solution step of a (model or gold) solution.

    - Math steps `a op b = c` are recomputed exactly (fractions allowed).
    - Logic steps `premises => conclusion` are checked with the z3 solver.
    - `None` means the step is not in a checkable form (e.g. free text).

    :param text: solution text with steps and an optional `#### answer` line
    :param task: "math" or "logic"
    :param symbolic: logic only; True for L1 / L2 problems
    :return: one row per step with its validity
    """
    steps = lsform.parse_steps(text)
    if task == "math":
        valid = [lssco.check_math_step(s) for s in steps]
    else:
        import logic_slm_logic as lslog

        valid = [lslog.check_logic_step(s) for s in steps]
    return pd.DataFrame({"step": steps, "valid": valid})


# #############################################################################
# Components: tokenizer and model sizes
# #############################################################################


def train_demo_tokenizer(texts: Iterable[str], vocab_size: int = 400):
    """
    Train a small tokenizer with the project's rules (single digits, reserved symbols).
    """
    import logic_slm_tokenizer as lstok

    return lstok.build_tokenizer(texts, vocab_size)


def tokenize(tok, text: str) -> pd.DataFrame:
    """
    Show how a text is split into tokens.

    :return: one row per token with its id and text
    """
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    return pd.DataFrame({"id": ids, "token": pieces})


# Plan-v2 sizes in model-name order, with the label used in the results.
SIZE_LABELS: Dict[str, str] = {
    "q1m": "1M", "q10m": "10M", "q50m": "50M", "q125m": "119M", "q0.5b": "358M", "q1.5b": "1.31B",
}


def model_sizes_table(vocab_size: int = 32_763) -> pd.DataFrame:
    """
    Architecture and parameter counts of the six model sizes.

    The models are built on the `meta` device (shapes only, no memory), so the
    1.3B model is counted instantly on any laptop.

    :param vocab_size: tokenizer size (32,763: `vocab_size` of the released
        model configs)
    :return: one row per size
    """
    import torch

    import logic_slm_model as lsmod

    rows = []
    for size, label in SIZE_LABELS.items():
        cfg = lsmod.make_config(size, vocab_size, eos_token_id=0, pad_token_id=1,
                                max_position_embeddings=2048)
        with torch.device("meta"):
            model = lsmod.make_model(cfg)
        n = lsmod.count_params(model)
        rows.append({
            "size": label, "name": size, "layers": cfg.num_hidden_layers,
            "hidden": cfg.hidden_size, "query heads": cfg.num_attention_heads,
            "kv heads": cfg.num_key_value_heads, "ffn": cfg.intermediate_size,
            "non-embedding params (M)": round(n["non_embedding"] / 1e6, 1),
            "total params (M)": round(n["total"] / 1e6, 1),
        })
    return pd.DataFrame(rows).set_index("size")


def pass_at_k_table(n: int, correct: Iterable[int], ks: Iterable[int]) -> pd.DataFrame:
    """
    Unbiased pass@k (Chen et al. 2021) for problems with `c` correct out of `n` samples.

    :return: rows = number correct, columns = pass@k
    """
    ks = list(ks)
    rows = {c: {f"pass@{k}": lssco.pass_at_k(n, c, k) for k in ks if k <= n} for c in correct}
    return pd.DataFrame(rows).T.rename_axis(f"correct of {n}")


# #############################################################################
# Components: tiny training run on CPU
# #############################################################################


TINY_MIXTURE = {
    "m1": {"module": "logic_slm_math_m1", "share": 1.0, "train": {"n_ops_range": [1, 2]},
           "eval": {"test_id": {"n_ops_range": [1, 2]}}},
    "l1": {"module": "logic_slm_logic", "share": 1.0,
           "train": {"level": "L1", "depth_range": [1, 2]},
           "eval": {"test_id": {"level": "L1", "depth_range": [1, 2]}}},
}


def train_tiny_model(out: str, *, pretrain_tokens: int = 65_536, sft_examples: int = 256) -> Dict[str, Any]:
    """
    Build a small corpus, pretrain a 2-layer model and fine-tune it, on CPU.

    Same scripts and code path as the real runs, with tiny settings, so it
    takes well under a minute. The model is too small to solve problems; the
    point is to see each stage's inputs and outputs.

    :param out: output directory
    :return: paths and the metrics returned by pretraining and SFT
    """
    import build_corpus
    import pretrain
    import sft

    os.makedirs(out, exist_ok=True)
    mix = os.path.join(out, "mixture.json")
    with open(mix, "w") as f:
        json.dump(TINY_MIXTURE, f)
    corpus = os.path.join(out, "corpus")
    no_real = os.path.join(out, "no_real_data")
    ledger = os.path.join(out, "runs.jsonl")
    build_corpus.main(["--out", corpus, "--mixture", mix, "--n-eval", "20", "--n-val", "20",
                       "--vocab-size", "400", "--tok-sample", "1000", "--workers", "1"])
    pre = os.path.join(out, "pretrain")
    pre_metrics = pretrain.main([
        "--size", "qtiny", "--corpus", corpus, "--out", pre, "--tokens", str(pretrain_tokens),
        "--batch-tokens", "4096", "--micro-batch", "8", "--seq-len", "256", "--log-every", "4",
        "--val-every", "8", "--val-blocks", "4", "--data-workers", "0", "--ledger", ledger])
    sft_dir = os.path.join(out, "sft")
    sft_metrics = sft.main([
        "--init", os.path.join(pre, "final"), "--corpus", corpus, "--out", sft_dir,
        "--n-examples", str(sft_examples), "--epochs", "1", "--batch-size", "32",
        "--micro-batch", "16", "--val-per-gen", "4", "--n-samples", "2", "--ks", "1", "2",
        "--select-k", "2", "--eval-limit", "4", "--max-new-tokens", "24", "--max-len", "256",
        "--real-scale", "0",
        "--real-eval-dir", no_real, "--raw-dir", no_real, "--ledger", ledger])
    return {"corpus": corpus, "pretrained": os.path.join(pre, "final"),
            "sft": os.path.join(sft_dir, "best"), "pretrain_metrics": pre_metrics,
            "sft_metrics": sft_metrics}


def load_model(path: str):
    """
    Load a saved model and its tokenizer on CPU (float32).
    """
    import torch
    import transformers

    import logic_slm_tokenizer as lstok

    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    return model, lstok.load_tokenizer(path)


def solve(model, tok, prompt: str, max_new_tokens: int = 256) -> str:
    """
    Greedy completion of a prompt that ends with `Solution:\\n`.

    :return: the generated solution text (steps and `#### answer`)
    """
    import torch

    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def math_prompt(question: str) -> str:
    """
    Wrap a question in the model's prompt format.
    """
    return lsform.render_prompt(lsform.Example(task="math", problem=question.strip(), steps=[],
                                               answer="0"))


def find_checkpoint(size: str = "q0.5b") -> Optional[str]:
    """
    Find a trained GRPO checkpoint of `size`, if one is on this machine.

    Looks at `$LOGIC_SLM_MODEL` first, then `models/grpo2_<size>/final`. The
    checkpoints are not in git; the six GRPO models are public on Hugging Face
    (huggingface.co/ShigaGo9) and can be downloaded into that folder, e.g.
    `hf download ShigaGo9/logi-zoro-358M --local-dir models/grpo2_q0.5b/final`.
    Returns None when no checkpoint is on this machine.
    """
    env = os.environ.get("LOGIC_SLM_MODEL", "")
    candidates = [env] if env else []
    run = "grpo2_q1m_lr2e-5" if size == "q1m" else f"grpo2_{size}"
    candidates.append(os.path.join(PROJECT_DIR, "models", run, "final"))
    for c in candidates:
        if c and os.path.exists(os.path.join(c, "config.json")):
            return c
    return None


# #############################################################################
# Results: evaluation summaries
# #############################################################################

# Run-name prefix -> stage label, in pipeline order.
STAGE_PREFIXES: List[Tuple[str, str]] = [
    ("pt2_", "pretrained"), ("sft2_", "sft"), ("sftfix_", "sft_fixes"), ("rft_", "rft"),
    ("grpo2_", "grpo"), ("e11_", "e11_control"), ("v1_", "v1_synthetic_only"),
    ("base_", "open_model"),
]
STAGE_ORDER = ["pretrained", "sft", "sft_fixes", "rft", "grpo"]
# Eval-set name -> readable label.
SET_LABELS: Dict[str, str] = {
    "real_gsm8k-test": "GSM8K", "real_svamp": "SVAMP", "real_math500@1024": "MATH-500",
    "real_math500": "MATH-500 (512 tokens)", "real_pw-depth5": "ProofWriter d5",
}
# MATH-500 is evaluated twice for most runs: with 512 new tokens (part `real/`)
# and with 1,024 (part `math1024/`, the reported number). The 1,024-token
# result gets its own set name, as in `deploy/model_card.py`.
MATH1024_PART = "math1024"


def parse_run_name(run: str) -> Dict[str, str]:
    """
    Split a results folder name into stage, size and variant.

    - `grpo2_q0.5b` -> stage grpo, size 358M
    - `pt2_q10m_cur` -> stage pretrained, size 10M, variant `cur` (curriculum)
    - `grpo2_q1m_lr2e-5` -> stage grpo, size 1M, variant `lr2e-5`
    - `base_qwen2.5-0.5b` -> stage open_model, model `qwen2.5-0.5b`

    :return: dict with keys run, stage, size, variant (empty when not applicable)
    """
    for prefix, stage in STAGE_PREFIXES:
        if run.startswith(prefix):
            rest = run[len(prefix):]
            break
    else:
        return {"run": run, "stage": "other", "size": "", "variant": ""}
    if stage == "open_model":
        return {"run": run, "stage": stage, "size": rest, "variant": ""}
    name, _, variant = rest.partition("_")
    size = SIZE_LABELS.get(name, name)
    return {"run": run, "stage": stage, "size": size, "variant": variant}


def load_eval_results(root: str = os.path.join(RESULTS_DIR, "eval")) -> pd.DataFrame:
    """
    Read every `eval_metrics.json` under `root` into one long table.

    :return: one row per (run, eval set) with the run's stage / size / variant,
        the set name and its metrics (exact_match, pass@k, ...); MATH-500 at
        1,024 new tokens is the set `real_math500@1024`
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "eval_metrics.json"))):
        part = os.path.basename(os.path.dirname(path))
        run = os.path.basename(os.path.dirname(os.path.dirname(path)))
        with open(path) as f:
            per_set = json.load(f)["per_set"]
        for set_name, metrics in per_set.items():
            row = parse_run_name(run)
            row["set"] = f"{set_name}@1024" if part == MATH1024_PART else set_name
            row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            rows.append(row)
    df = pd.DataFrame(rows)
    _LOG.info("Loaded %d (run, set) results from %d runs", len(df), df["run"].nunique())
    return df


def main_runs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the main lineage: six sizes x five stages, no ablation variants.

    The 1M GRPO model is the `lr2e-5` run (the released one).
    """
    keep = (df["stage"].isin(STAGE_ORDER) & df["size"].isin(SIZE_LABELS.values())
            & ((df["variant"] == "") | (df["run"] == "grpo2_q1m_lr2e-5")))
    return df[keep]


def accuracy_table(df: pd.DataFrame, set_name: str, metric: str = "exact_match") -> pd.DataFrame:
    """
    Accuracy (%) of the main runs on one eval set: rows = size, columns = stage.
    """
    sub = main_runs(df)
    sub = sub[sub["set"] == set_name]
    tab = sub.pivot_table(index="size", columns="stage", values=metric, aggfunc="first") * 100
    sizes = [s for s in SIZE_LABELS.values() if s in tab.index]
    stages = [s for s in STAGE_ORDER if s in tab.columns]
    return tab.loc[sizes, stages].round(1)


def size_params() -> Dict[str, float]:
    """
    Non-embedding parameters (millions) per size label, for x axes.

    Counted with `model_sizes_table` (e.g. 50M = 50,347,392).
    """
    return {"1M": 1.0, "10M": 10.0, "50M": 50.3, "119M": 118.6, "358M": 357.9, "1.31B": 1310.3}


def plot_accuracy_by_size(df: pd.DataFrame, sets: List[str], stages: List[str] = None,
                          metric: str = "exact_match", save_as: str = "") -> plt.Figure:
    """
    Plot accuracy vs. model size (log scale), one panel per eval set, one line per stage.
    """
    stages = stages or STAGE_ORDER
    params = size_params()
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 3.6), squeeze=False)
    for ax, set_name in zip(axes[0], sets):
        tab = accuracy_table(df, set_name, metric)
        for stage in [s for s in stages if s in tab.columns]:
            col = tab[stage].dropna()
            ax.plot([params[s] for s in col.index], col.values, marker="o", label=stage)
        ax.set_xscale("log")
        ax.set_title(SET_LABELS.get(set_name, set_name))
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_ylabel(f"{metric} (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, save_as)
    return fig


def generalization_table(df: pd.DataFrame, stage: str = "grpo") -> pd.DataFrame:
    """
    In-distribution vs. harder test sets on the synthetic generators.

    - `extrap`: more steps / deeper proofs than in training (5-8 arithmetic
      operations vs. 1-4).
    - `heldout`: problem templates never seen in training.

    :return: rows = size, columns = `<generator> <split>` accuracy (%)
    """
    sub = main_runs(df)
    sub = sub[(sub["stage"] == stage) & sub["set"].str.match(r"^[ml]\d_test_")]
    sub = sub.assign(col=sub["set"].str.replace("_test_", " "))
    tab = sub.pivot_table(index="size", columns="col", values="exact_match", aggfunc="first") * 100
    sizes = [s for s in SIZE_LABELS.values() if s in tab.index]
    return tab.loc[sizes].round(1)


_DIFFICULTY_RE = re.compile(r"^exact_match@(ops|depth|steps)=(\d+)$")


def accuracy_by_steps(df: pd.DataFrame, generator: str = "m1", stage: str = "grpo") -> pd.DataFrame:
    """
    Accuracy (%) by number of reasoning steps for one synthetic generator.

    Combines the in-distribution test set (1-4 steps, as in training) and the
    extrapolation set (5-8 steps, never seen), using the per-difficulty
    breakdown that `evaluate.py` records (`exact_match@ops=3`, `@depth=6`, ...).

    :param generator: "m1" (arithmetic), "m2", "m3" (word problems), "l1", "l2", "l3"
    :param stage: training stage of the main runs
    :return: rows = size, columns = number of steps
    """
    sub = main_runs(df)
    sub = sub[(sub["stage"] == stage)
              & sub["set"].isin([f"{generator}_test_id", f"{generator}_test_extrap"])]
    rows: Dict[str, Dict[int, float]] = {}
    for _, r in sub.iterrows():
        for col, v in r.items():
            m = _DIFFICULTY_RE.match(str(col))
            if m and pd.notna(v):
                rows.setdefault(r["size"], {})[int(m.group(2))] = 100 * v
    tab = pd.DataFrame(rows).T.sort_index(axis=1)
    tab.columns.name = "steps"
    sizes = [s for s in SIZE_LABELS.values() if s in tab.index]
    return tab.loc[sizes].round(1)


def plot_accuracy_by_steps(tab: pd.DataFrame, title: str, train_max: int = 4,
                           save_as: str = "") -> plt.Figure:
    """
    Plot `accuracy_by_steps` output: one line per size, a marker for the training range.
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for size, row in tab.iterrows():
        ax.plot(row.index, row.values, marker="o", label=size)
    ax.axvspan(train_max + 0.5, max(tab.columns) + 0.5, color="gray", alpha=0.12,
               label="not seen in training")
    ax.set_xlabel("reasoning steps")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    _save(fig, save_as)
    return fig


def compare_runs(df: pd.DataFrame, runs: Dict[str, str], sets: Iterable[str],
                 metric: str = "exact_match") -> pd.DataFrame:
    """
    Side-by-side accuracy (%) of named runs, e.g. an ablation and its baseline.

    :param runs: label -> results folder name (e.g. {"fixed mixture": "pt2_q10m"})
    :param sets: eval set names
    :return: rows = eval set, columns = run labels
    """
    sets = list(sets)
    sub = df[df["run"].isin(runs.values()) & df["set"].isin(sets)]
    tab = sub.pivot_table(index="set", columns="run", values=metric, aggfunc="first") * 100
    tab = tab.rename(columns={v: k for k, v in runs.items()})[list(runs)]
    tab = tab.loc[[s for s in sets if s in tab.index]]
    return tab.rename(index=SET_LABELS).round(1)


def open_model_table(df: pd.DataFrame,
                     sets: Tuple[str, ...] = ("real_gsm8k-test", "real_svamp", "real_pw-depth5"),
                     ) -> pd.DataFrame:
    """
    Our GRPO models next to open models of similar size (greedy accuracy, %).

    The open models are evaluated few-shot in our format with our scorer; they
    were never trained on our data (reference points only).
    """
    ours = main_runs(df)
    ours = ours[ours["stage"] == "grpo"].assign(model=lambda d: "ours " + d["size"])
    base = df[df["stage"] == "open_model"].assign(model=lambda d: d["size"])
    both = pd.concat([ours, base])
    both = both[both["set"].isin(sets)]
    tab = both.pivot_table(index="model", columns="set", values="exact_match", aggfunc="first") * 100
    tab = tab.rename(columns=SET_LABELS)
    return tab.sort_values(SET_LABELS.get(sets[0], sets[0])).round(1)


# #############################################################################
# Results: cost, confidence intervals, post-training
# #############################################################################


def load_training_cost(path: str = os.path.join(RESULTS_DIR, "analysis", "training_cost.json")) -> pd.DataFrame:
    """
    Compute (SU, GPU-hours) of each stage of each released model.

    SU are Zaratan service units (H100 = 144 SU per GPU-hour).

    :return: rows = size, columns = `(stage, su | gpu_hours)`
    """
    with open(path) as f:
        models = json.load(f)["models"]
    rows = {}
    for size, stages in models.items():
        rows[size] = {(st, k): v[k] for st, v in stages.items() for k in ("su", "gpu_hours")
                      if isinstance(v, dict) and k in v}
    df = pd.DataFrame(rows).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def plot_cost_vs_accuracy(df: pd.DataFrame, cost: pd.DataFrame, set_name: str = "real_gsm8k-test",
                          save_as: str = "") -> plt.Figure:
    """
    GSM8K accuracy of the released (GRPO) models vs. their total training cost.
    """
    acc = accuracy_table(df, set_name)["grpo"]
    su = cost[("total", "su")]
    sizes = [s for s in acc.index if s in su.index]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(su[sizes].values, acc[sizes].values, marker="o")
    for s in sizes:
        ax.annotate(s, (su[s], acc[s]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("total training compute (SU, log scale)")
    ax.set_ylabel(f"{SET_LABELS.get(set_name, set_name)} accuracy (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, save_as)
    return fig


def read_markdown_tables(path: str = os.path.join(RESULTS_DIR, "analysis", "confidence.md"),
                         ) -> Dict[str, pd.DataFrame]:
    """
    Parse every `## title` + table section of a markdown report into DataFrames.

    Cells stay strings (e.g. `42.3 [39.6, 45.0]`), as written in the report.
    """
    with open(path) as f:
        text = f.read()
    tables: Dict[str, pd.DataFrame] = {}
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        title, _, body = section.partition("\n")
        lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
        if len(lines) < 3:
            continue
        split = lambda ln: [c.strip() for c in ln.strip("|").split("|")]  # noqa: E731
        header, rows = split(lines[0]), [split(ln) for ln in lines[2:]]
        tables[title.strip()] = pd.DataFrame(rows, columns=header).set_index(header[0])
    return tables


def load_posttrain_summary(name: str = "grpo") -> pd.DataFrame:
    """
    Training statistics of a post-training stage (`results/posttrain/<name>/summary.json`).
    """
    with open(os.path.join(RESULTS_DIR, "posttrain", name, "summary.json")) as f:
        runs = json.load(f)["runs"]
    return pd.DataFrame(runs).T


# #############################################################################
# Figures
# #############################################################################


def _save(fig: plt.Figure, name: str) -> None:
    """
    Save a figure to `reports/figures/<name>.png` when a name is given.
    """
    if not name:
        return
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    _LOG.info("Saved %s", path)
