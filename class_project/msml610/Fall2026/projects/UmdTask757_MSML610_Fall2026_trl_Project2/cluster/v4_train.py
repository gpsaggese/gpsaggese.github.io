import json
import math
import os
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
TAG = os.environ.get("TRL_TAG", "_v4")
STAGE = os.environ.get("TRL_STAGE", "sft")
STUDENT = os.environ.get("TRL_STUDENT", "Qwen/Qwen2.5-1.5B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
OPTIM = os.environ.get("TRL_OPTIM", "adafactor")
OPTIMIZERS = {"adamw": "adamw_torch_fused", "adafactor": "adafactor"}
MIN_ENTAIL = 0.9
ADVICE_WORDS = ["recommend", "verify", "consider", "remember", "should",
                "may want", "might want", "check", "it's wise", "it is wise"]
ADVICE_ALT = "|".join(re.escape(w) for w in ADVICE_WORDS)
ADVICE_RE = re.compile(r"\b(?:" + ADVICE_ALT + r")\b", re.IGNORECASE)
EVAL_FRAC = 0.1
SEED = 42
COVER = 0.99
LEN_STEP = 256
LEN_CAP = 3072
GPU = torch.cuda.is_available()
log = partial(print, flush=True)


def short_name(name):
    base = name.rstrip("/").split("/")[-1]
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)[bB]\b", base)
    if m:
        return m.group(1) + "b"
    return re.sub(r"[^a-z0-9.]+", "_", base.lower()).strip("_")


SUFFIX = (f"{TAG}_{short_name(STUDENT)}"
          + (f"_limit{LIMIT}" if LIMIT else ""))
SFT_DIR = f"{OUT}/sft_model{SUFFIX}"
DPO_DIR = f"{OUT}/dpo_model{SUFFIX}"
RM_DIR = f"{OUT}/reward_model{SUFFIX}"
EXTRA = ({"bf16": True, "gradient_checkpointing": True} if GPU
         else {"use_cpu": True, "max_steps": 2})


def advice_negation(pairs):
    orig = pairs["original_sentence"].fillna("").astype(str)
    orig = orig.str.replace("’", "'", regex=False)
    return ((pairs["corruption_type"] == "negation")
            & orig.str.contains(ADVICE_RE))


def filter_pairs(pairs):
    entail = pd.to_numeric(pairs["entail_before"], errors="coerce")
    low = ~(entail >= MIN_ENTAIL)
    advice = advice_negation(pairs)
    kept = pairs[~low & ~advice].reset_index(drop=True)
    reasons = {"low_entail_before": int(low.sum()),
               "advice_negation": int(advice.sum()),
               "both": int((low & advice).sum()),
               "dropped": int((low | advice).sum())}
    by_type = pd.DataFrame({
        "before": pairs["corruption_type"].value_counts(),
        "after": kept["corruption_type"].value_counts()}).fillna(0)
    by_type = by_type.astype(int)
    by_type.loc["total"] = by_type.sum()
    stats = {"pairs_before": len(pairs), "pairs_after": len(kept),
             "drop_reasons": reasons,
             "by_type": by_type.to_dict(orient="index")}
    log(f"pair filter: entail_before >= {MIN_ENTAIL}, "
        "no advice words in negation pairs")
    log("pairs before", len(pairs), "after", len(kept))
    log("dropped by reason", reasons)
    log("pairs by corruption type\n" + by_type.to_string())
    return kept, stats


def save_atomic(df, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    u.save_jsonl(df, tmp)
    os.replace(tmp, path)


def load_pairs():
    pairs, stats = filter_pairs(u.load_jsonl(f"{OUT}/pairs{TAG}.jsonl"))
    path = f"{OUT}/pairs{TAG}_filtered.jsonl"
    save_atomic(pairs, path)
    log("filtered pairs written to", path)
    return pairs, stats


def split_by_question(pairs):
    ids = pd.Series(sorted(pairs["question_id"].unique()))
    eval_ids = set(ids.sample(frac=EVAL_FRAC, random_state=SEED))
    is_eval = pairs["question_id"].isin(eval_ids)
    train = pairs[~is_eval].reset_index(drop=True)
    ev = pairs[is_eval].reset_index(drop=True)
    log("split by question: train pairs", len(train), "eval pairs", len(ev),
        "eval questions", len(eval_ids))
    return train, ev, eval_ids


def limit(df):
    return df.head(LIMIT).reset_index(drop=True) if LIMIT else df


def n_tokens(tok, prompt, completion):
    text = tok.apply_chat_template(list(prompt) + list(completion),
                                   tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def pick_max_length(lens, name):
    lens = np.asarray(lens)
    need = np.sort(lens)[math.ceil(COVER * len(lens)) - 1]
    ml = min(LEN_CAP, math.ceil(need / LEN_STEP) * LEN_STEP)
    p50, p90, p99 = np.percentile(lens, [50, 90, 99])
    over = int((lens > ml).sum())
    stats = {"rows": len(lens), "p50": float(p50), "p90": float(p90),
             "p99": float(p99), "max": int(lens.max()), "max_length": ml,
             "rows_over_max_length": over,
             "covered": float((lens <= ml).mean())}
    log(f"{name} token lengths (prompt plus completion): rows {len(lens)} "
        f"p50 {p50:.0f} p90 {p90:.0f} p99 {p99:.0f} max {lens.max()}")
    log(f"{name} max_length {ml} covers {stats['covered']:.2%}; "
        f"{over} rows over it are dropped, none are truncated")
    return ml, stats


def pair_lengths(tok, df):
    return [max(n_tokens(tok, p, c), n_tokens(tok, p, r))
            for p, c, r in zip(df["prompt"], df["chosen"], df["rejected"])]


def fit_pairs(tok, train, ev, name):
    lt, le = pair_lengths(tok, train), pair_lengths(tok, ev)
    ml, stats = pick_max_length(lt + le, name)
    train = train[np.asarray(lt) <= ml].reset_index(drop=True)
    ev = ev[np.asarray(le) <= ml].reset_index(drop=True)
    stats.update({"train_pairs": len(train), "eval_pairs": len(ev)})
    log(name, "train pairs", len(train), "eval pairs", len(ev))
    return train, ev, ml, stats


def fail(msg):
    sys.exit(f"{STAGE}: {msg}; refusing to train on truncated rows")


def check_sft(trainer, lens):
    got = [len(x) for x in trainer.train_dataset["input_ids"]]
    if got != lens:
        bad = sum(a != b for a, b in zip(got, lens))
        fail(f"prepared rows {len(got)} vs {len(lens)}, {bad} lengths differ")
    log("sft check: every prepared row matches its full token length")


def check_dpo(trainer, n_train, n_eval, ml):
    for ds, n in [(trainer.train_dataset, n_train),
                  (trainer.eval_dataset, n_eval)]:
        longest = [len(p) + max(len(c), len(r)) for p, c, r in
                   zip(ds["prompt_ids"], ds["chosen_ids"], ds["rejected_ids"])]
        if len(ds) != n or max(longest) > ml:
            fail(f"prepared pairs {len(ds)} vs {n}, longest {max(longest)}")
    log("dpo check: no pair was dropped or exceeds max_length", ml)


def check_precompute(trainer):
    cols = ["ref_chosen_logps", "ref_rejected_logps"]
    for name, ds in [("train", trainer.train_dataset),
                     ("eval", trainer.eval_dataset)]:
        missing = [c for c in cols if c not in ds.column_names]
        if missing:
            sys.exit(f"dpo: {name} split lacks precomputed {missing}")
    if trainer.ref_model is not None:
        sys.exit("dpo: a reference model is still loaded after precompute")
    log("dpo precompute: reference log probs ready for train and eval, "
        "no reference model kept")


def check_rm(trainer, n_train, n_eval):
    got = (len(trainer.train_dataset), len(trainer.eval_dataset))
    if got != (n_train, n_eval):
        fail(f"reward trainer kept {got} of {(n_train, n_eval)} pairs")
    log("rm check: no pair was filtered by the trainer")


def train_args(out_dir, lr, epochs, bs, accum, logging_steps):
    return dict(output_dir=out_dir, num_train_epochs=epochs,
                learning_rate=lr, optim=OPTIMIZERS[OPTIM],
                per_device_train_batch_size=bs,
                per_device_eval_batch_size=bs,
                gradient_accumulation_steps=accum if GPU else 1,
                lr_scheduler_type="cosine", warmup_steps=0.03,
                logging_steps=logging_steps if GPU else 1,
                save_strategy="no",
                report_to=[], seed=SEED,
                model_init_kwargs={"dtype": torch.float32}, **EXTRA)


def peak_gpu_gb():
    if not GPU:
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def finish(trainer, out_dir, info):
    peak = peak_gpu_gb()
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    opt_class = type(opt).__name__
    log("optimizer", OPTIM, opt_class, "peak gpu memory allocated GB", peak)
    info = {**info, "optim": OPTIM, "optimizer_class": opt_class,
            "peak_gpu_mem_gb": peak}
    trainer.model.to(torch.bfloat16)
    trainer.save_model(out_dir)
    with open(f"{out_dir}/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    log("saved", out_dir)


def tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def run_sft():
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    pairs, filt = load_pairs()
    _, _, eval_ids = split_by_question(pairs)
    data = u.load_jsonl(f"{OUT}/sft{TAG}.jsonl")
    n_all = len(data)
    data = limit(data[~data["example_id"].isin(eval_ids)])
    log("sft rows", n_all, "after removing eval questions and limit",
        len(data))
    tok = tokenizer(STUDENT)
    lens = [n_tokens(tok, p, c)
            for p, c in zip(data["prompt"], data["completion"])]
    ml, stats = pick_max_length(lens, "sft")
    keep = np.asarray(lens) <= ml
    data = data[keep].reset_index(drop=True)
    lens = [n for n, k in zip(lens, keep) if k]
    ds = Dataset.from_pandas(data[["prompt", "completion"]],
                             preserve_index=False)
    args = SFTConfig(**train_args(SFT_DIR, 1e-5, 2, 1, 16, 10),
                     max_length=ml, completion_only_loss=True)
    trainer = SFTTrainer(model=STUDENT, args=args, train_dataset=ds,
                         processing_class=tok)
    check_sft(trainer, lens)
    trainer.train()
    finish(trainer, SFT_DIR, {"stage": "sft", "student": STUDENT,
                              "limit": LIMIT, "sft_rows_in_file": n_all,
                              "train_rows": len(ds), "lengths": stats,
                              "pair_filter": filt})


def need_sft():
    if not os.path.exists(f"{SFT_DIR}/config.json"):
        sys.exit(f"missing SFT model {SFT_DIR}; run TRL_STAGE=sft first")


def pair_data(name):
    pairs, filt = load_pairs()
    train, ev, _ = split_by_question(pairs)
    tok = tokenizer(SFT_DIR)
    train, ev, ml, stats = fit_pairs(tok, limit(train), limit(ev), name)
    return tok, train, ev, ml, {"lengths": stats, "pair_filter": filt}


def run_dpo():
    from trl import DPOConfig, DPOTrainer

    need_sft()
    tok, train, ev, ml, info = pair_data("dpo")
    args = DPOConfig(**train_args(DPO_DIR, 5e-7, 2, 1, 16, 1), beta=0.3,
                     max_length=ml, eval_strategy="epoch",
                     precompute_ref_log_probs=True)
    trainer = DPOTrainer(model=SFT_DIR, args=args,
                         train_dataset=u.pairs_to_dataset(train),
                         eval_dataset=u.pairs_to_dataset(ev),
                         processing_class=tok)
    check_dpo(trainer, len(train), len(ev), ml)
    check_precompute(trainer)
    trainer.train()
    metrics = trainer.evaluate()
    log("held out reward accuracy", metrics["eval_rewards/accuracies"],
        "reward margin", metrics["eval_rewards/margins"])
    finish(trainer, DPO_DIR, {"stage": "dpo", "student": STUDENT,
                              "base": SFT_DIR, "limit": LIMIT,
                              "eval": metrics, **info})


def run_rm():
    from trl import RewardConfig, RewardTrainer

    need_sft()
    tok, train, ev, ml, info = pair_data("rm")
    args = RewardConfig(**train_args(RM_DIR, 1e-5, 1, 2, 8, 1),
                        max_length=ml)
    trainer = RewardTrainer(model=SFT_DIR, args=args,
                            train_dataset=u.pairs_to_dataset(train),
                            eval_dataset=u.pairs_to_dataset(ev),
                            processing_class=tok)
    check_rm(trainer, len(train), len(ev))
    trainer.train()
    metrics = trainer.evaluate()
    log("held out pairwise accuracy", metrics["eval_accuracy"],
        "margin", metrics["eval_margin"])
    finish(trainer, RM_DIR, {"stage": "rm", "student": STUDENT,
                             "base": SFT_DIR, "limit": LIMIT,
                             "eval": metrics, **info})


def main():
    stages = {"sft": (run_sft, SFT_DIR), "dpo": (run_dpo, DPO_DIR),
              "rm": (run_rm, RM_DIR)}
    if STAGE not in stages:
        sys.exit(f"unknown TRL_STAGE {STAGE}; use one of {list(stages)}")
    if OPTIM not in OPTIMIZERS:
        sys.exit(f"unknown TRL_OPTIM {OPTIM}; use one of {list(OPTIMIZERS)}")
    run, out_dir = stages[STAGE]
    log("stage", STAGE, "student", STUDENT, "limit", LIMIT, "optim", OPTIM,
        "gpu", GPU, "out", out_dir)
    if os.path.exists(f"{out_dir}/config.json"):
        log("model already saved, skipping:", out_dir)
        return
    run()


if __name__ == "__main__":
    main()
