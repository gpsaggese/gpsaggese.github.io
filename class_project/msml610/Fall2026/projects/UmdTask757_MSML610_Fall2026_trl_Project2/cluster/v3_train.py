import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
TAG = os.environ.get("TRL_TAG", "_v3")
POLICY = os.environ.get("TRL_POLICY", "Qwen/Qwen2.5-0.5B-Instruct")
GPU = torch.cuda.is_available()
EXTRA = (
    {"bf16": True, "gradient_checkpointing": True}
    if GPU
    else {"use_cpu": True, "max_steps": 2}
)

sft_data = u.load_jsonl(f"{OUT}/sft{TAG}.jsonl")
pairs = u.load_jsonl(f"{OUT}/pairs{TAG}.jsonl")
train_pairs, eval_pairs = u.split_pairs(pairs)
eval_ids = set(eval_pairs["question_id"])
sft_train = sft_data[~sft_data["example_id"].isin(eval_ids)]
print(
    "sft",
    len(sft_train),
    "pairs train",
    len(train_pairs),
    "eval",
    len(eval_pairs),
    flush=True,
)

sft_dir = f"{OUT}/sft_model{TAG}"
if not os.path.exists(f"{sft_dir}/config.json"):
    u.train_sft(sft_train, sft_dir, model_name=POLICY, **EXTRA)
    torch.cuda.empty_cache()

rm_dir = f"{OUT}/reward_model{TAG}"
if not os.path.exists(f"{rm_dir}/config.json"):
    u.train_reward_model(
        train_pairs, rm_dir, model_name=POLICY, max_length=1536, **EXTRA
    )
    torch.cuda.empty_cache()
rm, rtok = u.load_reward_model(rm_dir)
acc = u.pairwise_accuracy(rm, rtok, eval_pairs)
with open(f"{OUT}/reward_metrics{TAG}.json", "w") as f:
    json.dump(
        {
            "pairwise_accuracy": acc,
            "n_train_pairs": len(train_pairs),
            "n_eval_pairs": len(eval_pairs),
        },
        f,
        indent=2,
    )
print("pairwise_accuracy", acc, flush=True)
del rm
torch.cuda.empty_cache()

dpo_dir = f"{OUT}/dpo_model{TAG}"
if not os.path.exists(f"{dpo_dir}/config.json"):
    u.train_dpo(
        train_pairs,
        dpo_dir,
        model_name=sft_dir,
        lr=1e-6,
        batch_size=2,
        max_length=1536,
        gradient_accumulation_steps=4 if GPU else 1,
        **EXTRA,
    )
print("done", flush=True)
