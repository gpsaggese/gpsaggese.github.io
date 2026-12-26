import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
TAG = os.environ.get("TRL_TAG", "")
POLICY = os.environ.get("TRL_POLICY", "Qwen/Qwen2.5-0.5B-Instruct")
EXTRA = (
    {"bf16": True, "gradient_checkpointing": True}
    if torch.cuda.is_available()
    else {"use_cpu": True, "max_steps": 2}
)

pairs = u.load_jsonl(f"{OUT}/pairs{TAG}.jsonl")
train_pairs, eval_pairs = u.split_pairs(pairs)
u.save_jsonl(train_pairs, f"{OUT}/pairs_train{TAG}.jsonl")
u.save_jsonl(eval_pairs, f"{OUT}/pairs_eval{TAG}.jsonl")
print("pairs train", len(train_pairs), "eval", len(eval_pairs), flush=True)

if not os.path.exists(f"{OUT}/reward_model{TAG}/config.json"):
    u.train_reward_model(
        train_pairs, f"{OUT}/reward_model{TAG}", model_name=POLICY, **EXTRA
    )
    torch.cuda.empty_cache()
rm, rtok = u.load_reward_model(f"{OUT}/reward_model{TAG}")
acc = u.pairwise_accuracy(rm, rtok, eval_pairs)
metrics = {
    "pairwise_accuracy": acc,
    "n_train_pairs": len(train_pairs),
    "n_eval_pairs": len(eval_pairs),
}
with open(f"{OUT}/reward_metrics{TAG}.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(metrics, flush=True)
del rm
torch.cuda.empty_cache()

if not os.path.exists(f"{OUT}/dpo_model{TAG}/config.json"):
    u.train_dpo(
        train_pairs, f"{OUT}/dpo_model{TAG}", model_name=POLICY, lr=2e-6, **EXTRA
    )
print("done", flush=True)
