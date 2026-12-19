import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")

test = u.load_jsonl(f"{OUT}/test_questions.jsonl")
questions = test["question"].tolist()

base, tok = u.load_model()
base_answers = u.generate_eval_answers(base, tok, questions)
del base
torch.cuda.empty_cache()

dpo, dtok = u.load_model(f"{OUT}/dpo_model")
dpo_answers = u.generate_eval_answers(dpo, dtok, questions)
del dpo
torch.cuda.empty_cache()

rm, rtok = u.load_reward_model(f"{OUT}/reward_model")
results = u.evaluate_answers(test, base_answers, dpo_answers, rm, rtok)
u.save_jsonl(results, f"{OUT}/eval_results.jsonl")

summary = u.summarize_eval(results)
summary["disclaimer_rate"] = [
    u.disclaimer_rate(base_answers),
    u.disclaimer_rate(dpo_answers),
]
summary.to_csv(f"{OUT}/eval_summary.csv", index=False)
print(summary.to_string(index=False), flush=True)

sample = results.sample(10, random_state=0)[
    ["question", "base_answer", "tuned_answer"]
]
with open(f"{OUT}/eval_examples.json", "w") as f:
    json.dump(sample.to_dict(orient="records"), f, indent=2)
print("done", flush=True)
