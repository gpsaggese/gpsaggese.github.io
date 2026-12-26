import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
CHUNK = 256

q = u.select_questions(u.load_raw_questions())
train, test = u.split_questions(q)
u.save_jsonl(train, f"{OUT}/train_questions.jsonl")
u.save_jsonl(test, f"{OUT}/test_questions.jsonl")
print(u.count_table({"all": q, "train": train, "test": test}), flush=True)

model, tok = u.load_model()
print("device", model.device, flush=True)
os.makedirs(f"{OUT}/answers", exist_ok=True)
for start in range(0, len(train), CHUNK):
    path = f"{OUT}/answers/chunk_{start:05d}.jsonl"
    if os.path.exists(path):
        continue
    part = train.iloc[start:start + CHUNK]
    ans = u.generate_answers(
        model, tok, part["question"].tolist(), batch_size=64, seed=start
    )
    df = pd.DataFrame(
        {
            "question_id": part["question_id"].values,
            "answer_a": [a[0] for a in ans],
            "answer_b": [a[1] for a in ans],
        }
    )
    u.save_jsonl(df, path)
    print("saved", start, flush=True)

answers = pd.concat(
    [u.load_jsonl(p) for p in sorted(glob.glob(f"{OUT}/answers/chunk_*.jsonl"))]
)
merged = train.merge(answers, on="question_id")
pairs = u.build_pairs(merged, merged[["answer_a", "answer_b"]].values.tolist())
u.save_jsonl(pairs, f"{OUT}/pairs.jsonl")
print(len(merged), "questions ->", len(pairs), "pairs", flush=True)
print(pairs[["score_chosen", "score_rejected"]].describe(), flush=True)
