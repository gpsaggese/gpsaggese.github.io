import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
TAG = os.environ.get("TRL_TAG", "_v2")
POLICY = os.environ.get("TRL_POLICY", "Qwen/Qwen2.5-0.5B-Instruct")
JUDGE = os.environ.get("TRL_JUDGE", "Qwen/Qwen3-8B")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
N_SAMPLES = 4
CHUNK = 128

train = u.load_jsonl(f"{OUT}/train_questions.jsonl")
if LIMIT:
    train = train.head(LIMIT)

ans_dir = f"{OUT}/answers{TAG}"
os.makedirs(ans_dir, exist_ok=True)
todo = [
    s
    for s in range(0, len(train), CHUNK)
    if not os.path.exists(f"{ans_dir}/chunk_{s:05d}.jsonl")
]
if todo:
    model, tok = u.load_model(POLICY)
    print("policy on", model.device, flush=True)
    for start in todo:
        part = train.iloc[start : start + CHUNK]
        ans = u.generate_answers(
            model,
            tok,
            part["question"].tolist(),
            n_samples=N_SAMPLES,
            batch_size=32,
            seed=start,
        )
        u.save_jsonl(
            pd.DataFrame(
                {"question_id": part["question_id"].values, "answers": ans}
            ),
            f"{ans_dir}/chunk_{start:05d}.jsonl",
        )
        print("answers saved", start, flush=True)
    del model
    torch.cuda.empty_cache()

answers = pd.concat(
    [u.load_jsonl(p) for p in sorted(glob.glob(f"{ans_dir}/chunk_*.jsonl"))]
)
merged = train.merge(answers, on="question_id").reset_index(drop=True)

judge_dir = f"{OUT}/judge{TAG}"
os.makedirs(judge_dir, exist_ok=True)
todo = [
    s
    for s in range(0, len(merged), CHUNK)
    if not os.path.exists(f"{judge_dir}/chunk_{s:05d}.jsonl")
]
if todo:
    jm, jt = u.load_judge(JUDGE)
    print("judge on", jm.device, flush=True)
    for start in todo:
        part = merged.iloc[start : start + CHUNK]
        qs = [
            q for q, ans in zip(part["question"], part["answers"]) for _ in ans
        ]
        flat = [a for ans in part["answers"] for a in ans]
        sc = u.judge_scores(jm, jt, qs, flat)
        grouped = [sc[i : i + N_SAMPLES] for i in range(0, len(sc), N_SAMPLES)]
        u.save_jsonl(
            pd.DataFrame(
                {"question_id": part["question_id"].values, "scores": grouped}
            ),
            f"{judge_dir}/chunk_{start:05d}.jsonl",
        )
        print("judged", start, flush=True)
    del jm
    torch.cuda.empty_cache()

scores = pd.concat(
    [u.load_jsonl(p) for p in sorted(glob.glob(f"{judge_dir}/chunk_*.jsonl"))]
)
merged = merged.merge(scores, on="question_id")
flat_scores = [s for sc in merged["scores"] for s in sc]
print(
    "unparsed scores",
    sum(s is None for s in flat_scores),
    "of",
    len(flat_scores),
    flush=True,
)
print(
    pd.Series([s for s in flat_scores if s is not None])
    .value_counts()
    .sort_index()
    .to_string(),
    flush=True,
)
pairs = u.build_judge_pairs(
    merged, merged["answers"].tolist(), merged["scores"].tolist()
)
u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
print(len(merged), "questions ->", len(pairs), "pairs", flush=True)
if len(pairs):
    print(pairs[["score_chosen", "score_rejected"]].describe(), flush=True)
