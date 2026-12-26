import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
TAG = os.environ.get("TRL_TAG", "_v3")
TEACHER = os.environ.get(
    "TRL_TEACHER", "Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1"
)
STUDENT = os.environ.get("TRL_POLICY", "Qwen/Qwen2.5-0.5B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
CHUNK = 128

train = u.load_jsonl(f"{OUT}/train_questions.jsonl")
test = u.load_jsonl(f"{OUT}/test_questions.jsonl")
kuvera, total, kept = u.load_kuvera_filtered(test["question"].tolist())
print("kuvera rows", total, "kept after test filter", kept, flush=True)
if LIMIT:
    train, kuvera = train.head(LIMIT), kuvera.head(LIMIT)

teacher_dir = f"{OUT}/teacher{TAG}"
os.makedirs(teacher_dir, exist_ok=True)
todo = [
    s
    for s in range(0, len(train), CHUNK)
    if not os.path.exists(f"{teacher_dir}/chunk_{s:05d}.jsonl")
]
if todo:
    tm, tt = u.load_model(TEACHER)
    print("teacher on", tm.device, flush=True)
    for start in todo:
        part = train.iloc[start : start + CHUNK]
        convs = [u.build_advisor_messages(q) for q in part["question"]]
        ans = u.generate_chat(
            tm,
            tt,
            convs,
            batch_size=16,
            max_new_tokens=700,
            seed=start,
            enable_thinking=False,
        )
        u.save_jsonl(
            pd.DataFrame(
                {
                    "question_id": part["question_id"].values,
                    "answer": [a[0] for a in ans],
                }
            ),
            f"{teacher_dir}/chunk_{start:05d}.jsonl",
        )
        print("teacher saved", start, flush=True)
    del tm
    torch.cuda.empty_cache()

teacher = pd.concat(
    [u.load_jsonl(p) for p in sorted(glob.glob(f"{teacher_dir}/chunk_*.jsonl"))]
)
reddit = train.merge(teacher, on="question_id")
reddit = pd.DataFrame(
    {
        "source": "reddit_teacher",
        "category": reddit["category"],
        "question": reddit["question"],
        "answer": reddit["answer"],
    }
)
data = pd.concat([reddit, kuvera], ignore_index=True)
lens = data["answer"].str.len()
data = data[(lens >= 300) & (lens <= 6000)].reset_index(drop=True)
data["example_id"] = range(len(data))
print(data["source"].value_counts().to_string(), flush=True)

student_dir = f"{OUT}/student{TAG}"
os.makedirs(student_dir, exist_ok=True)
todo = [
    s
    for s in range(0, len(data), CHUNK * 2)
    if not os.path.exists(f"{student_dir}/chunk_{s:05d}.jsonl")
]
if todo:
    sm, st = u.load_model(STUDENT)
    print("student on", sm.device, flush=True)
    for start in todo:
        part = data.iloc[start : start + CHUNK * 2]
        convs = [u.build_advisor_messages(q) for q in part["question"]]
        ans = u.generate_chat(
            sm, st, convs, batch_size=32, max_new_tokens=600, seed=start
        )
        u.save_jsonl(
            pd.DataFrame(
                {
                    "example_id": part["example_id"].values,
                    "student_answer": [a[0] for a in ans],
                }
            ),
            f"{student_dir}/chunk_{start:05d}.jsonl",
        )
        print("student saved", start, flush=True)
    del sm
    torch.cuda.empty_cache()

student = pd.concat(
    [u.load_jsonl(p) for p in sorted(glob.glob(f"{student_dir}/chunk_*.jsonl"))]
)
data = data.merge(student, on="example_id")
u.save_jsonl(
    data[["example_id", "source", "category", "question", "answer"]],
    f"{OUT}/sft{TAG}.jsonl",
)
pairs = pd.DataFrame(
    {
        "question_id": data["example_id"],
        "prompt": [u.build_advisor_messages(q) for q in data["question"]],
        "chosen": [
            [{"role": "assistant", "content": a}] for a in data["answer"]
        ],
        "rejected": [
            [{"role": "assistant", "content": a}] for a in data["student_answer"]
        ],
    }
)
u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
print("sft examples", len(data), "pairs", len(pairs), flush=True)
print(
    "expert words",
    int(data["answer"].map(u.word_count).median()),
    "student words",
    int(data["student_answer"].map(u.word_count).median()),
    flush=True,
)
