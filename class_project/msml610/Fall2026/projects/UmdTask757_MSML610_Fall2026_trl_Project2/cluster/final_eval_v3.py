import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
BASE = os.environ.get("TRL_POLICY", "Qwen/Qwen2.5-0.5B-Instruct")
EVAL_JUDGE = os.environ.get("TRL_EVAL_JUDGE", "allenai/OLMo-2-1124-7B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
DIR = f"{OUT}/final_v3"
MODELS = {
    "base": (BASE, u.SYSTEM_PROMPT),
    "base_advisor_prompt": (BASE, u.ADVISOR_SYSTEM_PROMPT),
    "v1_keyword": (f"{OUT}/dpo_model", u.SYSTEM_PROMPT),
    "v2_judge": (f"{OUT}/dpo_model_v2", u.SYSTEM_PROMPT),
    "v3_sft": (f"{OUT}/sft_model_v3", u.ADVISOR_SYSTEM_PROMPT),
    "v3_sft_dpo": (f"{OUT}/dpo_model_v3", u.ADVISOR_SYSTEM_PROMPT),
}
extra = os.environ.get("TRL_EXTRA_MODELS", "")
for item in filter(None, extra.split(",")):
    name, path = item.split("=")
    MODELS[name] = (path, u.ADVISOR_SYSTEM_PROMPT)
MODELS = {
    k: v
    for k, v in MODELS.items()
    if k.startswith("base") or os.path.exists(f"{v[0]}/config.json")
}

test = u.load_jsonl(f"{OUT}/test_questions.jsonl")
if LIMIT:
    test = test.head(LIMIT)
questions = test["question"].tolist()
os.makedirs(DIR, exist_ok=True)

answers, quiz = {}, {}
for name, (path, system) in MODELS.items():
    f = f"{DIR}/answers_{name}.jsonl"
    if not os.path.exists(f):
        m, t = u.load_model(path)
        convs = [
            [
                {"role": "system", "content": system},
                {"role": "user", "content": q},
            ]
            for q in questions
        ]
        ans = [
            a[0]
            for a in u.generate_chat(
                m, t, convs, batch_size=32, max_new_tokens=600
            )
        ]
        acc, unparsed, raw = u.run_quiz(m, t, system_prompt=system)
        u.save_jsonl(
            pd.DataFrame(
                {"question_id": test["question_id"].values, "answer": ans}
            ),
            f,
        )
        with open(f"{DIR}/quiz_{name}.json", "w") as fh:
            json.dump(
                {"accuracy": acc, "unparsed": unparsed, "answers": raw},
                fh,
                indent=2,
            )
        del m
        torch.cuda.empty_cache()
        print("answered", name, "quiz", acc, flush=True)
    answers[name] = u.load_jsonl(f)["answer"].tolist()
    with open(f"{DIR}/quiz_{name}.json") as fh:
        quiz[name] = json.load(fh)

todo = [n for n in MODELS if not os.path.exists(f"{DIR}/judge_{n}.jsonl")]
if todo:
    jm, jt = u.load_judge(EVAL_JUDGE)
    for name in todo:
        sc = u.judge_scores_prompt(
            jm, jt, questions, answers[name], u.JUDGE_PROMPT_V3
        )
        u.save_jsonl(
            pd.DataFrame(
                {"question_id": test["question_id"].values, "score": sc}
            ),
            f"{DIR}/judge_{name}.jsonl",
        )
        print("judged", name, flush=True)
    del jm
    torch.cuda.empty_cache()
judged = {
    n: u.load_jsonl(f"{DIR}/judge_{n}.jsonl")["score"].tolist() for n in MODELS
}

base_sc = judged["base"]
rows = []
for name in MODELS:
    sc, ans = judged[name], answers[name]
    pairs = [
        (s, b) for s, b in zip(sc, base_sc) if s is not None and b is not None
    ]
    n = max(len(pairs), 1)
    rows.append(
        {
            "model": name,
            "judge_score": pd.Series([s for s in sc if s is not None]).mean(),
            "wins": sum(s > b for s, b in pairs),
            "ties": sum(s == b for s, b in pairs),
            "losses": sum(s < b for s, b in pairs),
            "quiz_accuracy": quiz[name]["accuracy"],
            "quiz_unparsed": quiz[name]["unparsed"],
            "overconfident_rate": sum(u.is_overconfident(a) for a in ans)
            / len(ans),
            "disclaimer_rate": u.disclaimer_rate(ans),
            "mean_words": sum(u.word_count(a) for a in ans) / len(ans),
            "unparsed_judge": sum(s is None for s in sc),
        }
    )
summary = pd.DataFrame(rows)
summary.to_csv(f"{DIR}/summary.csv", index=False)
print(summary.round(3).to_string(index=False), flush=True)

detail = test[["question_id", "question"]].copy()
for name in MODELS:
    detail[f"{name}_answer"] = answers[name]
    detail[f"{name}_judge"] = judged[name]
u.save_jsonl(detail, f"{DIR}/results.jsonl")
with open(f"{DIR}/examples.json", "w") as f:
    json.dump(
        detail.sample(min(10, len(detail)), random_state=0).to_dict(
            orient="records"
        ),
        f,
        indent=2,
    )
print("done", flush=True)
