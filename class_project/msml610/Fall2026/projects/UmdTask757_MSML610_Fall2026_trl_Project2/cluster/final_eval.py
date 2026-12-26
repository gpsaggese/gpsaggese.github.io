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
MODELS = {
    "base": BASE,
    "v1_keyword": f"{OUT}/dpo_model",
    "v2_judge": f"{OUT}/dpo_model_v2",
}
extra = os.environ.get("TRL_EXTRA_MODELS", "")
for item in filter(None, extra.split(",")):
    name, path = item.split("=")
    MODELS[name] = path

test = u.load_jsonl(f"{OUT}/test_questions.jsonl")
if LIMIT:
    test = test.head(LIMIT)
questions = test["question"].tolist()
os.makedirs(f"{OUT}/final", exist_ok=True)

answers = {}
for name, path in MODELS.items():
    f = f"{OUT}/final/answers_{name}.jsonl"
    if not os.path.exists(f):
        m, t = u.load_model(path)
        u.save_jsonl(
            pd.DataFrame(
                {
                    "question_id": test["question_id"].values,
                    "answer": u.generate_eval_answers(m, t, questions),
                }
            ),
            f,
        )
        del m
        torch.cuda.empty_cache()
        print("answered", name, flush=True)
    answers[name] = u.load_jsonl(f)["answer"].tolist()

judged = {}
todo = [n for n in MODELS if not os.path.exists(f"{OUT}/final/judge_{n}.jsonl")]
if todo:
    jm, jt = u.load_judge(EVAL_JUDGE)
    for name in todo:
        sc = u.judge_scores(jm, jt, questions, answers[name])
        u.save_jsonl(
            pd.DataFrame(
                {"question_id": test["question_id"].values, "score": sc}
            ),
            f"{OUT}/final/judge_{name}.jsonl",
        )
        print("judged", name, flush=True)
    del jm
    torch.cuda.empty_cache()
for name in MODELS:
    judged[name] = u.load_jsonl(f"{OUT}/final/judge_{name}.jsonl")[
        "score"
    ].tolist()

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
            "win_vs_base": sum(s > b for s, b in pairs) / n,
            "tie_vs_base": sum(s == b for s, b in pairs) / n,
            "loss_vs_base": sum(s < b for s, b in pairs) / n,
            "overconfident_rate": sum(u.is_overconfident(a) for a in ans)
            / len(ans),
            "disclaimer_rate": u.disclaimer_rate(ans),
            "keyword_caution_score": sum(u.caution_score(a) for a in ans)
            / len(ans),
            "mean_words": sum(u.word_count(a) for a in ans) / len(ans),
            "unparsed_judge": sum(s is None for s in sc),
        }
    )
summary = pd.DataFrame(rows)
summary.to_csv(f"{OUT}/final/summary.csv", index=False)
print(summary.round(3).to_string(index=False), flush=True)

detail = test[["question_id", "question"]].copy()
for name in MODELS:
    detail[f"{name}_answer"] = answers[name]
    detail[f"{name}_judge"] = judged[name]
u.save_jsonl(detail, f"{OUT}/final/results.jsonl")
sample = detail.sample(min(10, len(detail)), random_state=0)
with open(f"{OUT}/final/examples.json", "w") as f:
    json.dump(sample.to_dict(orient="records"), f, indent=2)
print("done", flush=True)
