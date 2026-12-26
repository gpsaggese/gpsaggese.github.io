import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
import v4_train as t

STUDENT = "trl-internal-testing/tiny-Qwen3ForCausalLM"
SHORT = "tiny_qwen3forcausallm"
SYSTEM = "You are a careful personal finance advisor."
PASSAGE = ("[1] IRS: Pub 590-A > Contribution limits\nFor 2024, the most "
           "that can be contributed to all of your traditional and Roth "
           "IRAs is the smaller of $7,000 or your taxable compensation.")
PAIRS = [
    (0, "dollar", "The 2024 IRA limit is $7,000.", 0.97, True),
    (0, "year", "The limit applies to 2024.", 0.95, True),
    (1, "percent", "The match is 50% of your salary.", 0.92, True),
    (2, "age", "Distributions start at age 73.", 0.90, True),
    (2, "dollar", "You should know the limit is $7,000.", 0.99, True),
    (3, "dollar", "The limit is $7,000.", 0.89, False),
    (3, "negation", "You can contribute to a Roth IRA.", 0.40, False),
    (4, "negation", "You should not withdraw early.", 0.98, False),
    (5, "negation", "It’s wise to keep an emergency fund.", 0.96, False),
    (6, "negation", "We RECOMMEND an index fund.", 0.93, False),
    (7, "negation", "Losses in a wash sale are not deductible.", 0.95, True),
    (8, "negation", "A checking account is not an investment.", 0.91, True),
    (9, "negation", "You may want to rebalance yearly.", 0.94, False),
    (10, "negation", "Check your plan documents.", 0.97, False),
    (10, "percent", "Fees above 1% add up.", None, False),
    (11, "age", "Catch up contributions start at age 50.", 0.96, True),
    (11, "year", "The rule changed in 2023.", 0.92, True),
    (12, "negation", "Roth withdrawals of contributions are tax free.",
     0.99, True),
    (13, "dollar", "The HSA limit is $4,150.", 0.95, True),
    (13, "percent", "Index funds charge under 0.1%.", 0.93, True),
]


def messages(question, passages=PASSAGE):
    user = f"Reference passages:\n\n{passages}\n\nQuestion:\n{question}"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def answer(text):
    return [{"role": "assistant", "content": text}]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def pair_rows():
    rows = []
    for qid, kind, orig, entail, _ in PAIRS:
        body = f"Here is what to know. {orig} Plan ahead."
        bad = body.replace(orig, orig.replace("is", "is never"))
        rows.append({"question_id": qid,
                     "prompt": messages(f"Question number {qid}?"),
                     "chosen": answer(body), "rejected": answer(bad),
                     "corruption_type": kind, "original_sentence": orig,
                     "corrupted_sentence": orig + " (changed)",
                     "evidence": PASSAGE, "chunk_id": "c1",
                     "entail_before": entail, "contra_before": 0.01,
                     "entail_after": 0.05, "contra_after": 0.9})
    return rows


def sft_rows():
    rows = []
    for i in range(20):
        text = "Save in a diversified index fund. " * (1 + 5 * (i % 4))
        passages = "" if i % 5 == 0 else PASSAGE
        rows.append({"example_id": i,
                     "prompt": messages(f"Question number {i}?", passages),
                     "completion": answer(text)})
    return rows


def test_short_name():
    assert t.short_name("Qwen/Qwen2.5-1.5B-Instruct") == "1.5b"
    assert t.short_name("Qwen/Qwen2.5-0.5B-Instruct") == "0.5b"
    assert t.short_name("Qwen/Qwen3-14B") == "14b"
    assert t.short_name(STUDENT) == SHORT


def test_filter_pairs():
    pairs = pd.DataFrame(pair_rows())
    kept, stats = t.filter_pairs(pairs)
    want = [p[2] for p in PAIRS if p[4]]
    assert kept["original_sentence"].tolist() == want
    assert stats["pairs_before"] == 20
    assert stats["pairs_after"] == len(want)
    assert stats["drop_reasons"] == {"low_entail_before": 3,
                                     "advice_negation": 5, "both": 0,
                                     "dropped": 8}
    assert stats["by_type"]["negation"] == {"before": 9, "after": 3}
    assert stats["by_type"]["total"] == {"before": 20, "after": 12}


def test_advice_words_match_whole_words():
    df = pd.DataFrame({"corruption_type": ["negation"] * 4 + ["dollar"],
                       "original_sentence": [
                           "Open a checking account.", "It is wise to wait.",
                           "Reconsider later.", "I might want cash.",
                           "You should save $100."]})
    assert t.advice_negation(df).tolist() == [False, True, False, True,
                                              False]


def test_pick_max_length():
    ml, stats = t.pick_max_length([100] * 99 + [5000], "x")
    assert (ml, stats["rows_over_max_length"]) == (256, 1)
    assert t.pick_max_length([257] * 5, "x")[0] == 512
    ml, stats = t.pick_max_length([3000] * 10 + [3500], "x")
    assert (ml, stats["rows_over_max_length"]) == (3072, 1)


def test_split_by_question():
    pairs = pd.DataFrame(pair_rows())
    train, ev, ids = t.split_by_question(pairs)
    again = t.split_by_question(pairs)[2]
    assert ids == again and len(ids) == 1
    assert set(ev["question_id"]) == ids
    assert not set(train["question_id"]) & ids
    assert len(train) + len(ev) == len(pairs)


def run(out, stage, limit=0, check=True, optim=None):
    env = {**os.environ, "TRL_OUT": str(out), "TRL_TAG": "_t",
           "TRL_STAGE": stage, "TRL_STUDENT": STUDENT,
           "TRL_LIMIT": str(limit)}
    env.pop("TRL_OPTIM", None)
    if optim:
        env["TRL_OPTIM"] = optim
    res = subprocess.run([sys.executable, "v4_train.py"],
                         cwd=ROOT / "cluster", env=env, capture_output=True,
                         text=True, check=False)
    print(res.stdout)
    if check:
        assert res.returncode == 0, res.stderr[-3000:]
    return res


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("trl_outputs")
    write_jsonl(out / "sft_t.jsonl", sft_rows())
    write_jsonl(out / "pairs_t.jsonl", pair_rows())
    logs = {s: run(out, s).stdout for s in ["sft", "dpo", "rm"]}
    return out, logs


def model_dir(out, kind):
    return out / f"{kind}_model_t_{SHORT}"


def load_metrics(out, kind):
    with open(model_dir(out, kind) / "metrics.json") as f:
        return json.load(f)


def test_filtered_pairs_file(out_dir):
    out, _ = out_dir
    rows = read_jsonl(out / "pairs_t_filtered.jsonl")
    assert [r["original_sentence"] for r in rows] == [
        p[2] for p in PAIRS if p[4]]
    assert read_jsonl(out / "pairs_t.jsonl") == pair_rows()


def test_sft_stage(out_dir):
    out, logs = out_dir
    m = load_metrics(out, "sft")
    kept = t.filter_pairs(pd.DataFrame(pair_rows()))[0]
    eval_ids = t.split_by_question(kept)[2]
    assert m["train_rows"] == 20 - len(eval_ids)
    assert m["lengths"]["rows_over_max_length"] == 0
    assert m["lengths"]["max_length"] % 256 == 0
    assert m["pair_filter"]["pairs_after"] == 12
    assert "every prepared row matches" in logs["sft"]
    assert "p99" in logs["sft"]
    hist = json.loads((model_dir(out, "sft") / "log_history.json")
                      .read_text())
    assert any("loss" in h for h in hist)
    assert (model_dir(out, "sft") / "config.json").exists()


def test_dpo_stage(out_dir):
    out, logs = out_dir
    m = load_metrics(out, "dpo")
    assert m["base"].endswith(f"sft_model_t_{SHORT}")
    assert m["lengths"]["train_pairs"] + m["lengths"]["eval_pairs"] == 12
    assert "eval_rewards/accuracies" in m["eval"]
    assert "eval_rewards/margins" in m["eval"]
    assert "held out reward accuracy" in logs["dpo"]
    assert (model_dir(out, "dpo") / "log_history.json").exists()
    assert "reference log probs ready for train and eval" in logs["dpo"]


@pytest.mark.parametrize("kind", ["sft", "dpo", "reward"])
def test_default_optimizer_and_memory(out_dir, kind):
    out, _ = out_dir
    m = load_metrics(out, kind)
    assert m["optim"] == "adafactor"
    assert m["optimizer_class"] == "Adafactor"
    assert "peak_gpu_mem_gb" in m
    assert m["peak_gpu_mem_gb"] is None or m["peak_gpu_mem_gb"] > 0


def test_adamw_optimizer(out_dir):
    out, _ = out_dir
    res = run(out, "sft", limit=5, optim="adamw")
    assert "optim adamw" in res.stdout
    m = json.loads((out / f"sft_model_t_{SHORT}_limit5" / "metrics.json")
                   .read_text())
    assert m["optim"] == "adamw"
    assert m["optimizer_class"] == "AdamW"


def test_unknown_optimizer(out_dir):
    out, _ = out_dir
    res = run(out, "sft", limit=2, check=False, optim="sgd")
    assert res.returncode != 0
    assert "unknown TRL_OPTIM sgd" in res.stderr


class FakeData:
    def __init__(self, cols):
        self.column_names = cols


class FakeTrainer:
    def __init__(self, eval_cols, ref_model=None):
        cols = ["prompt_ids", "ref_chosen_logps", "ref_rejected_logps"]
        self.train_dataset = FakeData(cols)
        self.eval_dataset = FakeData(eval_cols)
        self.ref_model = ref_model


def test_check_precompute():
    t.check_precompute(FakeTrainer(["ref_chosen_logps",
                                    "ref_rejected_logps"]))
    with pytest.raises(SystemExit, match="eval split lacks"):
        t.check_precompute(FakeTrainer(["ref_chosen_logps"]))
    with pytest.raises(SystemExit, match="reference model is still"):
        t.check_precompute(FakeTrainer(["ref_chosen_logps",
                                        "ref_rejected_logps"], object()))


def test_rm_stage(out_dir):
    out, logs = out_dir
    m = load_metrics(out, "reward")
    assert 0 <= m["eval"]["eval_accuracy"] <= 1
    assert "held out pairwise accuracy" in logs["rm"]
    assert (model_dir(out, "reward") / "config.json").exists()


def test_rerun_skips(out_dir):
    out, _ = out_dir
    assert "skipping" in run(out, "sft").stdout


def test_dpo_needs_sft(out_dir):
    out, _ = out_dir
    res = run(out, "dpo", limit=3, check=False)
    assert res.returncode != 0
    assert "missing SFT model" in res.stderr


def test_limit_uses_own_dirs(out_dir):
    out, _ = out_dir
    run(out, "sft", limit=4)
    m = json.loads((out / f"sft_model_t_{SHORT}_limit4" / "metrics.json")
                   .read_text())
    assert m["train_rows"] == 4
