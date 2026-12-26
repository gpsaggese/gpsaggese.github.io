import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag_utils as r

TEACHER = "trl-internal-testing/tiny-Qwen3ForCausalLM"
NLI = "cross-encoder/nli-deberta-v3-xsmall"
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "cross-encoder/ms-marco-TinyBERT-L2-v2"

CHUNKS = [
    ("IRS: Pub 590-A > Contribution limits",
     ("For 2024, the most that can be contributed to all of your traditional "
      "and Roth IRAs is the smaller of $7,000 or your taxable compensation "
      "for the year.")),
    ("IRS: Pub 590-B > Required minimum distributions",
     ("You must begin taking required minimum distributions from your "
      "traditional IRA by April 1 of the year after the year in which you "
      "reach age 73.")),
    ("IRS: Pub 550 > Wash sales",
     ("You cannot deduct losses from sales or trades of stock or securities "
      "in a wash sale. A wash sale occurs when you buy substantially "
      "identical stock within 30 days before or after the sale.")),
    ("FDIC: Deposit insurance",
     ("The standard deposit insurance amount is $250,000 per depositor, per "
      "insured bank, for each account ownership category.")),
    ("IRS: Pub 969 > Health savings accounts",
     ("You must be covered by a high deductible health plan to contribute to "
      "an HSA. Distributions used for qualified medical expenses are tax "
      "free.")),
    ("Saylor: Emergency funds",
     ("Most advisors suggest keeping three to six months of living expenses "
      "in an emergency fund held in a liquid, insured account.")),
]

ANSWERS = {
    "dollar": "For 2024, you can contribute up to $7,000 to your IRAs [1]. "
              "Start early.",
    "age": "- **RMDs:** You must start required minimum distributions from "
           "a traditional IRA after you reach age 73.",
    "negation": "If you buy substantially identical stock within 30 days "
                "after the sale, you cannot deduct the loss.",
    "unverified": "You can deduct up to $50,000 of credit card interest "
                  "each year.",
    "not_dropped": "Deposits of more than $100,000 per depositor can be "
                   "insured at one bank.",
}

QUESTIONS = [
    "How much can I put into my IRA this year?",
    "When do I have to start RMDs from my traditional IRA?",
    "Should I lease or buy a used car for my commute?",
    "Is my money safe at a bank above the insurance limit?",
]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def make_corpus(out):
    pytest.importorskip("sentence_transformers")
    import numpy as np
    from sentence_transformers import SentenceTransformer

    rows = [{"source": h.split(":")[0], "license": "test", "url": "u",
             "title": h, "section": h, "header": f"[{h}]", "text": t,
             "time_sensitive": "$" in t, "chunk_id": i}
            for i, (h, t) in enumerate(CHUNKS)]
    write_jsonl(out / "rag" / "chunks.jsonl", rows)
    emb = SentenceTransformer(EMBED).encode(
        [x["header"] + "\n" + x["text"] for x in rows],
        normalize_embeddings=True)
    np.save(out / "rag" / "embeddings.npy", emb)
    return rows


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("trl_outputs")
    rows = make_corpus(out)
    write_jsonl(out / "sft_v3.jsonl",
                [{"example_id": i, "question": q, "answer": "draft"}
                 for i, q in enumerate(QUESTIONS)])
    write_jsonl(out / "test_questions.jsonl",
                [{"question_id": 0, "question": QUESTIONS[3]}])
    ids = [[0, 1, 5], [1, 0, 2], [5, 2, 4], [3, 5, 0]]
    import pandas as pd

    chunks = pd.DataFrame(rows).set_index("chunk_id", drop=False)
    write_jsonl(out / "data_t" / "passages.jsonl",
                [{"example_id": i, "chunk_ids": c,
                  "passages": r.format_passages(chunks.loc[c])}
                 for i, c in enumerate(ids)])
    return out


def run_stage(out, tag, stage, shards=1, shard=0):
    env = {**os.environ, "TRL_OUT": str(out), "TRL_TAG": tag,
           "TRL_STAGE": stage, "TRL_TEACHER": TEACHER, "TRL_NLI": NLI,
           "TRL_EMBED": EMBED, "TRL_RERANK": RERANK,
           "TRL_MIN_RERANK": "0.5", "TRL_WRITE_BATCH": "2",
           "TRL_NUM_SHARDS": str(shards), "SLURM_ARRAY_TASK_ID": str(shard)}
    res = subprocess.run([sys.executable, "v4_build_data.py"],
                         cwd=ROOT / "cluster", env=env, capture_output=True,
                         text=True, check=False)
    assert res.returncode == 0, res.stderr[-3000:]
    print(res.stdout)
    return res.stdout


def test_corruption_rules():
    assert r.corrupt_sentence("The limit is $7,000, not more.") == (
        "The limit is $8,800, not more.", "dollar")
    assert r.corrupt_sentence("The extra tax is 10% of it.")[1] == "percent"
    assert r.corrupt_sentence("Withdraw after age 59 1/2 freely.") == (
        "Withdraw after age 55 freely.", "age")
    assert r.corrupt_sentence("At age 73, take RMDs.")[0] == (
        "At age 70, take RMDs.")
    assert r.corrupt_sentence("Since 2010, anyone may convert.")[1] == "year"
    assert r.corrupt_sentence("Qualified withdrawals are tax-free.") == (
        "Qualified withdrawals are taxable.", "negation")
    assert r.corrupt_sentence("Employers must offer it.")[0] == (
        "Employers do not have to offer it.")
    assert r.corrupt_sentence("You cannot deduct it.")[0] == (
        "You can deduct it.")
    assert r.corrupt_sentence("Hold it for a while.") is None


def test_split_and_clean():
    text = "The U.S. Treasury sells I bonds. Buy them online [2].\n- Next."
    assert r.split_sentences(text) == [
        "The U.S. Treasury sells I bonds.", "Buy them online [2].", "- Next."]
    assert r.clean_sentence("- **Tip:** Save $5 [1].") == "Tip: Save $5."


def test_write_stage(out_dir):
    log = run_stage(out_dir, "_t", "write")
    rows = read_jsonl(out_dir / "data_t" / "rerank.jsonl")
    written = [w for p in sorted(
        (out_dir / "data_t" / "written").glob("*.jsonl"))
        for w in read_jsonl(p)]
    assert "dropped test questions 1" in log
    assert len(written) == 3
    assert QUESTIONS[3] not in [w["question"] for w in written]
    scores = {x["example_id"]: x for x in rows}
    for w in written:
        s = scores[w["example_id"]]
        kept = [c for c, v in zip(s["all_chunk_ids"], s["all_scores"])
                if v >= 0.5]
        assert w["chunk_ids"] == kept
        assert bool(w["passages"]) == bool(kept)
        assert "<think>" not in w["answer"]
    assert "questions with 0 passages" in log


@pytest.fixture(scope="module")
def pair_run(out_dir):
    rows = [{"example_id": i, "question": f"question {k}",
             "passages": "[1] [IRS: test]\nsome text", "chunk_ids": [0],
             "scores": [0.9], "answer": a, "n_tokens": 30}
            for i, (k, a) in enumerate(ANSWERS.items())]
    write_jsonl(out_dir / "data_p" / "written" / "chunk_00000.jsonl", rows)
    logs = [run_stage(out_dir, "_p", s)
            for s in ("verify", "corrupt", "assemble")]
    return logs, read_jsonl(out_dir / "pairs_p.jsonl")


def test_verify_and_pairs(out_dir, pair_run):
    logs, pairs = pair_run
    ver = read_jsonl(out_dir / "data_p" / "verified" / "chunk_00000.jsonl")
    by_id = {v["example_id"]: v["candidates"] for v in ver}
    keys = list(ANSWERS)
    assert not any(c["verified"] for c in by_id[keys.index("unverified")])
    for k in ("dollar", "age", "negation", "not_dropped"):
        assert any(c["verified"] for c in by_id[keys.index(k)]), k
    types = {p["question_id"]: p["corruption_type"] for p in pairs}
    assert types == {keys.index("dollar"): "dollar",
                     keys.index("age"): "age",
                     keys.index("negation"): "negation"}
    rejects = read_jsonl(out_dir / "data_p" / "corrupt_rejects.jsonl")
    assert "entailment_not_dropped" in [x["reason"] for x in rejects]
    for p in pairs:
        chosen = p["chosen"][0]["content"]
        rejected = p["rejected"][0]["content"]
        assert p["original_sentence"] in chosen
        assert p["corrupted_sentence"] in rejected
        assert chosen.replace(p["original_sentence"],
                              p["corrupted_sentence"]) == rejected
        assert p["entail_before"] >= 0.8 and p["contra_before"] < 0.1
        assert p["entail_after"] < 0.3
        assert p["prompt"][0]["content"] == r.RAG_SYSTEM_PROMPT
    sft = read_jsonl(out_dir / "sft_p.jsonl")
    assert len(sft) == len(ANSWERS)
    samples = (out_dir / "data_p" / "samples.txt").read_text()
    assert "CORRUPTED:" in samples and "FULL ANSWER" in samples
    assert "pairs by corruption type" in logs[2]


def test_dollar_order():
    s = "The base limit is $7,000, or $8,000 if you are 50 or older."
    assert r.stable_flip(s)
    assert r.try_corrupt(s) == (
        ("The base limit is $5,600, or $8,000 if you are 50 or older.",
         "dollar"), None)
    s = ("The $7,000 limit sits between the $6,000 and $8,000 limits of "
         "other years.")
    assert r.try_corrupt(s) == (None, "order_broken")
    s = "You can give $7,000 and your spouse can also give $7,000 this year."
    assert r.try_corrupt(s) == (None, "order_broken")
    assert r.corrupt_sentence(s) is None
    assert r.try_corrupt("Keep $500 in checking and $5 million in stocks.")[
        0][0] == "Keep $400 in checking and $5 million in stocks."
    assert r.money_values("Save $2.5 million or $40k.") == [2.5e6, 4e4]


class FakeNLI:
    def __init__(self, entail):
        self.entail = entail

    def n_tokens(self, text):
        return len(text.split())

    def windows(self, key, header, text):
        return [header + "\n" + text]

    def score(self, premises, hypotheses):
        return [{"entail": self.entail, "contra": 0.0} for _ in premises]


class FakeRetriever:
    def __init__(self, text):
        import pandas as pd

        self.hits = pd.DataFrame([{"chunk_id": 0, "header": "[IRS]",
                                   "text": text}])

    def search(self, query, k=4):
        return self.hits


def test_year_mismatch():
    assert r.year_mismatch("For 2023, the limit is $6,500.",
                           "For 2024, the limit is $7,000.")
    assert not r.year_mismatch("For 2024, the limit is $7,000.",
                               "In 2023 and 2024 the limit was $7,000.")
    assert not r.year_mismatch("For 2024, the limit is $7,000.",
                               "The limit is $7,000.")
    assert not r.year_mismatch("The limit is $2,025 today.", "For 2024")
    assert not r.year_mismatch("In 1999 the limit was $2,000.", "For 2024")
    answer = ("For 2023, you can contribute up to $7,000 to your IRA. "
              "You can contribute up to $7,000 to your IRA each year.")
    rows = r.verify_answer(answer, FakeRetriever(
        "For 2024, you can contribute up to $7,000 to your IRAs."),
        FakeNLI(0.95))
    assert [(x["verified"], x["reason"]) for x in rows] == [
        (False, "year_mismatch"), (True, "")]
    rows = r.verify_answer(answer, FakeRetriever("No limits here at all."),
                           FakeNLI(0.2))
    assert [x["reason"] for x in rows] == ["not_entailed"] * 2


def test_order_broken_in_corrupt_answer():
    sent = "You can give $7,000 and your spouse can also give $7,000 now."
    v = [{"sentence": sent, "window": "w", "chunk_id": 0, "entail": 0.9,
          "contra": 0.0}]
    pairs, why = r.corrupt_answer(sent, v, FakeNLI(0.1))
    assert pairs == [] and why == ["order_broken"]


SHARD_QUESTIONS = QUESTIONS + [
    "How big should my emergency fund be?",
    "Can I contribute to an HSA without a high deductible plan?",
    "What is a wash sale?",
    "How much does the FDIC insure per bank?",
    "Do I pay tax on HSA withdrawals for medical bills?",
    "At what age do RMDs begin?",
]
FACTS = list(ANSWERS.values()) + [
    "The base limit is $7,000, or $8,000 if you are 50 or older.",
    "For 2023, you can contribute up to $7,000 to your IRAs.",
]


def read_dir(path):
    return [x for p in sorted(path.glob("chunk_*.jsonl"))
            for x in read_jsonl(p)]


def by_id(rows, skip=()):
    return {x["example_id"]: {k: v for k, v in x.items() if k not in skip}
            for x in rows}


def set_answers(path):
    for p in sorted(path.glob("chunk_*.jsonl")):
        rows = read_jsonl(p)
        for x in rows:
            x["answer"] = FACTS[x["example_id"] % len(FACTS)]
        write_jsonl(p, rows)


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("trl_shards")
    make_corpus(out)
    write_jsonl(out / "sft_v3.jsonl",
                [{"example_id": 100 + i, "question": q, "answer": "draft"}
                 for i, q in enumerate(SHARD_QUESTIONS)])
    write_jsonl(out / "test_questions.jsonl",
                [{"question_id": 0, "question": SHARD_QUESTIONS[3]}])
    logs = {}
    for tag, n in (("_one", 1), ("_two", 2)):
        for stage in ("retrieve", "write"):
            for s in range(n):
                logs[tag, stage, s] = run_stage(out, tag, stage, n, s)
        for s in range(n):
            sub = "written" + ("" if n == 1 else f"_shard{s}of2")
            set_answers(out / f"data{tag}" / sub)
        for stage in ("verify", "corrupt"):
            for s in range(n):
                logs[tag, stage, s] = run_stage(out, tag, stage, n, s)
        logs[tag, "assemble", 0] = run_stage(out, tag, "assemble", n)
    return out, logs


def test_shards_split_rows(shard_dir):
    out, logs = shard_dir
    d = out / "data_two"
    ids = [read_jsonl(d / f"passages_shard{s}of2.jsonl") for s in (0, 1)]
    assert [x["example_id"] for x in ids[0]] == [100, 102, 104, 106, 108]
    assert [x["example_id"] for x in ids[1]] == [101, 103, 105, 107, 109]
    assert "shard 1 of 2 rows 5" in logs["_two", "retrieve", 1]
    assert "dropped test questions 1" in logs["_two", "write", 1]
    assert "dropped test questions 0" in logs["_two", "write", 0]
    for s in (0, 1):
        for sub in ("written", "verified"):
            assert read_dir(d / f"{sub}_shard{s}of2")
        assert (d / f"corrupt_shard{s}of2.jsonl").exists()
        assert (d / f"corrupt_rejects_shard{s}of2.jsonl").exists()
    log = run_stage(out, "_two", "write", 2, 0)
    assert "teacher on" not in log


def test_shards_match_one_run(shard_dir):
    out, logs = shard_dir
    one, two = out / "data_one", out / "data_two"
    merged = [x for s in (0, 1)
              for x in read_jsonl(two / f"passages_shard{s}of2.jsonl")]
    assert by_id(merged) == by_id(read_jsonl(one / "passages.jsonl"))
    merged = [x for s in (0, 1)
              for x in read_jsonl(two / f"rerank_shard{s}of2.jsonl")]
    assert by_id(merged) == by_id(read_jsonl(one / "rerank.jsonl"))
    for sub in ("written", "verified"):
        merged = [x for s in (0, 1)
                  for x in read_dir(two / f"{sub}_shard{s}of2")]
        skip = ("n_tokens",)
        assert by_id(merged, skip) == by_id(read_dir(one / sub), skip)
    for name in ("sft", "pairs"):
        a = read_jsonl(out / f"{name}_one.jsonl")
        b = read_jsonl(out / f"{name}_two.jsonl")
        assert a == b and a, name
    pairs = read_jsonl(out / "pairs_one.jsonl")
    assert [p["question_id"] for p in pairs] == sorted(
        p["question_id"] for p in pairs)
    log_a = logs["_one", "assemble", 0].replace("_one", "")
    log_b = logs["_two", "assemble", 0].replace("_two", "")
    assert log_a == log_b
    assert "rejections by reason" in log_a


def test_assemble_needs_all_shards(shard_dir):
    out, _ = shard_dir
    path = out / "data_two" / "corrupt_shard1of2.jsonl"
    keep = path.read_text()
    path.unlink()
    env = {**os.environ, "TRL_OUT": str(out), "TRL_TAG": "_two",
           "TRL_STAGE": "assemble", "TRL_NUM_SHARDS": "2"}
    res = subprocess.run([sys.executable, "v4_build_data.py"],
                         cwd=ROOT / "cluster", env=env, capture_output=True,
                         text=True, check=False)
    path.write_text(keep)
    assert res.returncode != 0
    assert "shards not finished: [1]" in res.stderr
