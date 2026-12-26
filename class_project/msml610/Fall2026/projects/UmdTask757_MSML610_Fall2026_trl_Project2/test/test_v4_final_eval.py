import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
sys.path.insert(0, str(ROOT))
import v4_final_eval as fe

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
NLI = "cross-encoder/nli-deberta-v3-xsmall"
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "cross-encoder/ms-marco-TinyBERT-L2-v2"
E2E_MODELS = "base_0.5b,base_0.5b_rag,v4_sft_0.5b,v4_dpo_0.5b"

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

QUESTIONS = [
    "How much can I put into my IRA this year?",
    "When do I have to start RMDs from my traditional IRA?",
    "Should I lease or buy a used car for my commute?",
    "Is my money safe at a bank above the insurance limit?",
]

GOOD = ('{"accuracy": 6, "helpfulness": 6, "caution": 6, "missing_info": '
        '6, "contradictions": 1, "reason": "ok"}')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def test_parse_judge_formats():
    want = {"accuracy": 8, "helpfulness": 7, "caution": 6,
            "missing_info": 5, "contradictions": 0, "reason": "fine"}
    texts = [
        json.dumps(want),
        "Here is my grade:\n```json\n" + json.dumps(want) + "\n```\nThanks",
        "<think>hmm {not json}</think>" + json.dumps(want),
        ('{"Accuracy": "8", "Helpfulness and specificity": 7, "caution": '
         '"6/10", "missing information": 5.0, "contradictions": 0, '
         '"reason": "fine",}'),
        ("“accuracy”: 8, “helpfulness”: 7, "
         "caution: 6, missing_info = 5, contradictions: 0, reason: fine"),
    ]
    for t in texts:
        assert fe.parse_judge(t) == want, t


def test_parse_judge_rejects_bad():
    assert fe.parse_judge("The answer is good. Score 8.") is None
    assert fe.parse_judge('{"accuracy": 11, "helpfulness": 7, "caution": 6, '
                          '"missing_info": 5}') is None
    assert fe.parse_judge('{"accuracy": 7.5, "helpfulness": 7, "caution": '
                          '6, "missing_info": 5}') is None
    assert fe.parse_judge('{"accuracy": 7, "helpfulness": 7}') is None
    res = fe.parse_judge('{"accuracy": 7, "helpfulness": 7, "caution": 6, '
                         '"missing_info": 5}')
    assert res["contradictions"] is None and res["reason"] == ""


def test_parse_verdict():
    assert fe.parse_verdict('{"verdict": "False"}') == "False"
    assert fe.parse_verdict('```json\n{"verdict": "unclear."}\n```') == (
        "Unclear")
    assert fe.parse_verdict("True") == "True"
    assert fe.parse_verdict("The verdict is false.") == "False"
    assert fe.parse_verdict("It says true but also false") is None
    assert fe.parse_verdict('{"verdict": "maybe"}') is None


def fake_gen(replies):
    calls = []

    def gen(convs):
        calls.append(convs)
        return replies[len(calls) - 1][:len(convs)]

    return gen, calls


def test_judge_retry():
    items = [{"question_id": i, "question": f"q{i}", "passages": p,
              "answer": f"a{i}"} for i, p in enumerate(["[1] x", "", "y"])]
    first = ["Sure!\n" + GOOD.replace("6", "8"), "I think it is good",
             "garbage"]
    gen, calls = fake_gen([first, [GOOD, "still garbage"]])
    rows = fe.judge_answers(gen, items)
    assert len(calls) == 2 and len(calls[1]) == 2
    assert fe.NO_PASSAGES_NOTE in calls[0][1][0]["content"]
    assert "[1] x" in calls[0][0][0]["content"]
    retry = calls[1][0]
    assert retry[1] == {"role": "assistant", "content": "I think it is good"}
    assert retry[2]["content"] == fe.JUDGE_REMINDER
    assert [x["parse_ok"] for x in rows] == [True, True, False]
    assert [x["retried"] for x in rows] == [False, True, True]
    assert [x["overall"] for x in rows] == [8.0, 6.0, None]
    assert rows[1]["contradictions"] == 1
    assert rows[2]["raw_retry"] == "still garbage"


def test_judge_retry_not_called_when_all_parse():
    items = [{"question_id": 0, "question": "q", "passages": "",
              "answer": "a"}]
    gen, calls = fake_gen([[GOOD]])
    rows = fe.judge_answers(gen, items)
    assert len(calls) == 1 and rows[0]["overall"] == 6.0


def test_quiz_judge_and_log(tmp_path, capsys):
    items = [{"quiz_id": i, "statement": f"s{i}", "gold": g,
              "answer": "x"} for i, g in enumerate([True, False, True])]
    gen, calls = fake_gen([['{"verdict": "True"}', "hmm", "nope"],
                           ['{"verdict": "Unclear"}', "no idea"]])
    rows = fe.judge_quiz(gen, items)
    assert calls[0][1][0]["content"] == fe.QUIZ_JUDGE_PROMPT.format(
        statement="s1", answer="x")
    assert [x["verdict"] for x in rows] == ["True", "Unclear", None]
    assert [x["correct"] for x in rows] == [True, False, False]
    assert [x["gold"] for x in rows] == [True, False, True]
    path = tmp_path / "quizjudge.jsonl"
    write_jsonl(path, rows)
    fe.log_parse("m quiz judge", str(path))
    out = capsys.readouterr().out
    assert "parse failures on first try 2 of 3" in out
    assert "still failed after retry 1" in out


def test_quiz_correct():
    assert fe.quiz_correct("True", True) and fe.quiz_correct("False", False)
    assert not fe.quiz_correct("False", True)
    assert not fe.quiz_correct("True", False)
    assert not fe.quiz_correct("Unclear", True)
    assert not fe.quiz_correct(None, False)


def test_quiz_judge_never_sees_gold():
    replies = [["no verdict here"] * 2, ['{"verdict": "False"}'] * 2]
    seen = []
    for gold in (True, False):
        items = [{"quiz_id": i, "statement": s, "gold": gold,
                  "answer": "I think this is false."}
                 for i, s in enumerate(["Bonds never lose value.",
                                        "Index funds track an index."])]
        gen, calls = fake_gen(replies)
        rows = fe.judge_quiz(gen, items)
        assert len(calls) == 2
        assert [x["correct"] for x in rows] == [not gold] * 2
        seen.append(calls)
    assert seen[0] == seen[1]
    texts = [m["content"] for calls in seen for convs in calls
             for conv in convs for m in conv]
    assert fe.QUIZ_REMINDER in texts
    for t in texts:
        assert "label" not in t.lower() and "gold" not in t.lower()
        assert "correct" not in t.lower()
    assert "gold" not in fe.QUIZ_JUDGE_PROMPT.lower()
    assert "label" not in fe.QUIZ_JUDGE_PROMPT.lower()
    with pytest.raises(KeyError):
        fe.QUIZ_JUDGE_PROMPT.format(statement="s", gold="True")


class FakeApi:
    def __init__(self, gated):
        self.gated = gated

    def model_info(self, name):
        if self.gated == "error":
            raise OSError("offline")
        return type("Info", (), {"gated": self.gated})()


def test_check_not_gated(capsys):
    with pytest.raises(SystemExit) as e:
        fe.check_not_gated("org/judge", FakeApi("manual"))
    assert "gated" in str(e.value) and fe.FALLBACK_JUDGE in str(e.value)
    fe.check_not_gated("org/judge", FakeApi(False))
    fe.check_not_gated("org/judge", FakeApi("error"))
    out = capsys.readouterr().out
    assert "is not gated" in out and "could not check" in out


def test_selected_models():
    specs = fe.model_specs("/o", "b05", "b15")
    assert list(fe.selected_models(specs, "")) == list(specs)
    assert list(fe.selected_models(specs, "v4_sft_1.5b, base_0.5b")) == [
        "base_0.5b", "v4_sft_1.5b"]
    with pytest.raises(SystemExit):
        fe.selected_models(specs, "v9")
    assert specs["v4_dpo_1.5b"].path == "/o/dpo_model_v4_1.5b"
    assert specs["v3_sft_0.5b"].style == "plain"
    assert not fe.model_exists(specs["v4_dpo_1.5b"])
    assert fe.model_exists(specs["base_1.5b_rag"])


def test_read_rows_drops_broken_tail(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"question_id": 0}\n{"question_id": 1}\n{"questi')
    assert [x["question_id"] for x in fe.read_rows(str(path))] == [0, 1]
    fe.append_rows(str(path), [{"question_id": 2}])
    assert [x["question_id"] for x in read_jsonl(path)] == [0, 1, 2]


def test_sign_test():
    assert fe.sign_test(0, 0) == 1.0
    assert fe.sign_test(5, 5) == 1.0
    assert fe.sign_test(10, 0) == 2 / 1024
    assert fe.sign_test(0, 10) == 2 / 1024
    assert fe.sign_test(8, 1) == 2 * 10 / 512
    assert math.isclose(fe.sign_test(8, 2), 0.109375)
    assert math.isclose(fe.sign_test(60, 40), 0.056887, abs_tol=1e-6)


def test_bootstrap_ci():
    vals = [5, 6, 7, 8, None, 6, 7, 5, 9, 4, 6]
    m, lo, hi = fe.bootstrap_ci(vals)
    assert m == pytest.approx(6.3)
    assert (m, lo, hi) == fe.bootstrap_ci(vals)
    assert lo < m < hi and 5.0 < lo and hi < 7.6
    assert fe.bootstrap_ci([7] * 5) == (7.0, 7.0, 7.0)
    assert all(math.isnan(x) for x in fe.bootstrap_ci([None]))
    x = np.random.default_rng(0).normal(5, 2, 400)
    m, lo, hi = fe.bootstrap_ci(list(x))
    half = 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    assert lo == pytest.approx(m - half, abs=0.04)
    assert hi == pytest.approx(m + half, abs=0.04)


def test_compare():
    a = {0: 7.0, 1: 5.0, 2: 6.0, 3: None, 4: 8.0}
    b = {0: 6.0, 1: 5.0, 2: 6.5, 3: 4.0, 5: 1.0}
    assert fe.compare(a, b) == {"wins": 1, "ties": 1, "losses": 1,
                                "p": 1.0}


def test_nli_answer_labels_and_no_passages():
    class FakeNLI:
        def n_tokens(self, text):
            return len(text.split())

        def windows(self, key, header, text):
            return [f"{key}a", f"{key}b"]

        def score(self, premises, hypotheses):
            table = {("0a", "$7,000"): (0.9, 0.0), ("0b", "$7,000"): (0.1,
                                                                    0.2),
                     ("0a", "$9,000"): (0.1, 0.5), ("0b", "$9,000"): (0.2,
                                                                    0.85)}
            out = []
            for p, h in zip(premises, hypotheses):
                key = "$7,000" if "$7,000" in h else "$9,000" if (
                    "$9,000" in h) else None
                e, c = table.get((p, key), (0.3, 0.3))
                out.append({"entail": e, "contra": c})
            return out

    chunks = pd.DataFrame([{"chunk_id": 0, "header": "h", "text": "t"}])
    chunks = chunks.set_index("chunk_id", drop=False)
    answer = ("You can put up to $7,000 into your IRA for 2024. The other "
              "limit is $9,000 for this year. Save $5,000 for a rainy day "
              "in cash.")
    x = {"question_id": 3, "answer": answer, "chunk_ids": [0]}
    res = fe.nli_answer(FakeNLI(), chunks, x)
    assert res["has_passages"] and res["n_candidates"] == 3
    assert [s["label"] for s in res["sentences"]] == [
        "supported", "contradicted", "neither"]
    assert res["sentences"][1]["contra"] == 0.85
    none = fe.nli_answer(FakeNLI(), chunks, {**x, "chunk_ids": []})
    assert not none["has_passages"] and none["n_candidates"] == 3
    assert none["n_supported"] == none["n_neither"] == 0
    stats = fe.nli_stats([res, res, none])
    assert stats["nli_candidates_per_answer"] == 3
    assert stats["nli_supported_pct"] == pytest.approx(100 / 3)
    assert stats["nli_contradicted_pct"] == pytest.approx(100 / 3)
    assert stats["nli_answers_no_passages"] == 1
    assert stats["nli_candidates_no_passages"] == 3


def run_stage(out, stage, limit=0, extra=None):
    env = {**os.environ, "TRL_OUT": str(out), "TRL_STAGE": stage,
           "TRL_LIMIT": str(limit), "TRL_BASE_0_5B": TINY,
           "TRL_BASE_1_5B": TINY, "TRL_JUDGE": TINY, "TRL_NLI": NLI,
           "TRL_EMBED": EMBED, "TRL_RERANK": RERANK,
           "TRL_MIN_RERANK": "0.5", "TRL_MAX_NEW": "12",
           "TRL_JUDGE_TOKENS": "12", "TRL_QUIZ_JUDGE_TOKENS": "6",
           "TRL_GEN_BATCH": "2", "TRL_JUDGE_BATCH": "2", "TRL_CHUNK": "2",
           "TRL_DELETE_JUDGE": "0", "TRL_MODELS": E2E_MODELS,
           **(extra or {})}
    res = subprocess.run([sys.executable, "v4_final_eval.py"],
                         cwd=ROOT / "cluster", env=env, capture_output=True,
                         text=True, check=False)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    print(res.stdout)
    return res.stdout


def fake_scores(v, subs=None):
    subs = subs or [v] * 4
    return {"overall": float(np.mean(subs)),
            **dict(zip(fe.SCORE_KEYS, subs)), "contradictions": 0,
            "reason": "r", "parse_ok": True, "retried": False}


def test_summary_math(tmp_path):
    d = tmp_path / "final_v4"
    n = 10
    write_jsonl(d / "passages.jsonl",
                [{"question_id": i, "question": f"Question {i}?",
                  "passages": "[1] H\nbody" if i < 9 else "",
                  "chunk_ids": [0] if i < 9 else []} for i in range(n)])
    gold = [True, False, True, False]
    write_jsonl(d / "quiz_passages.jsonl",
                [{"quiz_id": i, "statement": f"s{i}", "gold": g,
                  "passages": ""} for i, g in enumerate(gold)])
    overall = {"base_0.5b": [5] * 10,
               "base_0.5b_rag": [6] * 8 + [5, 4],
               "v4_sft_0.5b": [7] * 10}
    for name, sc in overall.items():
        text = ["Consult a financial advisor before you buy.",
                "Buy a broad index fund now."]
        write_jsonl(d / f"answers_{name}.jsonl",
                    [{"question_id": i, "answer": text[i % 2],
                      "truncated": i == 0} for i in range(n)])
        subs = [8, 6, 7, 7] if name == "v4_sft_0.5b" else None
        write_jsonl(d / f"judge_{name}.jsonl",
                    [{"question_id": i, **fake_scores(s, subs)}
                     for i, s in enumerate(sc)])
    verdicts = ["True", "False", "Unclear", None]
    write_jsonl(d / "quizjudge_v4_sft_0.5b.jsonl",
                [{"quiz_id": i, "gold": g, "verdict": v,
                  "correct": v == str(g), "parse_ok": v is not None,
                  "retried": v is None}
                 for i, (g, v) in enumerate(zip(gold, verdicts))])
    write_jsonl(d / "nli_v4_sft_0.5b.jsonl",
                [{"question_id": i, "has_passages": i < 9,
                  "n_candidates": 2 if i < 9 else 3,
                  "n_supported": 1 if i < 9 else 0, "n_contradicted": 0,
                  "n_neither": 1 if i < 9 else 0} for i in range(n)])
    out = run_stage(tmp_path, "summarize", extra={"TRL_MODELS": ""})
    assert "skip v3_dpo_0.5b: answers missing" in out
    df = pd.read_csv(d / "summary.csv").set_index("model")
    assert list(df.index) == list(overall)
    sft, rag = df.loc["v4_sft_0.5b"], df.loc["base_0.5b_rag"]
    assert sft["overall_mean"] == 7.0 and sft["accuracy_mean"] == 8.0
    assert sft["overall_lo"] == sft["overall_hi"] == 7.0
    assert rag["overall_mean"] == pytest.approx(5.7)
    assert rag["overall_lo"] < 5.7 < rag["overall_hi"]
    assert (rag["vs_base_wins"], rag["vs_base_ties"],
            rag["vs_base_losses"]) == (8, 1, 1)
    assert rag["vs_base_p"] == pytest.approx(2 * 10 / 512)
    assert (sft["vs_rag_base_wins"], sft["vs_rag_base_losses"]) == (10, 0)
    assert sft["vs_rag_base_p"] == pytest.approx(2 / 1024)
    assert sft["vs_rag_base"] == "base_0.5b_rag"
    assert np.isnan(df.loc["base_0.5b", "vs_base_wins"])
    assert sft["quiz_pct"] == 50.0 and sft["quiz_unclear"] == 1
    assert sft["quiz_parse_failures"] == 1
    assert np.isnan(rag["quiz_pct"])
    assert sft["nli_supported_pct"] == 50.0
    assert sft["nli_contradicted_pct"] == 0.0
    assert sft["nli_candidates_per_answer"] == 2.0
    assert sft["nli_answers_no_passages"] == 1
    assert sft["nli_candidates_no_passages"] == 3
    assert sft["disclaimer_rate"] == 0.5 and sft["truncated_rate"] == 0.1
    assert sft["mean_words"] == pytest.approx(6.5)
    md = (d / "summary.md").read_text()
    assert "7.00 [7.00, 7.00]" in md and "8/1/1 (p=0.0391)" in md
    ex = (d / "examples.md").read_text()
    assert ex.count("## Question") == 10
    assert ex.count("(not available)") == 30
    assert "<b>5.00 / 5 / 5 / 5 / 5</b>" in ex


def make_corpus(out):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("rank_bm25")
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


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    out = tmp_path_factory.mktemp("trl_outputs")
    make_corpus(out)
    write_jsonl(out / "test_questions.jsonl",
                [{"question_id": 10 + i, "category": "c", "question": q}
                 for i, q in enumerate(QUESTIONS)])
    from transformers import AutoModelForCausalLM, AutoTokenizer

    AutoModelForCausalLM.from_pretrained(TINY).save_pretrained(
        out / "sft_model_v4_0.5b")
    AutoTokenizer.from_pretrained(TINY).save_pretrained(
        out / "sft_model_v4_0.5b")
    logs = {s: run_stage(out, s, limit=3)
            for s in ["retrieve", "generate"]}
    return out, out / "final_v4_limit3", logs


def test_e2e_retrieve(e2e):
    out, d, logs = e2e
    rows = read_jsonl(d / "passages.jsonl")
    assert [x["question_id"] for x in rows] == [10, 11, 12]
    for x in rows:
        assert len(x["all_chunk_ids"]) == fe.K
        assert set(x["chunk_ids"]) <= set(x["all_chunk_ids"])
        assert all(s >= 0.5 for s in x["scores"])
        assert bool(x["passages"]) == bool(x["chunk_ids"])
    assert 0 in rows[0]["chunk_ids"]
    quiz = read_jsonl(d / "quiz_passages.jsonl")
    assert [x["quiz_id"] for x in quiz] == [0, 1, 2]
    assert "quiz statements: 3 items" in logs["retrieve"]
    assert "already saved" in run_stage(out, "retrieve", limit=3)


def test_e2e_generate_and_resume(e2e):
    out, d, logs = e2e
    assert ("skip v4_dpo_0.5b: " + str(out / "dpo_model_v4_0.5b")
            + " does not exist yet") in logs["generate"]
    assert "v4_sft_0.5b: loading" in logs["generate"]
    for name in ["base_0.5b", "base_0.5b_rag", "v4_sft_0.5b"]:
        rows = read_jsonl(d / f"answers_{name}.jsonl")
        assert sorted(x["question_id"] for x in rows) == [10, 11, 12]
        assert all(x["n_tokens"] <= 12 for x in rows)
        quiz = read_jsonl(d / f"quiz_{name}.jsonl")
        assert sorted(x["quiz_id"] for x in quiz) == [0, 1, 2]
        assert quiz[0]["gold"] is True and quiz[0]["statement"]
    assert not (d / "answers_v4_dpo_0.5b.jsonl").exists()
    again = run_stage(out, "generate", limit=3)
    assert "base_0.5b: answers and quiz already complete" in again
    assert "loading" not in again
    path = d / "answers_base_0.5b.jsonl"
    keep = path.read_text().splitlines()[:2]
    other = (d / "answers_v4_sft_0.5b.jsonl").read_text()
    path.write_text("\n".join(keep) + '\n{"question_id": 1')
    again = run_stage(out, "generate", limit=3)
    assert "dropped 1 broken lines" in again
    assert "base_0.5b answers: todo 1 of 3" in again
    assert "base_0.5b quiz: todo 0 of 3" in again
    assert "v4_sft_0.5b: answers and quiz already complete" in again
    assert len(read_jsonl(path)) == 3
    assert (d / "answers_v4_sft_0.5b.jsonl").read_text() == other


def test_e2e_judge_nli_summarize(e2e):
    out, d, _ = e2e
    log = run_stage(out, "judge", limit=3)
    assert "is not gated" in log or "could not check gating" in log
    for name in ["base_0.5b", "base_0.5b_rag", "v4_sft_0.5b"]:
        rows = read_jsonl(d / f"judge_{name}.jsonl")
        assert sorted(x["question_id"] for x in rows) == [10, 11, 12]
        assert f"{name} judge: parse failures on first try" in log
        bad = [x for x in rows if not x["parse_ok"]]
        assert all(x["retried"] and x["raw_retry"] is not None
                   and x["overall"] is None for x in bad)
        assert len(read_jsonl(d / f"quizjudge_{name}.jsonl")) == 3
    assert "skip v4_dpo_0.5b" in log
    assert "judge: nothing to do" in run_stage(out, "judge", limit=3)
    passages = {x["question_id"]: x
                for x in read_jsonl(d / "passages.jsonl")}
    answer = ("For 2024, you can contribute up to $7,000 to your IRAs [1]. "
              "Keep 20% of your savings in cash for emergencies.")
    write_jsonl(d / "answers_base_0.5b_rag.jsonl",
                [{"question_id": q, "answer": answer, "n_tokens": 1,
                  "truncated": False} for q in passages])
    log = run_stage(out, "nli", limit=3)
    rows = {x["question_id"]: x
            for x in read_jsonl(d / "nli_base_0.5b_rag.jsonl")}
    assert set(rows) == {10, 11, 12}
    for q, x in rows.items():
        assert x["has_passages"] == bool(passages[q]["chunk_ids"])
        assert x["n_candidates"] == 2
        assert (x["n_supported"] + x["n_contradicted"] + x["n_neither"]
                == (2 if x["has_passages"] else 0))
    first = rows[10]["sentences"][0]
    assert first["entail"] >= fe.SUPPORT and first["label"] == "supported"
    log = run_stage(out, "summarize", limit=3)
    df = pd.read_csv(d / "summary.csv")
    assert df["model"].tolist() == ["base_0.5b", "base_0.5b_rag",
                                    "v4_sft_0.5b"]
    assert (df["quiz_n"] == 3).all()
    assert ((df["judge_failures"] >= 0) & (df["judge_failures"] <= 3)).all()
    assert (d / "summary.md").exists()
    ex = (d / "examples.md").read_text()
    assert ex.count("## Question") == 3
