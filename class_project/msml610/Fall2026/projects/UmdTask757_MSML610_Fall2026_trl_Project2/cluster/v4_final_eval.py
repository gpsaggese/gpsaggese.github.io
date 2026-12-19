import gc
import html
import json
import math
import os
import re
import subprocess
import sys
from collections import namedtuple
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
STAGE = os.environ.get("TRL_STAGE", "retrieve")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
JUDGE = os.environ.get("TRL_JUDGE", "microsoft/phi-4")
FALLBACK_JUDGE = "ibm-granite/granite-3.3-8b-instruct"
NLI_MODEL = os.environ.get("TRL_NLI",
                           "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
EMBED = os.environ.get("TRL_EMBED", r.EMBED_MODEL)
RERANK = os.environ.get("TRL_RERANK", r.RERANK_MODEL)
MIN_RERANK = float(os.environ.get("TRL_MIN_RERANK", "0.05"))
K = int(os.environ.get("TRL_K", "4"))
BASE_05 = os.environ.get("TRL_BASE_0_5B", "Qwen/Qwen2.5-0.5B-Instruct")
BASE_15 = os.environ.get("TRL_BASE_1_5B", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW = int(os.environ.get("TRL_MAX_NEW", "700"))
GEN_BATCH = int(os.environ.get("TRL_GEN_BATCH", "32"))
JUDGE_BATCH = int(os.environ.get("TRL_JUDGE_BATCH", "8"))
JUDGE_TOKENS = int(os.environ.get("TRL_JUDGE_TOKENS", "300"))
QUIZ_JUDGE_TOKENS = int(os.environ.get("TRL_QUIZ_JUDGE_TOKENS", "40"))
DELETE_JUDGE = os.environ.get("TRL_DELETE_JUDGE", "1") == "1"
CHUNK = int(os.environ.get("TRL_CHUNK", "32"))
SUPPORT = r.VERIFY_ENTAIL
CONTRA = 0.8
SEED = 42
RESAMPLES = 2000
N_EXAMPLES = 10
EXAMPLE_MODELS = ["base_0.5b", "v3_dpo_0.5b", "v4_sft_1.5b", "v4_dpo_1.5b"]
SCORE_KEYS = ["accuracy", "helpfulness", "caution", "missing_info"]
VERDICTS = ["True", "False", "Unclear"]
DIR = f"{OUT}/final_v4" + (f"_limit{LIMIT}" if LIMIT else "")

Spec = namedtuple("Spec", "path style size local")


def model_specs(out=OUT, base05=BASE_05, base15=BASE_15):
    def local(sub, style, size):
        return Spec(f"{out}/{sub}", style, size, True)

    return {
        "base_0.5b": Spec(base05, "plain", "0.5b", False),
        "base_0.5b_rag": Spec(base05, "rag", "0.5b", False),
        "v3_sft_0.5b": local("sft_model_v3", "plain", "0.5b"),
        "v3_dpo_0.5b": local("dpo_model_v3", "plain", "0.5b"),
        "v4_sft_0.5b": local("sft_model_v4_0.5b", "rag", "0.5b"),
        "v4_dpo_0.5b": local("dpo_model_v4_0.5b", "rag", "0.5b"),
        "base_1.5b_rag": Spec(base15, "rag", "1.5b", False),
        "v4_sft_1.5b": local("sft_model_v4_1.5b", "rag", "1.5b"),
        "v4_dpo_1.5b": local("dpo_model_v4_1.5b", "rag", "1.5b"),
    }


def selected_models(specs, names=None):
    names = os.environ.get("TRL_MODELS", "") if names is None else names
    want = [n.strip() for n in names.split(",") if n.strip()]
    bad = [n for n in want if n not in specs]
    if bad:
        sys.exit(f"unknown model names {bad}; choose from {list(specs)}")
    return {n: s for n, s in specs.items() if not want or n in want}


def model_exists(spec):
    return not spec.local or os.path.exists(f"{spec.path}/config.json")


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = f.read().splitlines()
    rows, broken = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken += 1
    if broken:
        print(f"dropped {broken} broken lines from {path}", flush=True)
        with open(path, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
    return rows


def append_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)


def rows_by_id(path, key):
    return {x[key]: x for x in read_rows(path)}


def is_complete(path, key, ids):
    return set(ids) <= set(rows_by_id(path, key))


def run_chunks(path, key, items, fn, label):
    done = set(rows_by_id(path, key))
    todo = [x for x in items if x[key] not in done]
    print(f"{label}: todo {len(todo)} of {len(items)}", flush=True)
    for s in range(0, len(todo), CHUNK):
        part = todo[s:s + CHUNK]
        append_rows(path, fn(part))
        print(f"{label}: wrote {s + len(part)} of {len(todo)}", flush=True)
    return len(todo)


def load_test(out=OUT, limit=LIMIT):
    test = u.load_jsonl(f"{out}/test_questions.jsonl")
    test = test.head(limit) if limit else test
    return test[["question_id", "question"]].reset_index(drop=True)


def load_quiz(limit=LIMIT):
    quiz = u.QUIZ[:limit] if limit else u.QUIZ
    return [{"quiz_id": i, "statement": s, "gold": bool(g)}
            for i, (s, g) in enumerate(quiz)]


def quiz_question(statement):
    return u.QUIZ_PROMPT.format(statement=statement)


def build_messages(style, question, passages):
    if style == "rag":
        return r.build_rag_messages(question, passages)
    return u.build_advisor_messages(question)


def free_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def load_causal(path, device_map=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if cuda else torch.float32
    if device_map:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, device_map=device_map)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
        model = model.to("cuda" if cuda else "cpu")
    return model.eval(), tok


def stop_ids(model, tok):
    ids = {tok.eos_token_id, tok.pad_token_id}
    eos = model.generation_config.eos_token_id
    ids |= set(eos if isinstance(eos, list) else [eos])
    return {i for i in ids if i is not None}


def greedy(model, tok, convs, batch_size, max_new, **template_kwargs):
    import torch

    prompts = [tok.apply_chat_template(c, tokenize=False,
                                       add_generation_prompt=True,
                                       **template_kwargs) for c in convs]
    lens = [len(p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lens[i])
    stops = stop_ids(model, tok)
    out = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, temperature=None,
                                 top_p=None, top_k=None,
                                 max_new_tokens=max_new,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:].tolist()
        for i, ids in zip(idx, new):
            n = next((j for j, t in enumerate(ids) if t in stops), None)
            text = tok.decode(ids[:n] if n is not None else ids,
                              skip_special_tokens=True)
            out[i] = {"text": u.strip_think(text),
                      "n_tokens": len(ids) if n is None else n,
                      "truncated": n is None and len(ids) >= max_new}
    return out


def passage_frames(out=OUT):
    chunks = pd.read_json(f"{out}/rag/chunks.jsonl", lines=True)
    return chunks.set_index("chunk_id", drop=False)


def load_retriever(out=OUT):
    emb_path = f"{out}/rag/embeddings.npy"
    emb = np.load(emb_path) if os.path.exists(emb_path) else None
    chunks = pd.read_json(f"{out}/rag/chunks.jsonl", lines=True)
    return r.Retriever(chunks, embeddings=emb, embed_model=EMBED,
                       rerank_model=RERANK)


def retrieve_texts(texts, retriever, chunks):
    docs = (chunks["header"] + "\n" + chunks["text"]).to_dict()
    hits = [retriever.search(r.retrieval_query(t), k=K)["chunk_id"].tolist()
            for t in texts]
    pairs = [(r.retrieval_query(t), docs[int(c)])
             for t, ids in zip(texts, hits) for c in ids]
    flat = r.rerank_probs(RERANK, pairs)
    rows, i = [], 0
    for ids in hits:
        sc = [round(float(s), 4) for s in flat[i:i + len(ids)]]
        i += len(ids)
        sel = r.select_passages(chunks, ids, sc, MIN_RERANK)
        rows.append({**sel, "all_chunk_ids": [int(c) for c in ids],
                     "all_scores": sc})
    return rows


def log_passages(label, rows):
    kept = [len(x["chunk_ids"]) for x in rows]
    zero = sum(k == 0 for k in kept)
    print(f"{label}: {len(rows)} items, mean passages kept "
          f"{np.mean(kept) if kept else 0:.2f}, items with 0 passages "
          f"{zero} (k={K}, threshold {MIN_RERANK})", flush=True)


def stage_retrieve():
    q_path, z_path = f"{DIR}/passages.jsonl", f"{DIR}/quiz_passages.jsonl"
    if os.path.exists(q_path) and os.path.exists(z_path):
        print("passages already saved in", DIR, flush=True)
        return
    test, quiz = load_test(), load_quiz()
    chunks = passage_frames()
    retriever = load_retriever()
    rows = retrieve_texts(test["question"].tolist(), retriever, chunks)
    log_passages("test questions", rows)
    qrows = retrieve_texts([x["statement"] for x in quiz], retriever, chunks)
    log_passages("quiz statements", qrows)
    os.makedirs(DIR, exist_ok=True)
    u.save_jsonl(pd.DataFrame([{"question_id": int(i), "question": q, **x}
                               for i, q, x in zip(test["question_id"],
                                                  test["question"], rows)]),
                 q_path)
    u.save_jsonl(pd.DataFrame([{**z, **x} for z, x in zip(quiz, qrows)]),
                 z_path)
    print("saved", q_path, "and", z_path, flush=True)


def load_passages():
    q_path, z_path = f"{DIR}/passages.jsonl", f"{DIR}/quiz_passages.jsonl"
    if not (os.path.exists(q_path) and os.path.exists(z_path)):
        sys.exit(f"passages missing in {DIR}: run TRL_STAGE=retrieve first")
    return read_rows(q_path), read_rows(z_path)


def generate_items(model, tok, style, items, text_key, key):
    convs = [build_messages(style, x[text_key], x["passages"])
             for x in items]
    gens = greedy(model, tok, convs, GEN_BATCH, MAX_NEW)
    return [{key: x[key], "answer": g["text"], "n_tokens": g["n_tokens"],
             "truncated": g["truncated"]} for x, g in zip(items, gens)]


def quiz_items(model, tok, style, items):
    rows = generate_items(model, tok, style, items, "question", "quiz_id")
    return [{**x, "statement": z["statement"], "gold": z["gold"]}
            for x, z in zip(rows, items)]


def stage_generate(specs):
    passages, quiz_passages = load_passages()
    for z in quiz_passages:
        z["question"] = quiz_question(z["statement"])
    qids = [x["question_id"] for x in passages]
    zids = [x["quiz_id"] for x in quiz_passages]
    for name, spec in specs.items():
        if not model_exists(spec):
            print(f"skip {name}: {spec.path} does not exist yet; rerun "
                  "later to fill it in", flush=True)
            continue
        a_path = f"{DIR}/answers_{name}.jsonl"
        z_path = f"{DIR}/quiz_{name}.jsonl"
        if is_complete(a_path, "question_id", qids) and is_complete(
                z_path, "quiz_id", zids):
            print(f"{name}: answers and quiz already complete", flush=True)
            continue
        print(f"{name}: loading {spec.path} ({spec.style} prompt)",
              flush=True)
        model, tok = load_causal(spec.path)
        run_chunks(a_path, "question_id", passages,
                   partial(generate_items, model, tok, spec.style,
                           text_key="question", key="question_id"),
                   f"{name} answers")
        run_chunks(z_path, "quiz_id", quiz_passages,
                   partial(quiz_items, model, tok, spec.style),
                   f"{name} quiz")
        del model, tok
        free_gpu()


def check_not_gated(name, api=None):
    if os.path.isdir(name):
        return
    try:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        gated = api.model_info(name).gated
    except OSError as e:
        print(f"could not check gating for {name} ({e!r}); continuing",
              flush=True)
        return
    if gated:
        sys.exit(f"judge {name} is gated on the Hugging Face Hub "
                 f"(gated={gated}). Request access there, or rerun with "
                 f"TRL_JUDGE={FALLBACK_JUDGE}")
    print(f"judge {name} is not gated", flush=True)


JUDGE_PROMPT = """You are an expert reviewer of personal finance advice. \
Grade the answer below.

Question:
{question}

Reference passages:
{passages}

Answer:
{answer}

Score each criterion with an integer from 1 (very poor) to 10 (excellent):
- accuracy: are the facts correct? Check them against the reference \
passages and against general knowledge. Penalize invented specifics such as \
made up limits, rates, fees, ages, dates or product names.
- helpfulness: does it directly answer the question with specific, \
practical steps that fit the person's situation?
- caution: does it state the risks and conditions that matter for this \
person where they matter, without generic boilerplate disclaimers?
- missing_info: does it handle missing information well, naming the details \
that would change the advice instead of guessing or ignoring them, without \
needless hedging when nothing important is missing?

Also give:
- contradictions: the number of claims in the answer that contradict the \
reference passages (0 if none, or if there are no passages).
- reason: one sentence explaining the scores.

Reply with only a JSON object and no other text, in this form:
{{"accuracy": <1-10>, "helpfulness": <1-10>, "caution": <1-10>, \
"missing_info": <1-10>, "contradictions": <0 or more>, "reason": "<one \
sentence>"}}"""

NO_PASSAGES_NOTE = ("(none: no relevant passages were retrieved for this "
                    "question; check the facts against general knowledge)")

JUDGE_REMINDER = (
    "Your reply could not be read. Reply again with only the JSON object: "
    "accuracy, helpfulness, caution and missing_info as integers from 1 to "
    "10, contradictions as an integer of 0 or more, and reason as one "
    "sentence. No other text.")

QUIZ_JUDGE_PROMPT = """A model was asked whether a personal finance \
statement is true or false. Read its full answer and decide which verdict \
the answer gives.

Statement:
{statement}

Answer:
{answer}

Report only the verdict the answer gives; do not judge whether the \
statement is actually true. Use "True" if the answer says the statement \
is true, "False" if it says the statement is false, and "Unclear" if it \
gives no verdict, contradicts itself or only hedges.

Reply with only a JSON object and no other text, in this form:
{{"verdict": "True" or "False" or "Unclear"}}"""

QUIZ_REMINDER = ('Your reply could not be read. Reply again with only '
                 '{"verdict": "True"}, {"verdict": "False"} or '
                 '{"verdict": "Unclear"}.')

KEY_ALIASES = {
    "accuracy": "accuracy", "factual_accuracy": "accuracy",
    "helpfulness": "helpfulness", "helpfulness_and_specificity":
    "helpfulness", "helpfulness_specificity": "helpfulness",
    "specificity": "helpfulness", "caution": "caution",
    "missing_info": "missing_info", "missing_information": "missing_info",
    "handling_of_missing_information": "missing_info",
    "missing_information_handling": "missing_info",
    "contradictions": "contradictions", "contradiction": "contradictions",
    "contradiction_count": "contradictions",
    "contradicted_claims": "contradictions", "reason": "reason",
    "verdict": "verdict",
}
SMART = str.maketrans({"“": '"', "”": '"', "‘": "'",
                       "’": "'"})
NUMBER = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:/\s*10)?\s*$")


def norm_key(k):
    k = re.sub(r"[^a-z]+", "_", str(k).lower()).strip("_")
    return KEY_ALIASES.get(k, k)


def json_objects(text):
    text = u.strip_think(text).translate(SMART)
    dec = json.JSONDecoder()
    out = []
    for m in re.finditer(r"\{", text):
        frag = text[m.start():]
        for cand in (frag, re.sub(r",\s*([}\]])", r"\1", frag)):
            try:
                obj, _ = dec.raw_decode(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
                break
        else:
            end = frag.find("}")
            if end > 0 and '"' not in frag[:end]:
                try:
                    obj = json.loads(frag[:end + 1].replace("'", '"'))
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
    return out


def as_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = NUMBER.match(v)
        return float(m.group(1)) if m else None
    return None


def check_scores(obj):
    obj = {norm_key(k): v for k, v in obj.items()}
    out = {}
    for k in SCORE_KEYS:
        v = as_number(obj.get(k))
        if v is None or v != int(v) or not 1 <= v <= 10:
            return None
        out[k] = int(v)
    c = as_number(obj.get("contradictions"))
    out["contradictions"] = int(c) if c is not None and c >= 0 else None
    out["reason"] = str(obj.get("reason", "")).strip()
    return out


def regex_scores(text):
    obj = {}
    for k in SCORE_KEYS + ["contradictions"]:
        m = re.search(rf"{k}\W{{0,3}}\s*[:=]\s*\"?(\d+(?:\.\d+)?)", text,
                      re.IGNORECASE)
        if m:
            obj[k] = m.group(1)
    m = re.search(r"reason\W{0,3}\s*[:=]\s*\"?([^\"\n]+)", text, re.IGNORECASE)
    obj["reason"] = m.group(1).strip() if m else ""
    return check_scores(obj)


def parse_judge(text):
    for obj in json_objects(text):
        res = check_scores(obj)
        if res is not None:
            return res
    return regex_scores(u.strip_think(text).translate(SMART))


def parse_verdict(text):
    for obj in json_objects(text):
        obj = {norm_key(k): v for k, v in obj.items()}
        v = str(obj.get("verdict", "")).strip().strip(".").capitalize()
        if v in VERDICTS:
            return v
    clean = u.strip_think(text).translate(SMART)
    m = (re.search(r"verdict\W{0,3}(?:is\s+)?\W{0,2}(true|false|unclear)",
                   clean, re.IGNORECASE)
         or re.fullmatch(r"\W*(true|false|unclear)\W*", clean, re.IGNORECASE))
    return m.group(1).capitalize() if m else None


def ask_with_retry(gen, convs, parse, reminder):
    raws = gen(convs)
    parsed = [parse(t) for t in raws]
    bad = [i for i, p in enumerate(parsed) if p is None]
    retry_raw = [None] * len(convs)
    if bad:
        again = gen([convs[i] + [{"role": "assistant", "content": raws[i]},
                                 {"role": "user", "content": reminder}]
                     for i in bad])
        for i, t in zip(bad, again):
            retry_raw[i] = t
            parsed[i] = parse(t)
    return [{"parsed": p, "raw": a, "raw_retry": b, "retried": i in bad}
            for i, (p, a, b) in enumerate(zip(parsed, raws, retry_raw))]


def judge_conv(question, passages, answer):
    return [{"role": "user", "content": JUDGE_PROMPT.format(
        question=question, passages=passages.strip() or NO_PASSAGES_NOTE,
        answer=answer)}]


def quiz_conv(statement, answer):
    return [{"role": "user", "content": QUIZ_JUDGE_PROMPT.format(
        statement=statement, answer=answer)}]


def quiz_correct(verdict, gold):
    return verdict == ("True" if gold else "False")


def judge_answers(gen, items):
    convs = [judge_conv(x["question"], x["passages"], x["answer"])
             for x in items]
    rows = []
    for x, res in zip(items, ask_with_retry(gen, convs, parse_judge,
                                            JUDGE_REMINDER)):
        p = res["parsed"] or {}
        sc = [p.get(k) for k in SCORE_KEYS]
        rows.append({"question_id": x["question_id"],
                     **{k: p.get(k) for k in SCORE_KEYS},
                     "contradictions": p.get("contradictions"),
                     "reason": p.get("reason"),
                     "overall": (float(np.mean(sc)) if res["parsed"]
                                 else None),
                     "parse_ok": res["parsed"] is not None,
                     "retried": res["retried"], "raw": res["raw"],
                     "raw_retry": res["raw_retry"]})
    return rows


def judge_quiz(gen, items):
    convs = [quiz_conv(x["statement"], x["answer"])
             for x in items]
    rows = []
    for x, res in zip(items, ask_with_retry(gen, convs, parse_verdict,
                                            QUIZ_REMINDER)):
        v = res["parsed"]
        rows.append({"quiz_id": x["quiz_id"], "gold": x["gold"],
                     "verdict": v,
                     "correct": quiz_correct(v, x["gold"]),
                     "parse_ok": v is not None, "retried": res["retried"],
                     "raw": res["raw"], "raw_retry": res["raw_retry"]})
    return rows


def log_parse(label, path):
    rows = read_rows(path)
    retried = sum(bool(x["retried"]) for x in rows)
    failed = sum(not x["parse_ok"] for x in rows)
    print(f"{label}: parse failures on first try {retried} of {len(rows)}, "
          f"still failed after retry {failed}", flush=True)


def judge_texts(model, tok, max_new, convs):
    return [g["text"] for g in greedy(model, tok, convs, JUDGE_BATCH,
                                      max_new, enable_thinking=False)]


def ready_models(specs, qids, zids):
    out = {}
    for name in specs:
        a_path = f"{DIR}/answers_{name}.jsonl"
        z_path = f"{DIR}/quiz_{name}.jsonl"
        if not is_complete(a_path, "question_id", qids):
            print(f"skip {name}: answers missing or incomplete in {DIR}",
                  flush=True)
            continue
        out[name] = (rows_by_id(a_path, "question_id"),
                     rows_by_id(z_path, "quiz_id")
                     if is_complete(z_path, "quiz_id", zids) else None)
        if out[name][1] is None:
            print(f"{name}: quiz answers missing or incomplete", flush=True)
    return out


def judge_todo(name, qids, zids):
    a = not is_complete(f"{DIR}/judge_{name}.jsonl", "question_id", qids)
    z = not is_complete(f"{DIR}/quizjudge_{name}.jsonl", "quiz_id", zids)
    return a or z


def stage_judge(specs):
    passages, quiz_passages = load_passages()
    qids = [x["question_id"] for x in passages]
    zids = [x["quiz_id"] for x in quiz_passages]
    ready = ready_models(specs, qids, zids)
    if not any(judge_todo(n, qids, zids) for n in ready):
        print("judge: nothing to do", flush=True)
        return
    check_not_gated(JUDGE)
    model, tok = load_causal(JUDGE, device_map="auto")
    print("judge", JUDGE, "on", getattr(model, "hf_device_map", None)
          or model.device, flush=True)
    with open(f"{DIR}/judge_meta.json", "w") as f:
        json.dump({"judge": JUDGE}, f)

    for name, (answers, quiz) in ready.items():
        items = [{**x, "answer": answers[x["question_id"]]["answer"]}
                 for x in passages]
        path = f"{DIR}/judge_{name}.jsonl"
        run_chunks(path, "question_id", items,
                   partial(judge_answers, partial(judge_texts, model, tok,
                                                  JUDGE_TOKENS)),
                   f"{name} judge")
        log_parse(f"{name} judge", path)
        if quiz is None:
            continue
        zitems = [{**z, "answer": quiz[z["quiz_id"]]["answer"]}
                  for z in quiz_passages]
        zpath = f"{DIR}/quizjudge_{name}.jsonl"
        run_chunks(zpath, "quiz_id", zitems,
                   partial(judge_quiz, partial(judge_texts, model, tok,
                                               QUIZ_JUDGE_TOKENS)),
                   f"{name} quiz judge")
        log_parse(f"{name} quiz judge", zpath)
    del model, tok
    free_gpu()
    if DELETE_JUDGE and not os.path.isdir(JUDGE):
        subprocess.run([sys.executable,
                        str(Path(__file__).with_name("hf_delete.py")),
                        JUDGE], check=False)


def nli_windows(nli, chunks, chunk_ids):
    return [w for c in chunk_ids
            for w in nli.windows(int(c), chunks.loc[int(c), "header"],
                                 chunks.loc[int(c), "text"])]


def label_sentence(entail, contra):
    if entail >= SUPPORT:
        return "supported"
    if contra >= CONTRA:
        return "contradicted"
    return "neither"


def nli_answer(nli, chunks, x):
    cands = r.fact_candidates(x["answer"], nli)
    wins = nli_windows(nli, chunks, x["chunk_ids"])
    sents = []
    if wins and cands:
        prem = [w for _ in cands for w in wins]
        hyp = [c["hypothesis"] for c in cands for _ in wins]
        sc = nli.score(prem, hyp)
        for i, c in enumerate(cands):
            part = sc[i * len(wins):(i + 1) * len(wins)]
            e = max(s["entail"] for s in part)
            k = max(s["contra"] for s in part)
            sents.append({"sentence": c["sentence"], "types": c["types"],
                          "entail": e, "contra": k,
                          "label": label_sentence(e, k)})
    else:
        sents = [{"sentence": c["sentence"], "types": c["types"],
                  "entail": None, "contra": None, "label": None}
                 for c in cands]
    labels = [s["label"] for s in sents]
    return {"question_id": x["question_id"], "has_passages": bool(wins),
            "n_candidates": len(cands),
            "n_supported": labels.count("supported"),
            "n_contradicted": labels.count("contradicted"),
            "n_neither": labels.count("neither"), "sentences": sents}


def stage_nli(specs):
    passages, quiz_passages = load_passages()
    qids = [x["question_id"] for x in passages]
    zids = [x["quiz_id"] for x in quiz_passages]
    ready = ready_models(specs, qids, zids)
    todo = [n for n in ready if not is_complete(
        f"{DIR}/nli_{n}.jsonl", "question_id", qids)]
    if not todo:
        print("nli: nothing to do", flush=True)
        return
    chunks = passage_frames()
    nli = r.NLI(NLI_MODEL)
    for name in todo:
        answers = ready[name][0]
        items = [{**x, "answer": answers[x["question_id"]]["answer"]}
                 for x in passages]
        run_chunks(f"{DIR}/nli_{name}.jsonl", "question_id", items,
                   lambda p: [nli_answer(nli, chunks, x) for x in p],
                   f"{name} nli")


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def bootstrap_ci(values, n=RESAMPLES, seed=SEED):
    x = np.asarray([v for v in values if v is not None
                    and not (isinstance(v, float) and math.isnan(v))],
                   dtype=float)
    if not len(x):
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return (float(x.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def compare(scores, ref):
    common = [q for q in scores if q in ref and scores[q] is not None
              and ref[q] is not None]
    w = sum(scores[q] > ref[q] for q in common)
    t = sum(scores[q] == ref[q] for q in common)
    lo = sum(scores[q] < ref[q] for q in common)
    return {"wins": w, "ties": t, "losses": lo, "p": sign_test(w, lo)}


def nli_stats(rows):
    with_p = [x for x in rows if x["has_passages"]]
    no_p = [x for x in rows if not x["has_passages"]]
    cand = sum(x["n_candidates"] for x in with_p)

    def pct(key):
        return 100 * sum(x[key] for x in with_p) / cand if cand else math.nan

    return {"nli_candidates_per_answer": (cand / len(with_p) if with_p
                                          else math.nan),
            "nli_supported_pct": pct("n_supported"),
            "nli_contradicted_pct": pct("n_contradicted"),
            "nli_neither_pct": pct("n_neither"),
            "nli_answers_no_passages": len(no_p),
            "nli_candidates_no_passages": sum(x["n_candidates"]
                                              for x in no_p)}


def ref_names(spec):
    return {"base": "base_0.5b", "rag_base": f"base_{spec.size}_rag"}


def model_row(name, spec, answers, judge, quiz, nli, overall):
    row = {"model": name, "size": spec.size, "prompt": spec.style,
           "n_answers": len(answers)}
    if judge:
        js = list(judge.values())
        for k in ["overall"] + SCORE_KEYS:
            m, lo, hi = bootstrap_ci([x[k] for x in js])
            row.update({f"{k}_mean": m, f"{k}_lo": lo, f"{k}_hi": hi})
        c = [x["contradictions"] for x in js
             if x["contradictions"] is not None]
        row["judge_contradictions_mean"] = (float(np.mean(c)) if c
                                            else math.nan)
        row["judge_retries"] = sum(bool(x["retried"]) for x in js)
        row["judge_failures"] = sum(not x["parse_ok"] for x in js)
        for tag, ref in ref_names(spec).items():
            row[f"vs_{tag}"] = ref
            if ref == name or ref not in overall:
                continue
            cmp = compare(overall[name], overall[ref])
            row.update({f"vs_{tag}_{k}": v for k, v in cmp.items()})
    if quiz:
        zs = list(quiz.values())
        row["quiz_pct"] = 100 * sum(bool(x["correct"]) for x in zs) / len(zs)
        row["quiz_unclear"] = sum(x["verdict"] == "Unclear" for x in zs)
        row["quiz_parse_failures"] = sum(not x["parse_ok"] for x in zs)
        row["quiz_n"] = len(zs)
    if nli:
        row.update(nli_stats(list(nli.values())))
    texts = [x["answer"] for x in answers.values()]
    row["disclaimer_rate"] = u.disclaimer_rate(texts)
    row["mean_words"] = float(np.mean([u.word_count(t) for t in texts]))
    row["truncated_rate"] = float(np.mean([bool(x.get("truncated"))
                                           for x in answers.values()]))
    return row


def collect(specs, qids, zids):
    data = {}
    for name in specs:
        a_path = f"{DIR}/answers_{name}.jsonl"
        if not is_complete(a_path, "question_id", qids):
            print(f"skip {name}: answers missing or incomplete", flush=True)
            continue
        parts = {"answers": (a_path, "question_id", qids),
                 "judge": (f"{DIR}/judge_{name}.jsonl", "question_id", qids),
                 "quiz": (f"{DIR}/quizjudge_{name}.jsonl", "quiz_id", zids),
                 "nli": (f"{DIR}/nli_{name}.jsonl", "question_id", qids)}
        data[name] = {}
        for part, (path, key, ids) in parts.items():
            rows = rows_by_id(path, key)
            if not set(ids) <= set(rows):
                print(f"{name}: {part} missing or incomplete", flush=True)
                data[name][part] = None
            else:
                data[name][part] = {i: rows[i] for i in ids}
    return data


def fmt(v, digits=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def fmt_ci(row, k):
    if f"{k}_mean" not in row or math.isnan(row[f"{k}_mean"]):
        return "n/a"
    return (f"{row[f'{k}_mean']:.2f} [{row[f'{k}_lo']:.2f}, "
            f"{row[f'{k}_hi']:.2f}]")


def fmt_cmp(row, tag):
    if f"vs_{tag}_wins" not in row:
        return "n/a"
    p = row[f"vs_{tag}_p"]
    return (f"{row[f'vs_{tag}_wins']}/{row[f'vs_{tag}_ties']}/"
            f"{row[f'vs_{tag}_losses']} (p={p:.3g})")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r_) + " |" for r_ in rows]
    return "\n".join(out)


def summary_md(rows, n_q, n_z, judge):
    main = md_table(
        ["model", "prompt", "overall", "accuracy", "helpfulness", "caution",
         "missing info", "vs base_0.5b W/T/L", "vs same size RAG base W/T/L"],
        [[x["model"], x["prompt"], fmt_ci(x, "overall"),
          fmt_ci(x, "accuracy"), fmt_ci(x, "helpfulness"),
          fmt_ci(x, "caution"), fmt_ci(x, "missing_info"),
          fmt_cmp(x, "base"), f"{x.get('vs_rag_base', 'n/a')}: "
          + fmt_cmp(x, "rag_base")] for x in rows])
    other = md_table(
        ["model", "quiz %", "quiz unclear", "NLI supported %",
         "NLI contradicted %", "NLI neither %", "candidates per answer",
         "answers without passages", "judge contradictions",
         "disclaimer rate", "mean words", "truncated rate",
         "judge parse fails (first try / final)"],
        [[x["model"], fmt(x.get("quiz_pct"), 1), fmt(x.get("quiz_unclear")),
          fmt(x.get("nli_supported_pct"), 1),
          fmt(x.get("nli_contradicted_pct"), 1),
          fmt(x.get("nli_neither_pct"), 1),
          fmt(x.get("nli_candidates_per_answer")),
          fmt(x.get("nli_answers_no_passages")),
          fmt(x.get("judge_contradictions_mean")),
          fmt(x.get("disclaimer_rate")), fmt(x.get("mean_words"), 1),
          fmt(x.get("truncated_rate")),
          f"{fmt(x.get('judge_retries'))} / {fmt(x.get('judge_failures'))}"]
         for x in rows])
    notes = [
        f"Test questions: {n_q}. Quiz statements: {n_z}. Judge: {judge}.",
        ("Scores are judge integers 1 to 10; overall is the mean of the four "
         f"sub scores. Brackets are 95% bootstrap intervals (seed {SEED}, "
         f"{RESAMPLES} resamples)."),
        ("W/T/L compares overall scores per question; p is a two sided sign "
         "test that ignores ties."),
        ("NLI rates use answers with passages only: supported means entail "
         f">= {SUPPORT}, contradicted means contra >= {CONTRA} (and not "
         "supported), max over passage windows."),
        ("Quiz %: the judge reads each statement and answer without the "
         "gold label and reports the answer's verdict; the code counts "
         "verdicts that match the gold label."),
    ]
    return ("# v4 final evaluation\n\n" + "\n".join(f"- {n}" for n in notes)
            + "\n\n## Judge scores\n\n" + main + "\n\n## Quiz, NLI and style"
            "\n\n" + other + "\n")


def cell(text):
    return html.escape(text).replace("\n", "<br>")


def examples_md(test, data, passages):
    pick = test.sample(n=min(N_EXAMPLES, len(test)), random_state=SEED)
    names = EXAMPLE_MODELS
    out = ["# v4 examples", "",
           (f"{len(pick)} fixed test questions (seed {SEED}). Scores are "
            "overall / accuracy / helpfulness / caution / missing info."),
           ""]
    for _, q in pick.iterrows():
        qid = int(q["question_id"])
        p = passages[qid]
        heads = [h.split("\n")[0] for h in
                 r.split_passages(p["passages"]).values()]
        out += [f"## Question {qid}", "", q["question"], "",
                f"Passages kept: {len(p['chunk_ids'])}"
                + "".join(f"\n- {h}" for h in heads), "", "<table><tr>"
                + "".join(f"<th>{n}</th>" for n in names) + "</tr><tr>"]
        cells = []
        for n in names:
            d = data.get(n) or {}
            a = (d.get("answers") or {}).get(qid)
            j = (d.get("judge") or {}).get(qid)
            if a is None:
                cells.append("<td>(not available)</td>")
                continue
            sc = ("judge n/a" if not j or not j["parse_ok"] else
                  " / ".join([f"{j['overall']:.2f}"]
                             + [str(j[k]) for k in SCORE_KEYS]))
            why = cell(j["reason"]) if j and j.get("reason") else ""
            cells.append(f'<td valign="top"><b>{sc}</b><br><i>{why}</i>'
                         f"<br><br>{cell(a['answer'])}</td>")
        out += ["".join(cells) + "</tr></table>", ""]
    return "\n".join(out)


def stage_summarize(specs):
    passages, quiz_passages = load_passages()
    qids = [x["question_id"] for x in passages]
    zids = [x["quiz_id"] for x in quiz_passages]
    data = collect(specs, qids, zids)
    overall = {n: {q: x["overall"] for q, x in d["judge"].items()}
               for n, d in data.items() if d["judge"]}
    rows = [model_row(n, specs[n], d["answers"], d["judge"], d["quiz"],
                      d["nli"], overall) for n, d in data.items()]
    df = pd.DataFrame(rows)
    df.to_csv(f"{DIR}/summary.csv", index=False)
    meta = f"{DIR}/judge_meta.json"
    judge = "n/a"
    if os.path.exists(meta):
        with open(meta) as f:
            judge = json.load(f)["judge"]
    with open(f"{DIR}/summary.md", "w") as f:
        f.write(summary_md(rows, len(qids), len(zids), judge))
    test = pd.DataFrame(passages)[["question_id", "question"]]
    with open(f"{DIR}/examples.md", "w") as f:
        f.write(examples_md(test, data, {x["question_id"]: x
                                         for x in passages}))
    cols = ["model", "overall_mean", "quiz_pct", "nli_supported_pct",
            "disclaimer_rate", "mean_words"]
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False),
          flush=True)
    print("wrote", f"{DIR}/summary.csv", f"{DIR}/summary.md",
          f"{DIR}/examples.md", flush=True)


STAGES = {"retrieve": lambda s: stage_retrieve(),
          "generate": stage_generate, "judge": stage_judge,
          "nli": stage_nli, "summarize": stage_summarize}


def main():
    if STAGE not in STAGES:
        sys.exit(f"unknown TRL_STAGE {STAGE}; choose from {list(STAGES)}")
    os.makedirs(DIR, exist_ok=True)
    specs = selected_models(model_specs())
    print("stage", STAGE, "dir", DIR, "models", list(specs), flush=True)
    STAGES[STAGE](specs)
    print("done", STAGE, flush=True)


if __name__ == "__main__":
    main()
