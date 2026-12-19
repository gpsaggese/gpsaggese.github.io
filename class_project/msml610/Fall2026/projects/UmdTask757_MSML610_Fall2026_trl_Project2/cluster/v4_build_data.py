import glob
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
STAGE = os.environ.get("TRL_STAGE", "retrieve")
TAG = os.environ.get("TRL_TAG", "_v4")
REVISER = os.environ.get("TRL_REVISER", "Qwen/Qwen3-14B")
GATE = os.environ.get("TRL_GATE", "allenai/OLMo-2-1124-13B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
K = int(os.environ.get("TRL_K", "4"))
SAMPLES = int(os.environ.get("TRL_SAMPLES", "0"))
REVISE_TOKENS = int(os.environ.get("TRL_REVISE_TOKENS", "900"))
TEACHER = os.environ.get("TRL_TEACHER",
                         "Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1")
NLI_MODEL = os.environ.get("TRL_NLI",
                           "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
EMBED = os.environ.get("TRL_EMBED", r.EMBED_MODEL)
RERANK = os.environ.get("TRL_RERANK", r.RERANK_MODEL)
MIN_RERANK = float(os.environ.get("TRL_MIN_RERANK", "0.05"))
WRITE_BATCH = int(os.environ.get("TRL_WRITE_BATCH", "8"))
NUM_SHARDS = int(os.environ.get("TRL_NUM_SHARDS", "1"))
SHARD = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
WRITE_TOKENS = 700
MAX_PAIRS = 2
CHUNK = 64
DIR = f"{OUT}/data{TAG}"
REV_COLS = ["example_id", "raw", "status", "edits", "revised", "changed"]
GATE_COLS = ["example_id", "gate_raw", "verdict"]
PAIR_COLS = ["example_id", "corruption_type", "original_sentence",
             "corrupted_sentence", "evidence", "chunk_id", "entail_before",
             "contra_before", "entail_after", "contra_after", "rejected"]
os.makedirs(DIR, exist_ok=True)
if NUM_SHARDS < 1 or (STAGE != "assemble"
                      and not 0 <= SHARD < NUM_SHARDS):
    sys.exit(f"bad shard {SHARD} for TRL_NUM_SHARDS={NUM_SHARDS}")

data = u.load_jsonl(f"{OUT}/sft_v3.jsonl")
if LIMIT:
    data = data.head(LIMIT)
ROW = {e: i for i, e in enumerate(data["example_id"])}
data = data.iloc[SHARD::NUM_SHARDS].reset_index(drop=True)
if STAGE != "assemble":
    print("shard", SHARD, "of", NUM_SHARDS, "rows", len(data),
          flush=True)


def sfx(shard=SHARD):
    return "" if NUM_SHARDS == 1 else f"_shard{shard}of{NUM_SHARDS}"


def in_row_order(df):
    key = df["example_id"].map(ROW)
    return df.iloc[key.argsort(kind="stable")].reset_index(drop=True)


def load_or_empty(path, cols):
    if os.path.exists(path) and os.path.getsize(path):
        return u.load_jsonl(path)
    return pd.DataFrame(columns=cols)


def done_chunks(sub):
    return sorted(glob.glob(f"{DIR}/{sub}/chunk_*.jsonl"))


def load_chunks(sub, cols):
    parts = [u.load_jsonl(p) for p in done_chunks(sub)]
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def todo(sub, n):
    os.makedirs(f"{DIR}/{sub}", exist_ok=True)
    return [s for s in range(0, n, CHUNK)
            if not os.path.exists(f"{DIR}/{sub}/chunk_{s:05d}.jsonl")]


def counts(s):
    return ", ".join(f"{k} {v}" for k, v in
                     s.value_counts(dropna=False).items()) or "none"


def with_passages(df):
    return df.merge(u.load_jsonl(f"{DIR}/passages{sfx()}.jsonl"),
                    on="example_id")


def rag_prompts(df):
    return [r.build_rag_messages(q, p)
            for q, p in zip(df["question"], df["passages"])]


def as_completion(texts):
    return [[{"role": "assistant", "content": t}] for t in texts]


def drop_test(df):
    path = f"{OUT}/test_questions.jsonl"
    if not os.path.exists(path):
        print("no test_questions.jsonl found, skipping test filter",
              flush=True)
        return df
    test = set(u.load_jsonl(path)["question"].map(r.norm_text))
    keep = ~df["question"].map(r.norm_text).isin(test)
    print("dropped test questions", int((~keep).sum()), flush=True)
    return df[keep].reset_index(drop=True)


def rerank_scores(df):
    path = f"{DIR}/rerank{sfx()}.jsonl"
    if os.path.exists(path):
        return u.load_jsonl(path)
    chunks = pd.read_json(f"{OUT}/rag/chunks.jsonl", lines=True)
    docs = (chunks["header"] + "\n" + chunks["text"]).tolist()
    pos = {int(c): i for i, c in enumerate(chunks["chunk_id"])}
    pairs = [(r.retrieval_query(q), docs[pos[int(c)]])
             for q, ids in zip(df["question"], df["chunk_ids"]) for c in ids]
    flat = r.rerank_probs(RERANK, pairs)
    scores, i = [], 0
    for ids in df["chunk_ids"]:
        scores.append([round(float(s), 4) for s in flat[i:i + len(ids)]])
        i += len(ids)
    out = pd.DataFrame({"example_id": df["example_id"].values,
                        "all_chunk_ids": df["chunk_ids"].values,
                        "all_scores": scores})
    u.save_jsonl(out, path)
    return out


def log_rerank(sc):
    flat = pd.Series([s for x in sc["all_scores"] for s in x], dtype=float)
    top = sc["all_scores"].map(lambda x: max(x) if x else 0.0)
    qs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    print("reranker scores all", " ".join(
        f"q{int(q * 100)} {flat.quantile(q):.3f}" for q in qs), flush=True)
    print("reranker scores top1", " ".join(
        f"q{int(q * 100)} {top.quantile(q):.3f}" for q in qs), flush=True)
    for t in sorted({0.01, 0.02, 0.05, 0.1, 0.2, MIN_RERANK}):
        kept = pd.Series([sum(s >= t for s in x) for x in sc["all_scores"]])
        print(f"threshold {t:.2f}: mean passages kept {kept.mean():.2f}, "
              f"questions with 0 passages {int((kept == 0).sum())} "
              f"of {len(sc)}", flush=True)


def load_written(shard=SHARD):
    return load_chunks(f"written{sfx(shard)}", WRITE_COLS)


def load_verified(shard=SHARD):
    return load_chunks(f"verified{sfx(shard)}", VERIFY_COLS)


def load_retriever():
    import numpy as np

    chunks = pd.read_json(f"{OUT}/rag/chunks.jsonl", lines=True)
    emb_path = f"{OUT}/rag/embeddings.npy"
    emb = np.load(emb_path) if os.path.exists(emb_path) else None
    return r.Retriever(chunks, embeddings=emb, embed_model=EMBED,
                       rerank_model=RERANK)


WRITE_COLS = ["example_id", "question", "passages", "chunk_ids", "scores",
              "answer", "n_tokens"]
VERIFY_COLS = ["example_id", "candidates"]


if STAGE == "retrieve":
    retriever = load_retriever()
    rows = []
    for _, x in data.iterrows():
        hits = retriever.search(r.retrieval_query(x["question"]), k=K)
        rows.append({"example_id": x["example_id"],
                     "passages": r.format_passages(hits),
                     "chunk_ids": hits["chunk_id"].tolist()})
    u.save_jsonl(pd.DataFrame(rows), f"{DIR}/passages{sfx()}.jsonl")
    print("retrieved", len(rows), flush=True)

elif STAGE == "revise":
    data = with_passages(data)
    jobs = todo("revised", len(data))
    if jobs:
        model, tok = u.load_judge(REVISER)
        print("reviser on", model.device, flush=True)
    for start in jobs:
        part = data.iloc[start:start + CHUNK]
        convs = [[{"role": "user", "content": r.REVISER_PROMPT.format(
            question=q, passages=p, draft=d)}]
            for q, p, d in zip(part["question"], part["passages"],
                               part["answer"])]
        outs = [o[0] for o in u.generate_chat(
            model, tok, convs, batch_size=16, max_new_tokens=REVISE_TOKENS,
            temperature=0.3, top_p=0.9, seed=start, enable_thinking=False)]
        parsed = [r.parse_revision(o, d, p) for o, d, p in
                  zip(outs, part["answer"], part["passages"])]
        out = pd.DataFrame(parsed)
        out.insert(0, "example_id", part["example_id"].values)
        out.insert(1, "raw", outs)
        u.save_jsonl(out[REV_COLS], f"{DIR}/revised/chunk_{start:05d}.jsonl")
        print("revised examples", start, "to", start + len(part) - 1,
              "of", len(data), "changed", int(out["changed"].sum()),
              flush=True)
    for line in r.revision_stats(load_chunks("revised", REV_COLS)):
        print(line, flush=True)

elif STAGE == "gate":
    data = with_passages(data)
    rev = load_chunks("revised", REV_COLS)
    data = data.merge(rev[["example_id", "changed", "revised"]],
                      on="example_id")
    data = data[data["changed"].astype(bool)].reset_index(drop=True)
    print("examples to gate (changed only)", len(data), flush=True)
    jobs = todo("gate", len(data))
    if jobs:
        model, tok = u.load_judge(GATE)
        print("gate on", model.device, flush=True)
    rng = random.Random(0)
    for start in jobs:
        part = data.iloc[start:start + CHUNK]
        flips = [rng.random() < 0.5 for _ in range(len(part))]
        prompts = []
        for (_, x), f in zip(part.iterrows(), flips):
            a, b = ((x["revised"], x["answer"]) if f
                    else (x["answer"], x["revised"]))
            prompts.append(r.GATE_PROMPT.format(
                question=x["question"], passages=x["passages"], a=a, b=b))
        convs = [[{"role": "user", "content": p}] for p in prompts]
        outs = [o[0] for o in u.generate_chat(
            model, tok, convs, batch_size=2, max_new_tokens=5,
            temperature=0.01, top_p=1.0, enable_thinking=False)]
        verdicts = []
        for o, f in zip(outs, flips):
            v = r.parse_gate(o)
            verdicts.append(None if v is None else "tie" if v == "TIE" else
                            "revised" if (v == "A") == f else "draft")
        u.save_jsonl(pd.DataFrame({"example_id": part["example_id"].values,
                                   "gate_raw": outs, "verdict": verdicts}),
                     f"{DIR}/gate/chunk_{start:05d}.jsonl")
        print("gated examples", start, "to", start + len(part) - 1,
              "of", len(data), flush=True)
    gate = load_chunks("gate", GATE_COLS)
    print("gated total", len(gate), "verdicts", counts(gate["verdict"]),
          flush=True)

elif STAGE == "assemble_revise":
    data = with_passages(data)
    rev = load_chunks("revised", REV_COLS)
    gate = load_chunks("gate", GATE_COLS)
    data = data.merge(rev[REV_COLS], on="example_id", how="left")
    data = data.merge(gate[["example_id", "verdict"]], on="example_id",
                      how="left")
    data["changed"] = data["changed"].fillna(False).astype(bool)
    data["status"] = data["status"].fillna("missing")
    data["edits"] = data["edits"].map(
        lambda e: e if isinstance(e, list) else [])
    data["revised"] = data["revised"].where(data["changed"], data["answer"])
    data.loc[~data["changed"], "verdict"] = None
    accepted = data["changed"] & (data["verdict"] == "revised")
    data["target"] = data["revised"].where(accepted, data["answer"])
    sft = pd.DataFrame({"example_id": data["example_id"],
                        "prompt": rag_prompts(data),
                        "completion": as_completion(data["target"])})
    u.save_jsonl(sft, f"{OUT}/sft{TAG}.jsonl")
    pp = data[accepted]
    pairs = pd.DataFrame({"question_id": pp["example_id"],
                          "prompt": rag_prompts(pp),
                          "chosen": as_completion(pp["revised"]),
                          "rejected": as_completion(pp["answer"])})
    u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
    for line in r.revision_stats(data):
        print(line, flush=True)
    print("gate verdicts on changed examples",
          counts(data.loc[data["changed"], "verdict"]), flush=True)
    print("accepted revisions", int(accepted.sum()), flush=True)
    print("sft", len(sft), "fact pairs", len(pairs), flush=True)
    print("words draft", int(data["answer"].map(u.word_count).median()),
          "words target", int(data["target"].map(u.word_count).median()),
          flush=True)
    order = (data["changed"].astype(int) * 2
             + (data["edits"].map(len) > 0).astype(int))
    sample = data.loc[order.sort_values(ascending=False, kind="stable").index]
    if SAMPLES:
        sample = sample.head(SAMPLES)
    with open(f"{DIR}/samples.txt", "w") as f:
        for _, x in sample.iterrows():
            f.write(r.format_sample(x) + "\n")

elif STAGE == "write":
    data = drop_test(with_passages(data))
    sc = rerank_scores(data)
    log_rerank(sc)
    chunks = pd.read_json(f"{OUT}/rag/chunks.jsonl", lines=True)
    chunks = chunks.set_index("chunk_id", drop=False)
    sel = pd.DataFrame([r.select_passages(chunks, ids, s, MIN_RERANK)
                        for ids, s in zip(sc["all_chunk_ids"],
                                          sc["all_scores"])])
    sel.insert(0, "example_id", sc["example_id"].values)
    data = data.drop(columns=["passages", "chunk_ids"]).merge(
        sel, on="example_id")
    jobs = todo(f"written{sfx()}", len(data))
    if jobs:
        model, tok = u.load_judge(TEACHER)
        print("teacher on", model.device, flush=True)
    for start in jobs:
        part = data.iloc[start:start + CHUNK]
        part = part.loc[(part["question"].str.len()
                         + part["passages"].str.len()).sort_values().index]
        convs = [r.build_teacher_messages(q, p) if p
                 else u.build_advisor_messages(q)
                 for q, p in zip(part["question"], part["passages"])]
        outs = [o[0] for o in u.generate_chat(
            model, tok, convs, batch_size=WRITE_BATCH,
            max_new_tokens=WRITE_TOKENS, temperature=0.5, top_p=0.9,
            seed=start, enable_thinking=False)]
        out = part[["example_id", "question", "passages", "chunk_ids",
                    "scores"]].copy()
        out["answer"] = outs
        out["n_tokens"] = [len(tok(o, add_special_tokens=False)["input_ids"])
                           for o in outs]
        u.save_jsonl(out[WRITE_COLS],
                     f"{DIR}/written{sfx()}/chunk_{start:05d}.jsonl")
        print("wrote examples", start, "to", start + len(part) - 1,
              "of", len(data), flush=True)
    w = load_written()
    has = w["passages"].str.len() > 0
    print("written", len(w), "with passages", int(has.sum()),
          "without passages", int((~has).sum()), flush=True)
    print("mean answer words", round(w["answer"].map(u.word_count).mean(), 1),
          "answers at token limit",
          int((w["n_tokens"] >= WRITE_TOKENS - 2).sum()), flush=True)

elif STAGE == "verify":
    w = load_written()
    w = w[w["answer"].str.strip().str.len() > 0].reset_index(drop=True)
    jobs = todo(f"verified{sfx()}", len(w))
    if jobs:
        retriever = load_retriever()
        nli = r.NLI(NLI_MODEL)
        print("nli on", nli.device, flush=True)
    for start in jobs:
        part = w.iloc[start:start + CHUNK]
        cands = [r.verify_answer(a, retriever, nli, k=K)
                 for a in part["answer"]]
        out = pd.DataFrame({"example_id": part["example_id"].values,
                            "candidates": cands})
        u.save_jsonl(out,
                     f"{DIR}/verified{sfx()}/chunk_{start:05d}.jsonl")
        print("verified examples", start, "to", start + len(part) - 1,
              "of", len(w), "verified sentences",
              sum(c["verified"] for x in cands for c in x), flush=True)
    v = load_verified()
    flat = [c for x in v["candidates"] for c in x]
    print("candidates", len(flat), "verified",
          sum(c["verified"] for c in flat), "year_mismatch",
          sum(c.get("reason") == "year_mismatch" for c in flat), flush=True)

elif STAGE == "corrupt":
    w = load_written().merge(load_verified(), on="example_id")
    nli = r.NLI(NLI_MODEL)
    rows, rejects = [], []
    for _, x in w.iterrows():
        ok = [c for c in x["candidates"] if c["verified"]]
        pairs, why = r.corrupt_answer(x["answer"], ok, nli,
                                      max_pairs=MAX_PAIRS)
        rejects += [{"example_id": x["example_id"], "reason": y}
                    for y in why]
        rows += [{"example_id": x["example_id"], **p} for p in pairs]
    out = pd.DataFrame(rows, columns=PAIR_COLS)
    rej = pd.DataFrame(rejects, columns=["example_id", "reason"])
    u.save_jsonl(out, f"{DIR}/corrupt{sfx()}.jsonl")
    u.save_jsonl(rej, f"{DIR}/corrupt_rejects{sfx()}.jsonl")
    print("pairs", len(out), "rejections", counts(rej["reason"]),
          flush=True)

elif STAGE == "assemble":
    missing = [s for s in range(NUM_SHARDS)
               if not os.path.exists(f"{DIR}/corrupt{sfx(s)}.jsonl")]
    if missing:
        sys.exit(f"shards not finished: {missing}")
    w = in_row_order(pd.concat([load_written(s) for s in range(NUM_SHARDS)],
                               ignore_index=True))
    w = w[w["answer"].str.strip().str.len() > 0].reset_index(drop=True)
    v = in_row_order(pd.concat([load_verified(s)
                                for s in range(NUM_SHARDS)],
                               ignore_index=True))
    cp = in_row_order(pd.concat(
        [load_or_empty(f"{DIR}/corrupt{sfx(s)}.jsonl", PAIR_COLS)
         for s in range(NUM_SHARDS)], ignore_index=True))
    rej = in_row_order(pd.concat(
        [load_or_empty(f"{DIR}/corrupt_rejects{sfx(s)}.jsonl",
                       ["example_id", "reason"])
         for s in range(NUM_SHARDS)], ignore_index=True))
    sft = pd.DataFrame({"example_id": w["example_id"],
                        "prompt": rag_prompts(w),
                        "completion": as_completion(w["answer"])})
    u.save_jsonl(sft, f"{OUT}/sft{TAG}.jsonl")
    pp = cp.merge(w[["example_id", "question", "passages", "answer"]],
                  on="example_id")
    meta = PAIR_COLS[1:-1]
    pairs = pd.DataFrame({"question_id": pp["example_id"],
                          "prompt": rag_prompts(pp),
                          "chosen": as_completion(pp["answer"]),
                          "rejected": as_completion(pp["rejected"])})
    for c in meta:
        pairs[c] = pp[c].values
    u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
    has = w["passages"].str.len() > 0
    flat = [c for x in v["candidates"] for c in x]
    print("questions written", len(w), "with passages", int(has.sum()),
          "without passages", int((~has).sum()), flush=True)
    print("mean answer words", round(w["answer"].map(u.word_count).mean(), 1),
          flush=True)
    print("candidates found", len(flat), "verified",
          sum(c["verified"] for c in flat), flush=True)
    print("pairs made", len(pairs), "from questions",
          pairs["question_id"].nunique(), flush=True)
    print("rejections by reason", counts(rej["reason"]), flush=True)
    print("pairs by corruption type", counts(pairs["corruption_type"]),
          flush=True)
    print("sft", len(sft), "written to", f"{OUT}/sft{TAG}.jsonl", flush=True)
    with open(f"{DIR}/samples.txt", "w") as f:
        for _, x in pp.head(20).iterrows():
            f.write(r.format_pair_sample(x) + "\n")
        for _, x in w.head(5).iterrows():
            f.write("=" * 80 + "\nFULL ANSWER ID: " + str(x["example_id"])
                    + "\nQ: " + x["question"] + "\n\nANSWER:\n"
                    + x["answer"] + "\n\n")
