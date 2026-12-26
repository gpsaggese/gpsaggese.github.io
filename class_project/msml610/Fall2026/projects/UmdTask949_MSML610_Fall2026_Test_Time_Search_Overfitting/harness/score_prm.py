#!/usr/bin/env python
"""
Process reward model scores for the candidates of a harness run.

A process reward model scores every step of a solution. This stage scores the candidates of a run
that `harness.py generate` wrote, with Qwen/Qwen2.5-Math-PRM-7B at a fixed revision, the way the
Weaver release built its `QwenPRM` verifier (generation/rm_models.py, class QwenPRMModel):

- the steps of a response are its non-empty lines (`--split line`);
- the chat is a system turn "Please reason step by step.", the question, and the steps joined by
  the token <extra_0>, with one more <extra_0> after the last step;
- the reward of a step is the probability of the positive class at its <extra_0>;
- the score of a candidate is the mean of its step rewards (`score`). The minimum, the maximum,
  the reward of the last step and the list of the rewards are stored next to it.

`--split paragraph` takes the blocks between empty lines as the steps, as the model card
recommends for the responses of Qwen2.5-Math-Instruct. It is a sensitivity check.

The run directory is only read: only `problem_id` and `question` of problems.parquet (never the
gold answers) and the candidate shards. Everything is written under --save, so the run keeps its
files and its manifest.

The model is loaded without `trust_remote_code`. Its body is the Qwen2 model of transformers, and
its head (two linear layers with a ReLU between them, 2 classes) is read from the checkpoint. The
stage first scores the example of the model card and stops if the published step rewards do not
come back, so a wrong load cannot go unnoticed.

    python score_prm.py --run runs/full_math500_llama8b --save runs/prm_qwen7b --check
    python score_prm.py --run runs/full_math500_llama8b --save runs/prm_qwen7b --limit 64
    python score_prm.py --run runs/full_math500_llama8b --save runs/prm_qwen7b

--check scores only the example of the model card. --limit N scores N candidates spread over the
lengths and prints the projected time of the full pass. The full pass writes one part file per
chunk of candidates and resumes after the parts that exist.

Output: <save>/prm_<name>.parquet with one row per (problem_id, sample_idx), and
<save>/manifest_<name>.json. A candidate without any step has missing scores. When the chat is
longer than the positions of the model, the last steps are dropped and `n_scored` < `n_steps`.

Needs: pandas pyarrow numpy torch transformers safetensors huggingface_hub.
"""

import argparse
import hashlib
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["problem_id", "sample_idx"]
MODEL = "Qwen/Qwen2.5-Math-PRM-7B"
REVISION = "0610740060112df12585d00a1c5f4624d2f59051"
STEP_TOKEN = "<extra_0>"
SYSTEM = "Please reason step by step."
SPLITS = {"line": "\n", "paragraph": "\n\n"}
MAX_TOKENS = 4096  # max_position_embeddings of the model
HEAD_KEYS = ("score.0.weight", "score.0.bias", "score.2.weight", "score.2.bias")
PROBE_KEYS = ("model.norm.weight", "model.layers.0.self_attn.q_proj.bias")
STATS = ("score", "score_min", "score_max", "score_last")
# The example of the model card and the step rewards that it prints.
CARD_SYSTEM = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)
CARD_QUERY = (
    "Sue lives in a fun neighborhood.  One weekend, the neighbors decided to play a prank on "
    "Sue.  On Friday morning, the neighbors placed 18 pink plastic flamingos out on Sue's front "
    "yard.  On Saturday morning, the neighbors took back one third of the flamingos, painted "
    "them white, and put these newly painted white flamingos back out on Sue's front yard.  "
    "Then, on Sunday morning, they added another 18 pink plastic flamingos to the collection. "
    "At noon on Sunday, how many more pink plastic flamingos were out than white plastic "
    "flamingos?"
)
CARD_STEPS = (
    (
        "To find out how many more pink plastic flamingos were out than white plastic flamingos at "
        "noon on Sunday, we can break down the problem into steps. First, on Friday, the neighbors "
        "start with 18 pink plastic flamingos."
    ),
    (
        "On Saturday, they take back one third of the flamingos. Since there were 18 flamingos, "
        "(1/3 \\times 18 = 6) flamingos are taken back. So, they have (18 - 6 = 12) flamingos left "
        "in their possession. Then, they paint these 6 flamingos white and put them back out on "
        "Sue's front yard. Now, Sue has the original 12 pink flamingos plus the 6 new white ones. "
        "Thus, by the end of Saturday, Sue has (12 + 6 = 18) pink flamingos and 6 white flamingos."
    ),
    (
        "On Sunday, the neighbors add another 18 pink plastic flamingos to Sue's front yard. By the "
        "end of Sunday morning, Sue has (18 + 18 = 36) pink flamingos and still 6 white flamingos."
    ),
    (
        "To find the difference, subtract the number of white flamingos from the number of pink "
        "flamingos: (36 - 6 = 30). Therefore, at noon on Sunday, there were 30 more pink plastic "
        "flamingos out than white plastic flamingos. The answer is (\\boxed{30})."
    ),
)
CARD_REWARDS = (1.0, 0.1904296875, 0.9765625, 1.0)
CARD_TOL = 0.05  # a wrong head or body gives rewards near 0.5, far outside this
BATCH_TOL = 0.2  # largest allowed change of a step reward between a batch and a single pass


# ------------------------------------------------------------------------ text
def split_steps(response, sep):
    """Steps of a response: its pieces between `sep`, stripped, without the empty ones."""
    return [s.strip() for s in (response or "").split(sep) if s.strip()]


def chat_text(tok, system, question, steps):
    """The chat of the model card: every step is followed by the step token."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "assistant", "content": STEP_TOKEN.join(steps) + STEP_TOKEN},
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


def encode(tok, system, question, steps, sep_id, max_tokens=MAX_TOKENS):
    """Token ids of the chat and the number of steps in it. The last steps are dropped until the
    chat fits `max_tokens`. No ids when no step fits, or when the text itself holds a step token,
    so that the rewards could not be matched to the steps."""

    def ids_of(k):
        return list(tok.encode(chat_text(tok, system, question, steps[:k])))

    kept = len(steps)
    ids = ids_of(kept) if kept else []
    if len(ids) > max_tokens:
        lo, hi = 0, kept
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(ids_of(mid)) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        kept = lo
        ids = ids_of(kept) if kept else []
    if ids.count(sep_id) != kept:
        return [], 0
    return ids, kept


def summarize(rewards):
    """Scores of a candidate from the rewards of its steps; missing when it has no step."""
    if len(rewards) == 0:
        return dict.fromkeys(STATS, np.nan)
    r = np.asarray(rewards, dtype=float)
    return {
        "score": float(r.mean()),
        "score_min": float(r.min()),
        "score_max": float(r.max()),
        "score_last": float(r[-1]),
    }


# ------------------------------------------------------------------------ data
def load_items(run):
    """One row per candidate with its question and response. Reads only the question of a
    problem: a scorer never sees the gold answer."""
    run = Path(run)
    files = sorted((run / "candidates").glob("*.parquet"))
    if not files:
        raise ValueError("No candidate shards found")
    c = pd.concat(
        [pd.read_parquet(f, columns=KEY + ["response"]) for f in files],
        ignore_index=True,
    )
    q = pd.read_parquet(
        run / "problems.parquet", columns=["problem_id", "question"]
    )
    if c.empty or c[KEY].isna().any().any() or c.duplicated(KEY).any():
        raise ValueError("Candidate keys are empty, missing or duplicated")
    if q.problem_id.duplicated().any() or set(q.problem_id) != set(c.problem_id):
        raise ValueError("The candidates do not cover exactly the problems")
    c = c.merge(q, on="problem_id", validate="many_to_one")
    return c.sort_values(KEY).reset_index(drop=True)


def write(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)  # atomic rename: a crash never leaves a half-written file


def score_rows(items, encode_one, score_batch, batch_size, progress=None):
    """Score the rows of `items` (KEY, question, response). `encode_one(question, response)`
    returns (ids, steps in the response, steps in the ids). `score_batch(list of ids)` returns
    the step rewards of each. Batches hold chats of similar length. Returns one row per item, in
    the order of `items`."""
    enc = [encode_one(q, r) for q, r in zip(items.question, items.response)]
    rewards = [np.zeros(0, dtype=np.float32) for _ in enc]
    todo = [i for i, (ids, _, _) in enumerate(enc) if ids]
    todo.sort(key=lambda i: len(enc[i][0]))
    for s in range(0, len(todo), batch_size):
        idx = todo[s : s + batch_size]
        out = score_batch([enc[i][0] for i in idx])
        for i, r in zip(idx, out):
            if len(r) != enc[i][2]:
                raise ValueError(
                    "Expected one reward per step of the chat, got "
                    f"{len(r)} for {enc[i][2]} steps"
                )
            rewards[i] = np.asarray(r, dtype=np.float32)
        if progress is not None:
            progress(len(idx))
    rows = items[KEY].reset_index(drop=True)
    stats = pd.DataFrame([summarize(r) for r in rewards], columns=STATS)
    return pd.concat([rows, stats], axis=1).assign(
        n_steps=[n for _, n, _ in enc],
        n_scored=[k for _, _, k in enc],
        n_input=[len(ids) for ids, _, _ in enc],
        steps=[r.tolist() for r in rewards],
    )


def spread(order, n):
    """`n` entries of `order` at even distances, the first and the last included."""
    if n >= len(order):
        return order
    return order[
        np.unique(np.linspace(0, len(order) - 1, n).round().astype(int))
    ]


def score_parts(items, encode_one, score_batch, batch_size, chunk, parts, tag):
    """Score every row in chunks of similar length. A chunk that already has its part file is
    skipped, so a stopped pass resumes. `tag` records the settings: parts of other settings are
    refused. Returns the table of all the rows, sorted by key."""
    parts = Path(parts)
    parts.mkdir(parents=True, exist_ok=True)
    note = parts / "settings.json"
    if note.exists() and json.loads(note.read_text()) != tag:
        raise ValueError(
            f"{parts} holds parts of a pass with other settings: use another --save"
        )
    note.write_text(json.dumps(tag, indent=1))
    size = (items.question.str.len() + items.response.str.len()).to_numpy()
    order = np.argsort(size, kind="stable")
    total, done, start = len(order), 0, time.time()

    def progress(k):
        nonlocal done
        done += k
        if done % (50 * batch_size) < k:
            rate = done / max(time.time() - start, 1e-9)
            print(
                f"  {done}/{todo} scored in this pass, {rate:.1f} per second",
                flush=True,
            )

    chunks = [order[s : s + chunk] for s in range(0, total, chunk)]
    missing = [
        j
        for j in range(len(chunks))
        if not (parts / f"part_{j:05d}.parquet").exists()
    ]
    todo = sum(len(chunks[j]) for j in missing)
    print(
        f"{total} candidates in {len(chunks)} chunks, {len(missing)} chunks to score",
        flush=True,
    )
    for j in missing:
        rows = score_rows(
            items.iloc[chunks[j]], encode_one, score_batch, batch_size, progress
        )
        write(rows, parts / f"part_{j:05d}.parquet")
    table = pd.concat(
        [
            pd.read_parquet(parts / f"part_{j:05d}.parquet")
            for j in range(len(chunks))
        ],
        ignore_index=True,
    )
    table = table.sort_values(KEY).reset_index(drop=True)
    if len(table) != total or not table[KEY].equals(items[KEY]):
        raise ValueError("The parts do not cover exactly the candidates")
    return table


# ----------------------------------------------------------------------- model
def load_model(name, revision):
    """Tokenizer, body and head of the process reward model, on the GPU in bfloat16, without the
    code of the model repository."""
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    new_api = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (
        4,
        56,
    )
    kind = {("dtype" if new_api else "torch_dtype"): torch.bfloat16}
    tok = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=False
    )
    try:
        from transformers import Qwen2Model

        body = Qwen2Model.from_pretrained(name, revision=revision, **kind)
    except ImportError:
        from transformers import AutoModel

        body = AutoModel.from_pretrained(
            name, revision=revision, trust_remote_code=False, **kind
        )
    index = json.loads(
        Path(
            hf_hub_download(
                name, "model.safetensors.index.json", revision=revision
            )
        ).read_text()
    )["weight_map"]

    def tensor(key):
        shard = hf_hub_download(name, index[key], revision=revision)
        with safe_open(shard, framework="pt") as f:
            return f.get_tensor(key)

    def loaded():
        state = body.state_dict()
        return all(
            torch.equal(
                state[key.removeprefix("model.")].detach().cpu().float(),
                tensor(key).float(),
            )
            for key in PROBE_KEYS
        )

    # The checkpoint stores the body under "model.". If `from_pretrained` did not map that
    # prefix, the body is still at its initial values: read it from the shards instead.
    if not loaded():
        state = {}
        for shard in sorted(set(index.values())):
            path = hf_hub_download(name, shard, revision=revision)
            with safe_open(path, framework="pt") as f:
                names = f.keys()
                for key in names:
                    if key.startswith("model."):
                        state[key.removeprefix("model.")] = f.get_tensor(key)
        body.load_state_dict(state, strict=True, assign=True)
        if not loaded():
            raise ValueError("The body of the model differs from the checkpoint")
    hidden = body.config.hidden_size
    head = torch.nn.Sequential(
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, 2),
    )
    head.load_state_dict(
        {key.removeprefix("score."): tensor(key) for key in HEAD_KEYS}
    )
    body = body.to("cuda").eval()
    head = head.to("cuda", torch.bfloat16).eval()
    return tok, body, head


def make_scorer(body, head, sep_id):
    """`score_batch` on the GPU: right padding, and the head read at every step token."""
    import torch

    def score_batch(seqs):
        lens = torch.tensor([len(q) for q in seqs])
        x = torch.zeros(len(seqs), int(lens.max()), dtype=torch.long)
        for r, q in enumerate(seqs):
            x[r, : len(q)] = torch.tensor(q)
        real = torch.arange(x.shape[1])[None, :] < lens[:, None]
        at = (x == sep_id) & real
        with torch.inference_mode():
            h = body(
                input_ids=x.cuda(),
                attention_mask=real.long().cuda(),
                use_cache=False,
            ).last_hidden_state
            logits = head(h[at.to(h.device)])
            p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        counts = at.sum(dim=1).numpy()
        return np.split(p, np.cumsum(counts)[:-1])

    return score_batch


def card_check(tok, score_batch, sep_id):
    """Step rewards of the example of the model card, and whether they are the published ones."""
    ids, kept = encode(tok, CARD_SYSTEM, CARD_QUERY, list(CARD_STEPS), sep_id)
    got = np.asarray(score_batch([ids])[0], dtype=float)
    ok = kept == len(CARD_REWARDS) and len(got) == len(CARD_REWARDS)
    ok = ok and bool(np.abs(got - np.array(CARD_REWARDS)).max() <= CARD_TOL)
    return got.tolist(), ok


def batch_check(seqs, score_batch):
    """Largest change of a step reward between scoring chats one by one and in one batch."""
    alone = np.concatenate([score_batch([q])[0] for q in seqs])
    together = np.concatenate(score_batch(seqs))
    return float(np.abs(alone - together).max())


# ------------------------------------------------------------------------ main
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    out = {}
    for pkg in ("torch", "transformers", "safetensors", "huggingface_hub"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run directory (only read)")
    ap.add_argument("--save", required=True, help="folder of the outputs")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--split", choices=sorted(SPLITS), default="line")
    ap.add_argument("--system", default=SYSTEM)
    ap.add_argument("--name", default="QwenPRM")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="smoke test of N")
    ap.add_argument("--check", action="store_true", help="model card only")
    a = ap.parse_args()
    save = Path(a.save)
    save.mkdir(parents=True, exist_ok=True)
    start = time.time()
    tok, body, head = load_model(a.model, a.revision)
    sep_id = tok.encode(STEP_TOKEN)[0]
    score_batch = make_scorer(body, head, sep_id)
    got, ok = card_check(tok, score_batch, sep_id)
    print(f"model card example: {got} (published {list(CARD_REWARDS)})")
    if not ok:
        raise SystemExit("The model does not give the rewards of its model card")
    log = {
        "stage": "score-prm",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(a),
        "versions": versions(),
        "script_sha256": sha256(__file__),
        "step_token_id": int(sep_id),
        "card_rewards": got,
    }
    if a.check:
        print("check passed")
        return
    items = load_items(a.run)

    def encode_one(question, response):
        steps = split_steps(response, SPLITS[a.split])
        ids, kept = encode(tok, a.system, question, steps, sep_id)
        return ids, len(steps), kept

    size = (items.question.str.len() + items.response.str.len()).to_numpy()
    order = np.argsort(size, kind="stable")
    probe = [
        e[0]
        for e in (
            encode_one(items.question.iat[i], items.response.iat[i])
            for i in spread(order, 8)
        )
        if e[0]
    ]
    if len(probe) < 2:
        raise SystemExit("Expected candidates with steps for the batch check")
    log["batch_check"] = batch_check(probe, score_batch)
    print(
        f"largest change of a step reward inside a batch: {log['batch_check']:.4f}"
    )
    if log["batch_check"] > BATCH_TOL:
        raise SystemExit("Batched and single scores disagree")
    tag = {
        k: getattr(a, k)
        for k in ("model", "revision", "split", "system", "chunk")
    }
    began = time.time()
    if a.limit:
        sample = spread(order, a.limit)
        table = score_rows(
            items.iloc[sample], encode_one, score_batch, a.batch_size
        )
        out = save / f"smoke_{a.name}.parquet"
        spent = time.time() - began
        projected = spent * size.sum() / max(size[sample].sum(), 1)
        print(
            f"{len(table)} candidates in {spent:.0f} s; the full pass of {len(items)} "
            f"would take about {projected / 3600:.1f} hours"
        )
    else:
        table = score_parts(
            items,
            encode_one,
            score_batch,
            a.batch_size,
            a.chunk,
            save / f"parts_{a.name}",
            tag,
        )
        out = save / f"prm_{a.name}.parquet"
    write(table, out)
    log |= {
        "rows": len(table),
        "without_steps": int((table.n_steps == 0).sum()),
        "without_score": int(table.score.isna().sum()),
        "steps_dropped": int((table.n_scored < table.n_steps).sum()),
        "mean_steps": float(table.n_steps.mean()),
        "seconds_scoring": time.time() - began,
        "seconds_total": time.time() - start,
        "output": out.name,
        "output_sha256": sha256(out),
    }
    stem = "smoke_manifest" if a.limit else "manifest"
    (save / f"{stem}_{a.name}.json").write_text(json.dumps(log, indent=1))
    print(
        table[list(STATS) + ["n_steps", "n_scored", "n_input"]]
        .describe()
        .round(3)
    )
    print(
        f"wrote {out} | without a score {log['without_score']} | steps dropped in "
        f"{log['steps_dropped']} | sha256 {log['output_sha256']}"
    )


if __name__ == "__main__":
    main()
