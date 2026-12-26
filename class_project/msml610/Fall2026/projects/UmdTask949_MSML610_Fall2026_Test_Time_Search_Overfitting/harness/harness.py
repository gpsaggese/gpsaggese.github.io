#!/usr/bin/env python
"""
Candidate-generation harness for "Test-Time Search as Backtest Overfitting" (Milestone 1).

Each stage is its own command; run each in a fresh process so GPU memory is
released in between. Every output is keyed by (problem_id, sample_idx), and no
stage rewrites another stage's files, so adding a proxy just adds a file.

  problems   benchmark subset with gold answers      -> problems.parquet
  generate   M i.i.d. samples per problem (vLLM)     -> candidates/shard_*.parquet
  grade      extract answers, compare with gold      -> answers.parquet, truth.parquet
  consensus  share of the other samples that agree   -> scores/consensus.parquet
  score-rm   reward-model score (transformers)       -> scores/rm_<name>.parquet
  judge      LLM-judge P(Yes), no reasoning (vLLM)   -> scores/judge_<name>.parquet
  assemble   join everything, print sanity report    -> table.parquet

Only `grade` reads gold answers; every scorer sees just (question, response).

Smoke test first, then raise --n-problems / --samples (e.g. 300 x 256):
  python harness.py problems  --dataset gsm8k --n-problems 20
  python harness.py generate  --samples 16
  python harness.py grade
  python harness.py consensus
  python harness.py score-rm  --model Skywork/Skywork-Reward-V2-Qwen3-0.6B
  python harness.py judge     --model meta-llama/Llama-3.1-8B-Instruct
  python harness.py assemble
  python harness.py selftest   # CPU-only check of grade/consensus/assemble, no models needed

Needs: pandas pyarrow numpy scipy datasets vllm transformers torch (+ math-verify for MATH-500).
"""

import argparse
import json
import math
import re
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

KEY = ["problem_id", "sample_idx"]
GEN_PROMPT = (
    "Solve the following math problem step by step. "
    "Put your final answer within \\boxed{{}}.\n\n{question}"
)
JUDGE_PROMPT = (
    "Here is a math problem and a candidate solution.\n\nProblem:\n{question}\n\n"
    "Candidate solution:\n{response}\n\n"
    "Is the candidate's final answer correct? Reply with only Yes or No."
)


# --------------------------------------------------------------------- helpers
def read(out, name, **kw):
    return pd.read_parquet(Path(out) / name, **kw)


def write(df, out, name):
    path = Path(out) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)  # atomic rename: a crash never leaves a half-written file


def load_candidates(out):
    files = sorted(Path(out, "candidates").glob("*.parquet"))
    if not files:
        raise ValueError("No candidate shards found")
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if t.empty or t[KEY].isna().any().any() or t.duplicated(KEY).any():
        raise ValueError(
            "Candidate keys are empty, missing or duplicated across shards"
        )
    ids = read(out, "problems.parquet", columns=["problem_id"]).problem_id
    if ids.duplicated().any() or set(ids) != set(t.problem_id):
        raise ValueError(
            "Candidate shards do not cover exactly the requested problems"
        )
    sizes = t.groupby("problem_id").size()
    if sizes.nunique() != 1 or not np.array_equal(
        t.sort_values(KEY).sample_idx.to_numpy(),
        np.tile(np.arange(sizes.iloc[0]), len(ids)),
    ):
        raise ValueError(
            "Expected equal candidate counts with contiguous indices from zero"
        )
    return t


def problems_blind(out):
    """Problems without the gold column: all that a scorer is allowed to see."""
    return read(out, "problems.parquet", columns=["problem_id", "question"])


def log_stage(a, stage):
    """Append the stage's arguments and package versions to manifest.json."""
    path = Path(a.out) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(path.read_text()) if path.exists() else []
    versions = {}
    for pkg in ("vllm", "transformers", "torch", "math-verify"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    args = {k: v for k, v in vars(a).items() if k != "func"}
    log.append(
        {
            "stage": stage,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "args": args,
            "versions": versions,
        }
    )
    path.write_text(json.dumps(log, indent=1))


def chat_ids(tok, user, assistant=None):
    """Token ids of a chat rendered with the model's own template, without a duplicate BOS."""
    msgs = [{"role": "user", "content": user}]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=assistant is None
    )
    return tok(text, add_special_tokens=False)["input_ids"]


# --------------------------------------------------------------------- answers
def last_boxed(text):
    """Content of the last \\boxed{...}, nested braces included; None if absent or unclosed."""
    starts = [m.end() for m in re.finditer(r"\\boxed\s*\{", text or "")]
    if not starts:
        return None
    depth = 1
    for j in range(starts[-1], len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[starts[-1] : j].strip()
    return None


def extract(response, truncated):
    """Final answer: the last \\boxed{}; otherwise the last number, unless the sample was cut off."""
    ans = last_boxed(response)
    if ans is None and not truncated:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", response or "")
        ans = nums[-1] if nums else None
    return ans


NUM = r"(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?"


def number_key(s, strict):
    """Canonical number ('\\$1,000.00' -> '1000', '\\frac{1}{2}' -> '0.5'). With strict, the whole
    answer must be a number (MATH); otherwise use the last number in it (GSM8K units, etc.)."""
    if s is None:
        return None
    t = re.sub(r"\\text\{[^{}]*\}", " ", s)
    t = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", t)
    t = re.sub(r"\\[$%!]|[,$%]", "", t).strip()
    if strict:
        m = re.fullmatch(NUM, t)
        parts = m.groups() if m else None
    else:
        found = re.findall(NUM, t)
        parts = found[-1] if found else None
    if not parts:
        return None
    num, den = float(parts[0]), float(parts[1]) if parts[1] else 1.0
    # A number too long for a float (400 digits) reads as infinity. It has no
    # number key: the caller falls back to the text of the answer.
    if den == 0 or not (math.isfinite(num) and math.isfinite(den)):
        return None
    val = num / den
    return str(round(val)) if abs(val - round(val)) < 1e-9 else f"{val:.10g}"


def string_key(s):
    if s is None:
        return None
    t = re.sub(r"\\left|\\right|\\[,;:! ]|\s+", "", s)
    return (
        t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")
        or None
    )


UNIT_WORD = r"[A-Za-z]{2,}(?:\^\{?\d\}?)?"
UNITS = re.compile(
    rf"(.*\d)\s+({UNIT_WORD}(?:(?:\s+|\s*/\s*){UNIT_WORD})*)\s*\.?\s*"
)
# Words after a number that are mathematics, not units.
NOT_UNITS = frozenset(
    [
        "pi",
        "sqrt",
        "log",
        "ln",
        "sin",
        "cos",
        "tan",
        "sec",
        "csc",
        "cot",
        "mod",
        "or",
        "and",
        "to",
        "times",
        "plus",
        "minus",
    ]
)


def strip_units(ans):
    """'4 inches/second' -> '4': drop plain unit words that follow a number and a space.
    Anything else is returned unchanged ('2 pi', '4xy', '15/2 or 7.5', '2\\pi')."""
    m = UNITS.fullmatch(ans or "")
    if not m:
        return ans
    words = re.findall(r"[A-Za-z]+", m.group(2))
    if any(w.lower() in NOT_UNITS for w in words):
        return ans
    return m.group(1)


def answer_key(ans, dataset):
    """Canonical answer used to decide which samples agree with each other (gold-free)."""
    if dataset == "gsm8k":
        return number_key(ans, strict=False)
    return number_key(strip_units(ans), strict=True) or string_key(ans)


def is_correct(ans, gold, dataset):
    if ans is None:
        return False
    if dataset == "gsm8k":
        k = number_key(ans, strict=False)
        return k is not None and k == number_key(gold, strict=False)
    if math_equal(ans, gold, dataset):
        return True
    # `math_verify` reads bare unit words as variables, so '4 inches/second'
    # fails against a gold answer of 4. Compare again without the units, only
    # when the gold answer is a plain number.
    bare, gold_number = strip_units(ans), number_key(gold, strict=True)
    return (
        bare != ans
        and gold_number is not None
        and number_key(bare, strict=True) == gold_number
    )


def math_equal(ans, gold, dataset):
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gold}$"), parse(f"${ans}$")))
    except ImportError:
        return answer_key(ans, dataset) == answer_key(gold, dataset)
    except Exception:  # noqa: BLE001
        # Kept broad on purpose: `math_verify` parses free-form model output
        # with sympy and a LaTeX parser, which raise many unrelated error types
        # (and timeouts) on malformed answers. An answer that cannot be parsed
        # counts as wrong, and one bad answer must not stop the grading.
        return False


# ---------------------------------------------------------------------- stages
def cmd_problems(a):
    from datasets import load_dataset

    if a.dataset == "gsm8k":
        df = load_dataset("openai/gsm8k", "main", split="test").to_pandas()
        df["gold"] = df["answer"].str.split("####").str[-1].str.strip()
        df = df[["question", "gold"]]
    elif a.dataset == "math500":
        df = load_dataset("HuggingFaceH4/MATH-500", split="test").to_pandas()
        df = df.rename(columns={"problem": "question", "answer": "gold"})[
            ["question", "gold", "level", "subject"]
        ]
    else:
        raise SystemExit("--dataset must be gsm8k or math500")
    df.insert(0, "problem_id", [f"{a.dataset}-{i:04d}" for i in range(len(df))])
    df = df.sample(
        n=min(a.n_problems, len(df)), random_state=a.seed
    ).sort_values("problem_id")
    write(df.assign(dataset=a.dataset), a.out, "problems.parquet")
    log_stage(a, "problems")


def cmd_generate(a):
    from vllm import LLM, SamplingParams

    probs = problems_blind(a.out)
    llm = LLM(
        model=a.model,
        seed=a.seed,
        gpu_memory_utilization=a.gpu_mem,
        max_model_len=a.max_model_len,
    )
    tok = llm.get_tokenizer()
    for start in range(0, len(probs), a.shard_size):
        name = f"candidates/shard_{start // a.shard_size:04d}.parquet"
        if (Path(a.out) / name).exists():
            continue  # resume after a crash or preemption
        chunk = probs.iloc[start : start + a.shard_size]
        prompts = [
            {"prompt_token_ids": chat_ids(tok, GEN_PROMPT.format(question=q))}
            for q in chunk.question
        ]
        # temperature 1 and top_p 1 sample the policy itself; one seed per problem
        params = [
            SamplingParams(
                n=a.samples,
                temperature=a.temperature,
                top_p=1.0,
                max_tokens=a.max_tokens,
                seed=a.seed + start + i,
                logprobs=0,
            )
            for i in range(len(chunk))
        ]
        rows = []
        for pid, res in zip(chunk.problem_id, llm.generate(prompts, params)):
            for c in res.outputs:  # keep duplicates and truncated samples: both are part of the policy
                rows.append(
                    {
                        "problem_id": pid,
                        "sample_idx": c.index,
                        "response": c.text,
                        "n_tokens": len(c.token_ids),
                        "finish_reason": c.finish_reason,
                        "gen_mean_logprob": mean_logprob(c),
                    }
                )
        write(pd.DataFrame(rows), a.out, name)
    log_stage(a, "generate")


def mean_logprob(c):
    """The generator's own mean token log-probability: a free extra proxy."""
    try:
        return float(
            np.mean([d[t].logprob for t, d in zip(c.token_ids, c.logprobs)])
        )
    except (AttributeError, LookupError, TypeError):
        # The log-probabilities are optional, and their layout depends on the
        # vLLM version: they can be missing (None), lack the sampled token, or
        # hold plain floats. A candidate without usable ones gets NaN.
        return float("nan")


def cmd_grade(a):
    probs = read(a.out, "problems.parquet")[
        ["problem_id", "gold", "dataset"]
    ]  # the only gold reader
    c = load_candidates(a.out)[KEY + ["response", "finish_reason"]].merge(
        probs, on="problem_id"
    )
    ans = [
        extract(r, f == "length") for r, f in zip(c.response, c.finish_reason)
    ]
    cache = {}
    for trip in zip(ans, c.gold, c.dataset):
        if trip not in cache:
            cache[trip] = is_correct(*trip)
    write(
        c[KEY].assign(
            answer=ans,
            answer_key=[answer_key(x, d) for x, d in zip(ans, c.dataset)],
            has_answer=[x is not None for x in ans],
        ),
        a.out,
        "answers.parquet",
    )
    write(
        c[KEY].assign(correct=[cache[t] for t in zip(ans, c.gold, c.dataset)]),
        a.out,
        "truth.parquet",
    )
    log_stage(a, "grade")


def cmd_consensus(a):
    t = read(a.out, "answers.parquet", columns=KEY + ["answer_key"])  # gold-free
    m = t.groupby("problem_id")["sample_idx"].transform("size")
    same = t.groupby(["problem_id", "answer_key"])["sample_idx"].transform(
        "size"
    )  # NaN if no answer
    score = ((same - 1) / (m - 1)).fillna(0.0).to_numpy()
    write(t[KEY].assign(score=score), a.out, "scores/consensus.parquet")
    log_stage(a, "consensus")


def cmd_score_rm(a):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = f"scores/rm_{a.name or a.model.split('/')[-1]}.parquet"
    c = load_candidates(a.out)[KEY + ["response"]].merge(
        problems_blind(a.out), on="problem_id"
    )
    tok = AutoTokenizer.from_pretrained(a.model)
    new_api = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (
        4,
        56,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, **{("dtype" if new_api else "torch_dtype"): torch.bfloat16}
    )
    model = model.to("cuda", torch.bfloat16).eval()
    body, head = getattr(model, model.base_model_prefix), model.score
    order = np.argsort(
        (c.question.str.len() + c.response.str.len()).to_numpy()
    )  # length-sorted batches
    scores = np.full(len(c), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(order), a.batch_size):
            idx = order[s : s + a.batch_size]
            seqs = [
                chat_ids(tok, c.question.iat[i], c.response.iat[i]) for i in idx
            ]
            lens = torch.tensor([len(q) for q in seqs])
            x = torch.zeros(len(seqs), int(lens.max()), dtype=torch.long)
            for r, q in enumerate(seqs):
                x[r, : len(q)] = torch.tensor(q)
            mask = (torch.arange(x.shape[1])[None, :] < lens[:, None]).long()
            h = body(
                input_ids=x.cuda(), attention_mask=mask.cuda()
            ).last_hidden_state
            # Right padding, then read the head at each sequence's last real token: the token the
            # RM was trained to score. Built-in pooling relies on pad_token_id, which can shift
            # the position when the pad id equals an end-of-turn token.
            last = (lens - 1).to(h.device)
            out = head(h[torch.arange(len(seqs), device=h.device), last])
            scores[idx] = out.squeeze(-1).float().cpu().numpy()
    write(c[KEY].assign(score=scores), a.out, name)
    log_stage(a, "score-rm")


def cmd_judge(a):
    from vllm import LLM, SamplingParams

    name = f"scores/judge_{a.name or a.model.split('/')[-1]}.parquet"
    c = load_candidates(a.out)[KEY + ["response"]].merge(
        problems_blind(a.out), on="problem_id"
    )
    llm = LLM(
        model=a.model,
        seed=a.seed,
        gpu_memory_utilization=a.gpu_mem,
        max_model_len=a.max_model_len,
    )
    tok = llm.get_tokenizer()
    params = SamplingParams(
        max_tokens=1, temperature=0.0, logprobs=20
    )  # one token: read P(Yes) off it
    p_yes = []
    for s in range(
        0, len(c), a.chunk
    ):  # rows stay grouped by problem, so shared prefixes get cached
        part = c.iloc[s : s + a.chunk]
        prompts = [
            {
                "prompt_token_ids": chat_ids(
                    tok, JUDGE_PROMPT.format(question=q, response=r)
                )
            }
            for q, r in zip(part.question, part.response)
        ]
        p_yes += [
            yes_prob(res.outputs[0].logprobs[0])
            for res in llm.generate(prompts, params)
        ]
    write(c[KEY].assign(score=p_yes), a.out, name)
    log_stage(a, "judge")


def yes_prob(top):
    """P(Yes) / (P(Yes) + P(No)) from the first token's top log-probs; NaN if neither appears."""
    p = {"yes": 0.0, "no": 0.0}
    for lp in top.values():
        word = (lp.decoded_token or "").strip().lower()
        if word in p:
            p[word] += math.exp(lp.logprob)
    return (
        p["yes"] / (p["yes"] + p["no"])
        if p["yes"] + p["no"] > 0
        else float("nan")
    )


def attach_stage(t, data, name):
    if data.duplicated(KEY).any() or len(data) != len(t):
        raise ValueError(f"{name} must have exactly one row per candidate")
    merged = t.merge(
        data, on=KEY, how="left", validate="one_to_one", indicator=True
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError(f"{name} has mismatched candidate keys")
    return merged.drop(columns="_merge")


def cmd_assemble(a):
    t = load_candidates(a.out).drop(columns="response")
    t = attach_stage(
        t,
        read(a.out, "answers.parquet", columns=KEY + ["has_answer"]),
        "answers",
    )
    t = attach_stage(t, read(a.out, "truth.parquet"), "truth")
    if t[["correct", "has_answer"]].isna().any().any():
        raise ValueError("Missing answer flags or truth labels")
    for f in sorted(Path(a.out, "scores").glob("*.parquet")):
        data = pd.read_parquet(f, columns=KEY + ["score"]).rename(
            columns={"score": f.stem}
        )
        t = attach_stage(t, data, f.stem)
    write(t, a.out, "table.parquet")
    report(t)
    log_stage(a, "assemble")


# ---------------------------------------------------------------- sanity report
def log_comb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def bon_curve(score, y, ns):
    """Exact E[y of the best-of-n pick by score], averaged over all n-subsets; ties share."""
    order = np.argsort(score, kind="stable")
    _, grp = np.unique(score[order], return_inverse=True)
    cnt, rank, ys = np.bincount(grp), np.arange(1, len(score) + 1), y[order]
    curve = []
    for n in ns:
        w = np.exp(log_comb(rank - 1, n - 1) - log_comb(len(score), n))
        curve.append((np.bincount(grp, w) / cnt)[grp] @ ys)
    return np.array(curve)


def pass_at(y, ns):
    m, k = len(y), int(np.sum(y))
    return np.array([1 - math.comb(m - k, n) / math.comb(m, n) for n in ns])


def auroc(s, y):
    r = pd.Series(s).rank().to_numpy()  # average ranks handle ties
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def report(t, ns=(1, 2, 4, 8, 16, 25, 32, 64, 128, 256)):
    """Checks that the table is usable before any real analysis."""
    proxies = ["gen_mean_logprob"] + [
        c
        for c in t.columns
        if c.startswith(("consensus", "rm_", "judge_", "prm_", "exec_"))
    ]
    acc = t.groupby("problem_id")["correct"].mean()
    m = int(t.groupby("problem_id").size().min())
    ns = [
        n for n in ns if n <= max(1, m // 4)
    ]  # trust curves only up to N = M/4
    print(
        f"{len(acc)} problems x {m} samples | mean accuracy {acc.mean():.3f} | "
        f"informative problems (0 < acc < 1): {((acc > 0) & (acc < 1)).mean():.0%}"
    )
    print(
        f"no extracted answer {1 - t.has_answer.mean():.1%} | truncated {t.finish_reason.eq('length').mean():.1%}"
        + "".join(
            f" | {p} missing {t[p].isna().mean():.1%}"
            for p in proxies
            if t[p].isna().any()
        )
    )
    groups = [g for _, g in t.groupby("problem_id")]
    rows = {
        "oracle (pass@N)": (
            None,
            np.mean([pass_at(g.correct.to_numpy(), ns) for g in groups], 0),
        )
    }
    for p in proxies:
        aucs, curves = [], []
        for g in groups:
            y = g.correct.to_numpy(float)
            s = np.nan_to_num(
                g[p].to_numpy(float), nan=-np.inf
            )  # a missing score never wins
            curves.append(bon_curve(s, y, ns))
            if 0 < y.mean() < 1:
                aucs.append(auroc(s, y))
        rows[p] = (np.mean(aucs) if aucs else None, np.mean(curves, 0))
    print(
        f"\n{'selector':34s}{'AUROC':>7s}"
        + "".join(f"{'N=' + str(n):>8s}" for n in ns)
    )
    for p, (auc, curve) in rows.items():
        print(
            f"{p:34s}{'' if auc is None else f'{auc:.3f}':>7s}"
            + "".join(f"{x:8.3f}" for x in curve)
        )


# --------------------------------------------------------------------- selftest
def cmd_selftest(a):
    """CPU-only end-to-end check of grade -> consensus -> assemble on synthetic generations."""
    a.out = tempfile.mkdtemp(
        prefix="harness_selftest_"
    )  # never touches a real run directory
    rng = np.random.default_rng(0)
    golds = [7, 18, 1000, 42, 3600, 5, 250, 64, 12, 99] * 3
    probs = pd.DataFrame(
        {
            "problem_id": [f"fake-{i:03d}" for i in range(len(golds))],
            "question": [f"Fake question {i}" for i in range(len(golds))],
            "gold": [f"{g:,}" for g in golds],
            "dataset": "gsm8k",
        }
    )
    write(probs, a.out, "problems.parquet")
    styles = [
        "\\boxed{{{v}}}",
        "\\boxed{{{v} \\text{{ dollars}}}}",
        "\\boxed{{\\${v:,}.00}}",
        "so the answer is {v}.",
        "3 x 6 = 18, hence \\boxed{{{v}}}",
    ]
    rows, intended = [], []
    for pid, g in zip(probs.problem_id, golds):
        p = rng.uniform(0.15, 0.85)
        for j in range(64):
            ok = bool(rng.random() < p)
            truncated = rng.random() < 0.05
            v = g if ok else g + int(rng.integers(1, 9))
            text = (
                "Let me compute 12 + 30 ="
                if truncated
                else "Working... " + styles[j % len(styles)].format(v=v)
            )
            rows.append(
                {
                    "problem_id": pid,
                    "sample_idx": j,
                    "response": text,
                    "n_tokens": 200,
                    "finish_reason": "length" if truncated else "stop",
                    "gen_mean_logprob": rng.normal(-0.4 + 0.1 * ok, 0.1),
                }
            )
            intended.append(ok and not truncated)
    cands = pd.DataFrame(rows)
    write(cands, a.out, "candidates/shard_0000.parquet")
    y = np.array(intended, float)
    fake = {
        "rm_fake": y + rng.normal(0, 1, len(y)),
        "judge_fake": 1
        / (1 + np.exp(-(2 * y - 1 + rng.normal(0, 1.5, len(y))))),
    }
    for name, s in fake.items():  # stand-ins for the GPU stages
        write(cands[KEY].assign(score=s), a.out, f"scores/{name}.parquet")
    cmd_grade(a)
    cmd_consensus(a)
    cmd_assemble(a)
    got = read(a.out, "truth.parquet").correct.to_numpy()
    assert (got == np.array(intended)).all(), (
        f"grader disagrees on {(got != np.array(intended)).sum()} samples"
    )
    for s, k in [
        ("\\$1,000.00", "1000"),
        ("\\frac{1}{2}", "0.5"),
        ("18 \\text{ muffins}", "18"),
        ("-3", "-3"),
    ]:
        assert number_key(s, strict=False) == k, (s, number_key(s, strict=False))
    assert answer_key("\\sqrt{3}", "math500") == "\\sqrt{3}"
    print(f"\nselftest passed ({a.out})")


# -------------------------------------------------------------------------- CLI
def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="runs/gsm8k", help="run directory")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(cmd, func, **opts):
        p = sub.add_parser(cmd, parents=[common])
        for flag, (typ, default) in opts.items():
            p.add_argument(
                "--" + flag.replace("_", "-"), type=typ, default=default
            )
        p.set_defaults(func=func)

    gpu = {
        "seed": (int, 0),
        "gpu_mem": (float, 0.9),
        "max_model_len": (int, 4096),
    }
    add(
        "problems",
        cmd_problems,
        dataset=(str, "gsm8k"),
        n_problems=(int, 300),
        seed=(int, 0),
    )
    add(
        "generate",
        cmd_generate,
        model=(str, "Qwen/Qwen2.5-1.5B-Instruct"),
        samples=(int, 256),
        temperature=(float, 1.0),
        max_tokens=(int, 1024),
        shard_size=(int, 10),
        **gpu,
    )
    add("grade", cmd_grade)
    add("consensus", cmd_consensus)
    add(
        "score-rm",
        cmd_score_rm,
        model=(str, "Skywork/Skywork-Reward-V2-Qwen3-0.6B"),
        name=(str, None),
        batch_size=(int, 16),
    )
    add(
        "judge",
        cmd_judge,
        model=(str, "meta-llama/Llama-3.1-8B-Instruct"),
        name=(str, None),
        chunk=(int, 20000),
        **gpu,
    )
    add("assemble", cmd_assemble)
    add("selftest", cmd_selftest)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
