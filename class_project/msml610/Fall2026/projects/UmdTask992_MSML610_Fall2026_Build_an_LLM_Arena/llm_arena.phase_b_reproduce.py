# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LLM Arena, Phase B: how the data was made and how to check it
#
# Phase B asks what decoding settings do to the answers of one small model,
# as judged by a local LLM. This notebook records exactly what we ran and
# checks that the files we committed are complete and consistent. The
# analysis itself is in `llm_arena.phase_b_results.ipynb`.
#
# Everything ran on one laptop (MacBook Air, Apple Silicon, 16 GB) with
# Ollama. No paid API or cloud GPU was used.
#
# There are two ways to reproduce our results:
#
# 1. **From the committed files, in minutes and without any model.** The
#    answers and the judge's verdicts are in the repo, and the results
#    notebook recomputes every number from them.
# 2. **From scratch, in about two and a half days on a laptop.** The commands in
#    Section 2 regenerate the answers and the verdicts. A rerun will not give
#    exactly the same text: sampled answers change, and with several requests
#    in flight even greedy answers and verdicts can change in a few places
#    (Section 4). That is why we commit all of them; the committed files, not
#    the seeds, are the record.
#
# ![How the Phase B data is made](figures/phase_b_flow.svg)
#
# | Section | Question |
# | --- | --- |
# | 0 | What did we commit? |
# | 1 | What exactly did we run? |
# | 2 | How do we run it again? |
# | 3 | Are the committed files complete and consistent? |
# | 4 | What comes back identical, and what does not? |
# | 5 | How long did it take? |

# %%
# %pip install --quiet --root-user-action=ignore pyarrow==23.0.1

# %%
# %load_ext autoreload
# %autoreload 2

import hashlib
import logging
import os
import tempfile

import pandas as pd
from IPython.display import display

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_run as larun
import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)
lautils.init_loggers(_LOG)

CONFIG_PATH = "configs/phase_b.json"
# Requests slower than this were stalls (the laptop slept), not generation.
MAX_SECONDS = 3600.0
# Set LIVE_CHECK to True to regenerate a few greedy answers and verdicts with
# a running Ollama server (Section 4). LIVE_ITEMS is how many of each.
LIVE_CHECK = False
LIVE_ITEMS = 8

config = larun.load_config(CONFIG_PATH)
paths = larun.get_paths(config)
store = lautils.load_responses(config["store"])
questions = larun.get_questions(config, None)
judgments = lautils.load_judgments(paths["judgments"])
runs = pd.read_json(paths["run_log"], lines=True)
pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 80)


def describe_file(path: str) -> dict:
    """
    Return the size in MB and the SHA-256 of a file, or mark it as missing.
    """
    if not os.path.exists(path):
        return {"file": path, "MB": None, "sha256": "missing"}
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {"file": path, "MB": round(os.path.getsize(path) / 1e6, 2), "sha256": digest[:16]}


# %% [markdown]
# ## 0. What did we commit?
#
# The table lists every file Phase B produced, with its size and the first 16
# characters of its SHA-256, so anyone can check that their copy is the one we
# analysed. `answers.csv` is the working file the generator appends to; it is
# not committed, because `export` copies it into the Parquet store.

# %%
files = [
    CONFIG_PATH,
    config["store"],
    paths["judgments"],
    paths["calibration"],
    os.path.join(config["out_dir"], "reference_judgments.csv"),
    paths["run_log"],
]
display(pd.DataFrame([describe_file(path) for path in files]))

# %% [markdown]
# - **`configs/phase_b.json`** is the whole experiment: the model, the 17
#   decoding settings, the judge, the seed and the schedule.
# - **`responses/responses.parquet`** is the response store: one row per
#   answer, with the prompt, the answer, the exact sampler values, the seed,
#   why generation stopped, token counts and time.
# - **`runs/phase_b/judgments.csv`** has one row per judge call, with the full
#   text of the judge's reasoning, so every verdict can be read and checked.
#   (`judge` also writes `judge_votes.csv`, the same verdicts as vote log rows;
#   we do not commit it, because `judgments_to_votes()` rebuilds it from the
#   judgments and the store.)
# - **`runs/phase_b/calibration_judgments.csv`** is the judge on MT-Bench
#   items that human experts voted on.
# - **`runs/phase_b/reference_judgments.csv`** has a second judge, Claude Opus
#   5.5, on a sample of 200 turn-1 items (both orders), in the same format.
#   Section 4 explains how it was made and why it cannot be regenerated
#   exactly.
# - **`runs/phase_b/run_log.jsonl`** has one line per command we ran: the
#   time, the arguments, the full config and the server version.

# %% [markdown]
# ## 1. What exactly did we run?
#
# One contestant model, Llama 3.2 3B Instruct (8-bit), answers all 80 MT-Bench
# questions (both turns) under 17 decoding settings. One judge, Qwen2.5 7B
# Instruct (4-bit), compares answers in pairs. Both run in Ollama on the same
# laptop.

# %%
clients = []
for _, entry in runs.iterrows():
    for label, client in entry["clients"].items():
        clients.append({"step": entry["step"], "label": label, **client})
clients = pd.DataFrame(clients).drop_duplicates(["label", "model", "server_version"])
display(clients)

# %%
display(runs[["time", "step", "args"]])

# %% [markdown]
# **What this shows**
#
# - The run log has one line per command, in order. The server version is
#   recorded for every model, because sampler details can change between
#   Ollama releases.
# - The judge decodes greedily (temperature 0) with a 12,288-token context,
#   enough for the longest turn-2 prompt: two turns of two answers of up to
#   1,024 tokens each, plus the reference answer.

# %% [markdown]
# The 17 settings form a grid: greedy decoding, plus five temperatures (0.6
# to 2.2) under three truncation rules: none, top-p 0.9 and min-p 0.1. Every
# setting sets top-k to 0 and the repetition penalty to 1.0 explicitly,
# because Ollama's defaults (top-k 40, repeat penalty 1.1) would otherwise
# truncate every setting a little. The 17th setting repeats `t0.6-topp0.9`
# with seed 1: it is the placebo that measures noise.
#
# The next cell reads the sampler values back from the store and checks them
# against the config, so the store cannot hold answers from a different
# setting than the one it names.

# %%
expected = pd.DataFrame(
    [
        {
            "model": contestant["model"],
            "setting": name,
            **{key: setting[key] for key in lautils.SAMPLER_KEYS},
            "seed": setting.get("seed", config["seed"]),
            "backend_model": contestant["client"]["model"],
        }
        for contestant in config["contestants"]
        for name, setting in {**contestant["settings"], **contestant.get("extra_settings", {})}.items()
    ]
)
settings = lautils.describe_settings(store)
check_columns = [*lautils.SAMPLER_KEYS, "seed", "backend_model"]
merged = expected.merge(settings, on=["model", "setting"], how="outer", suffixes=("_config", "_store"), indicator=True)
same = merged["_merge"].eq("both")
for column in check_columns:
    same &= merged[f"{column}_config"] == merged[f"{column}_store"]
print(f"Settings in the config: {len(expected)}; in the store: {len(settings)}; identical in both: {same.sum()}")
display(settings[["setting", "truncation", "temperature", "top_p", "min_p", "top_k", "repeat_penalty", "seed"]])

# %% [markdown]
# ## 2. How do we run it again?
#
# The commands below rebuild every file from scratch. They are the commands we
# ran, in this order. `llm_arena_run.py` resumes where it stopped, so a step can
# be interrupted and started again without losing work.
#
# ```bash
# OLLAMA_NUM_PARALLEL=4 ollama serve
# ollama pull llama3.2:3b-instruct-q8_0
# ollama pull qwen2.5:7b-instruct-q4_K_M
#
# ./llm_arena_run.py probe                              # sampler and seed checks
# ./llm_arena_run.py generate --per_category 1 --turns 1  # pilot, 8 questions
# ./llm_arena_run.py generate                           # 2,720 answers
# ./llm_arena_run.py export                             # coverage + Parquet store
# ./llm_arena_run.py judge                              # turn 1
# ./llm_arena_run.py calibrate --items 300              # judge vs experts
# ./llm_arena_run.py judge --turns 2                    # turn 2
# ./llm_arena_run.py summary
# ```
#
# `probe` sends each setting to the server, checks that seeds and greedy
# decoding are repeatable, and checks that each "off" value (top-k 0, top-p 1,
# min-p 0, repeat penalty 1) really differs from the server default. In our run
# every check passed on Ollama 0.40.21.

# %% [markdown]
# ## 3. Are the committed files complete and consistent?
#
# Five checks. Each should read as complete, with nothing missing, extra or
# cut short.

# %%
coverage = lautils.check_coverage(store, larun.get_all_contestants(config), questions["question_id"], config["turns"])
print(
    f"Store: {coverage['present'].sum()} of {coverage['expected'].sum()} answers present, "
    f"{coverage['missing'].sum()} missing, {coverage['cut'].sum()} stopped at the {config['max_tokens']}-token cap."
)

# %%
keys = ["question_id", "turn", "first", "second"]
rows = []
for turn in sorted(judgments["turn"].unique()):
    scheduled = larun.get_matches(config, questions, [int(turn)], config["judge"]["questions_per_pair"])
    judged = judgments[judgments["turn"] == turn]
    both = scheduled.merge(judged[keys], on=keys, how="outer", indicator=True)
    rows.append(
        {
            "turn": int(turn),
            "scheduled": len(scheduled),
            "judged": len(judged),
            "judged twice": int(judged.duplicated(keys).sum()),
            "scheduled, not judged": int((both["_merge"] == "left_only").sum()),
            "judged, not scheduled": int((both["_merge"] == "right_only").sum()),
            "no verdict": int((judged["verdict"] == "error").sum()),
        }
    )
display(pd.DataFrame(rows))

# %% [markdown]
# The schedule is drawn with the config's seed, so rebuilding it must give
# exactly the matches the judge saw. Each pair of the 16 main settings meets on
# 8 questions spread over the 8 categories, in both orders (120 pairs x 8 x 2 =
# 1,920 calls), and the placebo pair meets on all 80 questions in both orders
# (160 calls).

# %%
prompt_use = judgments.groupby(["turn", "category"])["prompt_name"].agg(lambda s: ", ".join(sorted(s.unique())))
display(prompt_use.unstack(0))

# %% [markdown]
# The judge used FastChat's prompts as pinned in the code (commit
# `587d5cf`). Math, reasoning and coding questions get the prompt with GPT-4's
# reference answer, as in the MT-Bench paper.

# %%
if os.path.exists(paths["calibration"]):
    calibration = lautils.load_judgments(paths["calibration"])
    raw = lautils.load_mt_bench(config["data_dir"])
    experts = lautils.select_group(lautils.build_vote_log(raw), "expert")
    calibrate_args = runs.loc[runs["step"] == "calibrate", "args"]
    n_items = calibrate_args.iloc[-1].get("items", 300) if len(calibrate_args) else 300
    drawn = lautils.matches_from_votes(experts, n_items=n_items, seed=config["seed"])
    both = drawn.merge(calibration[keys], on=keys, how="outer", indicator=True)
    print(
        f"Calibration: {len(drawn)} matches drawn ({n_items} items x 2 orders), {len(calibration)} judged, "
        f"{int((both['_merge'] != 'both').sum())} differing, {int((calibration['verdict'] == 'error').sum())} without a verdict."
    )
else:
    print("No calibration judgments yet.")

# %% [markdown]
# The last check is about silent truncation. Ollama cuts a prompt that does
# not fit its context window without raising an error, and a judge reply cut
# at its token cap may lose its verdict. So we compare the longest prompt plus
# the reply cap with each model's context window, and count the judge replies
# that ended on their own.

# %%
contestant_ctx = config["contestants"][0]["client"]["num_ctx"]
judge = config["judge"]
judge_calls = {"judging": judgments}
if os.path.exists(paths["calibration"]):
    judge_calls["calibration"] = lautils.load_judgments(paths["calibration"])
rows = [
    {
        "requests": "contestant answers",
        "longest prompt (tokens)": int(store["prompt_tokens"].max()),
        "reply cap": config["max_tokens"],
        "context window": contestant_ctx,
        "fits": bool(store["prompt_tokens"].max() + config["max_tokens"] <= contestant_ctx),
        "replies that ended on their own": f"{(store['finish_reason'] == 'stop').sum()} of {len(store)}",
    }
]
for stage, calls in judge_calls.items():
    rows.append(
        {
            "requests": f"judge, {stage}",
            "longest prompt (tokens)": int(calls["prompt_tokens"].max()),
            "reply cap": judge["max_tokens"],
            "context window": judge["client"]["num_ctx"],
            "fits": bool(calls["prompt_tokens"].max() + judge["max_tokens"] <= judge["client"]["num_ctx"]),
            "replies that ended on their own": f"{(calls['finish_reason'] == 'stop').sum()} of {len(calls)} (longest {calls['completion_tokens'].max()} tokens)",
        }
    )
display(pd.DataFrame(rows))

# %% [markdown]
# **What this shows**
#
# - The store has every answer the config asks for: 17 settings x 80 questions
#   x 2 turns.
# - The judgments are exactly the seeded schedule: no match missing, none
#   extra, none judged twice.
# - The calibration items are exactly the ones the seed draws from the
#   expert votes.
# - Nothing was truncated on the way in. The longest prompt plus the reply cap
#   fits every context window with room to spare, so no question, earlier
#   turn or answer was cut before a model read it.
# - Every judge reply ended on its own, well below its cap, so every verdict
#   was written in full. The contestant answers that did hit their cap are
#   counted in the first check: they are a result of the decoding setting,
#   not an error (see the results notebook, Section 1).

# %% [markdown]
# ## 4. What comes back identical, and what does not?
#
# - **Sampled settings** draw tokens at random with a fixed seed. On one
#   request at a time the seed makes them repeatable, but we sent 4 requests at
#   once, and Ollama batches them. Batching changes the order of floating-point
#   sums and so the last digits of the probabilities; at high temperature one
#   different token early on sends the rest of the answer elsewhere. That is
#   the likely reason why re-running the high-temperature settings gave
#   different answers.
# - **Greedy decoding** (the `greedy` setting and every judge call) picks the
#   most likely token at each step. On one request at a time, the same model
#   build on the same server gives the same text; `probe` checked this before
#   the run. Batching can still flip a near-tie between the two most likely
#   tokens, so a rerun with several requests in flight may change a greedy
#   answer or a verdict in a few places. We did not measure how often.
#
#   Either way, the committed files, not the seeds, are the record of what the
#   models said.
#
# - **The reference judge** (Claude Opus 5.5, on 200 sampled turn-1 items) ran
#   as 20 separate Claude sessions on Dec 10, 2026, each given 20 matches.
#   - The prompts were exactly the FastChat prompts our judge saw, rebuilt
#     with `build_judge_messages()`, with the settings hidden.
#   - The two orders of an item went to different sessions.
#   - Each session was told to judge every match on its own and to end with
#     the verdict tag, and was not allowed to open any other file or run code.
#
#   The sample is drawn with seed 0: 140 items where both answers are
#   complete, 30 with one cut answer and 30 placebo items. A hosted model
#   cannot be pinned to a seed or a build, so these verdicts can be checked
#   but not regenerated exactly; the committed file is the record.
#
# The cell below re-checks greedy decoding live, one request at a time, on a
# few answers and verdicts. It needs Ollama running with both models, so it is
# off by default; set `LIVE_CHECK = True` at the top.

# %%
if LIVE_CHECK:
    contestant = config["contestants"][0]
    greedy = {"greedy": contestant["settings"]["greedy"]}
    sample = questions[questions["turn"] == 1].groupby("category").head(1).head(LIVE_ITEMS)
    sample = questions[questions["question_id"].isin(sample["question_id"])]
    judge = config["judge"]
    picked = judgments[judgments["turn"] == 1].sample(LIVE_ITEMS, random_state=config["seed"])
    with tempfile.TemporaryDirectory() as tmp:
        fresh = lautils.generate_answers(
            sample,
            lautils.make_client(contestant["client"]),
            os.path.join(tmp, "answers.csv"),
            model=contestant["model"],
            settings=greedy,
            turns=[1],
            seed=config["seed"],
            max_tokens=config["max_tokens"],
            progress=False,
        )
        again = lautils.judge_matches(
            store,
            picked[keys],
            lautils.make_client(judge["client"]),
            os.path.join(tmp, "judgments.csv"),
            judge_id=judge["id"],
            prompts=lautils.load_judge_prompts(config["data_dir"]),
            references=lautils.load_reference_answers(config["data_dir"]),
            max_tokens=judge["max_tokens"],
            progress=False,
        )
    stored = store[store["setting"] == "greedy"].merge(fresh[["question_id", "turn", "answer"]], on=["question_id", "turn"], suffixes=("", "_fresh"))
    print(f"Greedy answers identical: {(stored['answer'] == stored['answer_fresh']).sum()} of {len(stored)}")
    verdicts = picked.merge(again[keys + ["verdict"]], on=keys, suffixes=("", "_fresh"))
    print(f"Judge verdicts identical: {(verdicts['verdict'] == verdicts['verdict_fresh']).sum()} of {len(verdicts)}")
else:
    print("Live check skipped (LIVE_CHECK = False).")

# %% [markdown]
# ## 5. How long did it take?
#
# Each answer and each verdict records how long its request took. With 4
# requests in flight the wall-clock time is shorter than the sum, so the sums
# below are an upper bound on the time a single request stream would need.

# %%
stalls = store[store["seconds"] > MAX_SECONDS]
timed = store[store["seconds"] <= MAX_SECONDS]
timing = {"generation": timed, "judging": judgments}
if os.path.exists(paths["calibration"]):
    timing["calibration"] = lautils.load_judgments(paths["calibration"])
display(
    pd.concat(
        {
            stage: df.groupby("turn")["seconds"].agg(requests="size", request_hours=lambda s: s.sum() / 3600, median_seconds="median")
            for stage, df in timing.items()
        }
    ).round(2)
)
print(f"Requests left out as stalls (over {MAX_SECONDS:.0f} s): {len(stalls)}")
display(stalls[["setting", "turn", "question_id", "seconds"]])

# %% [markdown]
# **What this shows**
#
# - **Judging costs four times as much as generating:** 147 request-hours
#   (49 for turn 1, 98 for turn 2) against 37. A judge call reads two full
#   answers, four on turn 2, plus the question and sometimes a reference
#   answer: a median of about 1,000 prompt tokens on turn 1 and 2,000 on turn
#   2, up to about 5,000 when both answers are broken. It then writes only
#   about 110-125 tokens. Most of the judge's time goes into reading.
# - **An answer cut at 1,024 tokens takes about 3.5 times longer to generate**
#   than a complete one (median 96 against 27 seconds on turn 1). Judge calls
#   that include one take 1.4-1.7 times longer.
# - **Wall-clock time** on the MacBook Air, with 4 requests in flight:
#   - generation: about 9 hours, not counting a 28-hour stall while the
#     laptop slept;
#   - turn-1 judging: 12 hours;
#   - calibration: about 3 hours, run one request at a time;
#   - turn-2 judging: about 30 hours.
#
#   Turn-2 judging was slowed by memory: Ollama's server process grew from
#   7 GB to 18 GB over 15 hours and the laptop started swapping. Restarting
#   Ollama mid-run fixed it, and the run resumed where it stopped.
# - **Four turn-1 requests record about 28 hours.** The laptop went to sleep
#   while they were in flight. They are excluded from the timing, but their
#   answers are complete and kept.
