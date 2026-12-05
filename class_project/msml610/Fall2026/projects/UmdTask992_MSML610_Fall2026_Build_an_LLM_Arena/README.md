# LLM Arena: ranking LLMs and decoding settings from pairwise votes

MSML610 Fall 2026 research project, issue
[#992](https://github.com/gpsaggese/gpsaggese.github.io/issues/992).

Team: Amey Hengle ([@AmeyHengle](https://github.com/AmeyHengle)) and Priyanka
Sadam ([@Priyanka06081218](https://github.com/Priyanka06081218)).

## What this project does

We build a small, self-hosted version of Chatbot Arena: voters see two
anonymous answers to the same prompt, pick the better one, and the votes are
turned into a Bradley–Terry ranking with confidence intervals. We use the arena
to study three questions:

1. **Vote budget**: how many votes does a stable ranking need, and does picking
   the most uncertain pairs first reduce that number?
2. **Judge vs. human**: does an LLM judge rank contestants the way human voters
   do, and where does it disagree (for example, a preference for longer answers)?
3. **Category flips**: does the winner change from one kind of prompt to another?

The project has two phases:

- **Phase A** (deadline Dec 7): the contestants are the six models in MT-Bench,
  whose public data already contains expert votes and GPT-4 votes on the same
  answer pairs.
- **Phase B** (deadline Dec 14): the contestants are one open-weight model run at
  several decoding settings (greedy, a recommended preset, min-p, high
  temperature). This is the main new contribution: decoding changes fluency and
  length, which LLM judges are known to reward, while the model's knowledge
  stays fixed.

Both phases share the same code. Every source of votes writes to one vote log,
and every analysis reads only that log.

![Architecture](figures/architecture.svg)

## Status

| Part | State |
|---|---|
| Data layer: MT-Bench download, answer bank, vote log | done |
| Bradley–Terry fit (numpy, MM algorithm) with bootstrap intervals | done |
| Voting session and ipywidgets panel | done |
| Vote budget (Q1), judge audit (Q2), category flips (Q3) | done |
| End-to-end study in `llm_arena.example.ipynb` | done |
| Results notebook `llm_arena.results.ipynb` | done |
| Unit tests (40) and Docker notebook tests | done |
| Collecting our own votes | in progress |
| Gradio voting app | later iteration |
| Phase B: answer generation and LLM judge (`llm_arena_run.py`) | done, runs pending |
| Phase B: analysis | by Dec 14 |

## Files

| File | Content |
|---|---|
| `llm_arena_utils.py` | all the logic, in numbered sections |
| `llm_arena_run.py` | command-line runner for Phase B: probe, generate, export, judge, summary, calibrate |
| `configs/phase_b.json` | Phase B contestants (1 model x 16 decoding settings), judge and judge schedule |
| `responses/responses.parquet` | the response store: every Phase B answer, committed |
| `runs/phase_b/` | working files of Phase B runs: judgments, judge votes, run log (the answers CSV is ignored by git; the store holds it) |
| `llm_arena.API.ipynb` | tour of the functions in `llm_arena_utils.py` |
| `llm_arena.example.ipynb` | end-to-end study: voting session, then every analysis step by step |
| `llm_arena.results.ipynb` | results only: one figure per finding and a plain-text summary |
| `*.py` next to each notebook | Jupytext copy of the notebook, easier to review in a diff |
| `test/test_llm_arena_utils.py` | unit tests |
| `test/test_docker_llm_arena.py` | runs the three notebooks and the unit tests inside Docker |
| `figures/` | diagrams used in the notebooks |
| `votes/arena_votes.csv` | votes we collected with the voting panel, committed |
| `data/` | downloaded data, created on first run, ignored by git |
| `results/` | figures, tables and `summary.txt` written by the results notebook, ignored by git |

## How to run

All commands run from this directory. The Docker setup is the class template,
unchanged.

On macOS with Colima, start the container engine first:

```bash
> colima start
> export DOCKER_ENGINE=docker
```

Build the image and start Jupyter:

```bash
> ./docker_build.sh
> ./docker_jupyter.sh
```

Then open http://localhost:8888 and go to
`git_root/class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena/`.
The first run of `llm_arena.API.ipynb` downloads about 1.4 MB of data from
Hugging Face into `data/`. The notebook installs one extra package, a pinned
`pyarrow`, to read the parquet files.

Run the unit tests inside the container:

```bash
> ./docker_cmd.sh "pip install --quiet --root-user-action=ignore pytest==9.2.0 && cd /git_root && python -m pytest class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena/test/test_llm_arena_utils.py"
```

Run the notebooks in Docker the way the grading test does:

```bash
> ./docker_cmd.sh "pip install --quiet --root-user-action=ignore pytest==9.2.0 && cd /git_root && python -m pytest -m slow class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena/test/test_docker_llm_arena.py"
```

For the findings, run `llm_arena.results.ipynb` (about 30 seconds on a laptop).
It saves every figure to `results/` and prints the summary at the end.

To vote, open `llm_arena.example.ipynb`, set `VOTER` to your id in the voting
cell, run the notebook and use the panel. Each vote is appended to
`votes/arena_votes.csv` straight away, so a session can stop at any time and
resume later without repeating pairs.

## Phase B: generating and judging answers

Phase B runs offline, in bulk, apart from the UI. `llm_arena_run.py`
generates every response once, `export` writes them to the response store
`responses/responses.parquet`, and the voting panel, tournaments and judges
only read the store. Each step appends to a CSV file in `runs/phase_b/`, so it
can be stopped and restarted without repeating work, and with `workers` set it
sends several requests at once.
What to run is set in `configs/phase_b.json`: the contestant models, their
decoding settings, the judge and its schedule, the turns and the token limit.
Adding a model is one more entry under `contestants`; its settings are judged
against every other contestant's.

| Step | Writes | What it does |
|---|---|---|
| `probe` | nothing | checks that the server applies every sampler parameter, its "off" value and the seed |
| `generate` | `answers.csv` | one answer per question, turn and setting, in the answer-bank format |
| `export` | `responses/responses.parquet` | reports the responses still missing, then writes all of them to the response store |
| `judge` | `judgments.csv`, `judge_votes.csv` | FastChat's MT-Bench pairwise prompt on each pair's scheduled questions, both orders, greedy judge; votes in the vote-log format |
| `summary` | nothing | answer lengths, judge diagnostics (ties, position bias, consistency) and first ratings |
| `calibrate` | `calibration_judgments.csv` | the same judge on MT-Bench items the experts voted on, next to GPT-4's agreement on the same items |

**Settings.** The default run is one model, Llama 3.2 3B Instruct, at 16
decoding settings: greedy, plus five temperatures (0.6, 1.0, 1.4, 1.8, 2.2)
each with no truncation, top-p 0.9 or min-p 0.1. The grid gives a rating
curve against temperature for each truncation method, and its
`t0.6-topp0.9` cell is the model's own `generation_config.json` preset.
Both MT-Bench turns are generated, turn 2 continuing the setting's own turn-1
answer: 17 settings x 160 prompts = 2,720 responses. The judge runs on turn 1
unless told otherwise.
`t0.6-topp0.9-seed1` repeats that cell with another seed and is judged only
against it, on every question: a judge should split that pair about evenly,
which gives a noise floor for the other comparisons. Every setting lists all
five sampler parameters (temperature, top_p, top_k, min_p, repeat_penalty),
because a server fills in its own default for any parameter left out;
Ollama's defaults include top_k=40 and a repetition penalty of 1.1. Servers
differ in where they apply min-p relative to temperature, so we record the
server and its version in `runs/phase_b/run_log.jsonl`.

**Judge schedule.** 16 settings make 120 pairs, and judging each pair on all
80 questions in both orders would take 19,200 calls. Like a regular season,
each pair instead plays `questions_per_pair` questions (8 by default), drawn
in turn from the categories, so the 120 pairs cover every question and every
category about equally: 1,920 calls, plus 160 for the seed pair.

**Servers.** The default config uses Ollama on the Mac, through its native API,
which accepts every sampler parameter. Any OpenAI-compatible server also works
(`"kind": "openai"`): llama.cpp's `llama-server` or vLLM with
`"extended_sampling": true`, or a hosted endpoint such as the Hugging Face
router with `"api_key_env": "HF_TOKEN"`. A hosted endpoint usually takes only
temperature and top_p, so the client refuses settings that need more instead
of running them with the provider's defaults.

### Running on a Mac

The models run in Ollama on the Mac itself, where they can use the GPU; the
script runs next to it, outside Docker. With 16 GB of memory the 3B contestant
(8-bit) and the 7B judge (4-bit) fit one at a time.

```bash
> brew install ollama && OLLAMA_NUM_PARALLEL=4 ollama serve
> ollama pull llama3.2:3b-instruct-q8_0
> ollama pull qwen2.5:7b-instruct-q4_K_M
> python3 -m venv ~/.venvs/llm_arena && source ~/.venvs/llm_arena/bin/activate
> pip install -r requirements.txt pyarrow==23.0.1
> export PYTHONPATH=$(git rev-parse --show-toplevel):$(git rev-parse --show-toplevel)/helpers_root
```

With the Ollama app instead, run `launchctl setenv OLLAMA_NUM_PARALLEL 4` and
restart the app; without it the 4 parallel requests just queue. If a model tag
has changed, pick the closest one on ollama.com and update
`configs/phase_b.json`. Then, from this directory:

```bash
> ./llm_arena_run.py probe                       # every row should say ok=True
> ./llm_arena_run.py generate --per_category 1 --turns 1   # pilot: 136 answers
> ./llm_arena_run.py judge --per_category 1 --per_pair 2   # pilot judge
> ./llm_arena_run.py summary
> ./llm_arena_run.py generate                    # 80 questions, both turns: 2,720 answers
> ./llm_arena_run.py export                      # coverage check, then the response store
> ./llm_arena_run.py judge                       # turn 1, 8 questions per pair: 2,080 calls
> ./llm_arena_run.py calibrate --items 300       # downloads MT-Bench from Hugging Face
```

From inside Docker, the script can reach Ollama on the Mac with
`--base_url http://host.docker.internal:11434` if the container engine
supports that host name. Each run also writes its log to `llm_arena_run.py.log`,
which git ignores.

## Design

**Vote log.** One row per vote, from any source (MT-Bench experts, GPT-4, our
voting widget, the Phase B judge). The two contestants are stored in alphabetical
order so that A-vs-B and B-vs-A votes count as the same pair, and the winner is
flipped to match. `shown_first` records which answer the voter saw first when we
know it, which is needed to measure position bias.

| Column | Meaning |
|---|---|
| `vote_id`, `source` | unique id and where the vote came from |
| `question_id`, `category`, `turn` | the prompt |
| `contestant_a`, `contestant_b` | the pair, in alphabetical order |
| `winner` | `a`, `b` or `tie` |
| `judge_type`, `judge_id` | `human`, `llm` or `simulated`, and who voted |
| `shown_first` | `a`, `b`, or empty if unknown |
| `answer_a`, `answer_b`, `words_a`, `words_b` | the answers and their length in words |

**Answer bank.** One row per answer, keyed by question, turn and contestant. The
voting widget draws blind pairs from it. In Phase B it is filled with one model's
answers at each decoding setting, and a contestant id becomes
`<model>|<decoding setting>`.

**Voting.** `ArenaSession` holds the voting logic: it picks a random
(question, pair) the voter has not voted on, shuffles the two answers between
left and right, and appends each vote to the CSV file through the same
`make_vote()` used for MT-Bench. `VotingWidget` is a thin ipywidgets panel on
top, so a Gradio app can reuse the session later. Nothing is revealed after a
vote, so voters are not anchored to the model names or to the MT-Bench
verdicts.

**Ratings.** Bradley–Terry strengths fitted with the MM algorithm of Hunter
(2004), with a tie counted as half a win for each side and one virtual tied game
per pair to keep ratings finite in small samples. Ratings are shown on the Elo
scale (1000 + 400·log10 p). Confidence intervals, rank ranges and the share of
replicates in which each contestant ranks first come from 1,000 bootstrap
resamples of the votes.

**Analyses.** The human reference is the expert votes, as in the MT-Bench paper;
the paper authors' votes are used only in a robustness check.

- *Q2, judge audit.* Every expert vote is paired with GPT-4's vote on the same
  item (question, turn, pair), and every two expert votes on the same item, which
  is how the MT-Bench authors count. Agreement is reported with ties (a tie only
  agrees with a tie) and without (pairs with a tie dropped). Intervals resample
  whole questions. Length preference and self-preference are measured on the
  same matched items for both judges.
- *Q1, vote budget.* A pair is settled when all expert votes order it the same
  way in at least 95% of bootstrap replicates. We measure how many votes random
  subsets need to recover the settled pairs, replay the real votes with three
  pair-selection rules (random, most uncertain, most uncertain with 20% random),
  and simulate closer contestants to plan the human votes for Phase B.
- *Q3, categories.* Ratings are fitted per category; a different leader counts
  as a flip only if it is first in most bootstrap replicates.

Our first check is that `compare_with_paper()` reproduces the vote-pair counts
and agreement rates of Table 5 of the MT-Bench paper.

## Results

To be filled in from `results/summary.txt` after the run on the real data.

## Data

MT-Bench human judgments (Zheng et al., 2023), `lmsys/mt_bench_human_judgments`
on Hugging Face, CC BY 4.0, pinned to commit
`f7d2896d2cc5d80f8b55c2bbc722613555233c25`: 3,355 human votes (experts and the
paper's authors) and 2,400 GPT-4 votes on answers from six models to 80
questions.

## Known limitations

- MT-Bench released one combined GPT-4 verdict per pair, after asking the judge
  in both orders, so position bias cannot be measured on it. Our widget and the
  Phase B judge record the order, so it can be measured there.
- The MT-Bench models (2023) differ much more from each other than decoding
  settings of one model will, so Phase A results set a baseline, not the answer
  for Phase B.

## References

- L. Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*,
  NeurIPS 2023 Datasets and Benchmarks.
- D. R. Hunter, *MM algorithms for generalized Bradley–Terry models*, The Annals
  of Statistics 32(1), 2004.
- W.-L. Chiang et al., *Chatbot Arena: An Open Platform for Evaluating LLMs by
  Human Preference*, ICML 2024.
