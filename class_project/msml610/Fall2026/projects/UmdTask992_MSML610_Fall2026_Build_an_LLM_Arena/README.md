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
| Unit tests for the above | done |
| Voting widget (ipywidgets) | next |
| Vote budget (Q1), judge audit (Q2), category flips (Q3) | next |
| End-to-end study in `llm_arena.example.ipynb` | next |
| Gradio voting app | later iteration |
| Phase B: decoding settings as contestants | by Dec 14 |

## Files

| File | Content |
|---|---|
| `llm_arena_utils.py` | all the logic, in numbered sections |
| `llm_arena.API.ipynb` | tour of the functions in `llm_arena_utils.py` |
| `llm_arena.example.ipynb` | end-to-end study (being built) |
| `*.py` next to each notebook | Jupytext copy of the notebook, easier to review in a diff |
| `test/test_llm_arena_utils.py` | unit tests |
| `test/test_docker_llm_arena.py` | runs both notebooks inside Docker |
| `figures/` | diagrams used in the notebooks |
| `data/` | downloaded data, created on first run, ignored by git |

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
> ./docker_cmd.sh "pip install --quiet pytest==9.2.0 && cd /git_root && python -m pytest class_project/msml610/Fall2026/projects/UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena/test/test_llm_arena_utils.py"
```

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

**Ratings.** Bradley–Terry strengths fitted with the MM algorithm of Hunter
(2004), with a tie counted as half a win for each side and one virtual tied game
per pair to keep ratings finite in small samples. Ratings are shown on the Elo
scale (1000 + 400·log10 p). Confidence intervals, rank ranges and the share of
replicates in which each contestant ranks first come from 1,000 bootstrap
resamples of the votes.

## Data

MT-Bench human judgments (Zheng et al., 2023), `lmsys/mt_bench_human_judgments`
on Hugging Face, CC BY 4.0, pinned to commit
`f7d2896d2cc5d80f8b55c2bbc722613555233c25`: 3,355 expert votes and 2,400 GPT-4
votes on answers from six models to 80 questions.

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
