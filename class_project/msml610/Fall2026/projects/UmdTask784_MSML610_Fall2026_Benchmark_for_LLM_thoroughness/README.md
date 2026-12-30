# Benchmark for LLM Thoroughness on Multi-Site Tasks

MSML610 Fall 2026 research project with Prof. GP Saggese (UmdTask784).

Team: Sai Hari Krishnan Gopikrishnan, Mohan Varadaraju Priya, Yash Gudivada

## The question

When a task has many places to act on, like fixing every bare `except:` in a
file, does a model find all of them? And how does that change with the length of
the input (L lines) and the number of places (N)?

We inject N known violations of one rule into real Python code (the standard
library), ask the model to list every violation, and score recall (the share of
the N it found) and false positives. We placed the violations ourselves, so the
score is exact: no human labels and no model judge.

## What we found

All numbers come from the files in `saved_results/` and are reproduced by
`thoroughness.example.ipynb`.

| Experiment | Question | Result |
|---|---|---|
| E1 | How does recall change with L and N? | claude-haiku-5-5 finds at least 93.6% of bare `except:` sites up to 20,000 lines, and 76.2% at 40,000 lines with N = 100. 109 of the 119 misses are in the second half. |
| E2 | Is it the position or the sites? | Moving the last 40% of each document to the front lifts those sites from 0.584 to 0.947 and drops the ones pushed back from 0.909 to 0.737. Position drives the misses. |
| E3 | Does more thinking help? | Recall 0.532 / 0.762 / 0.886 at low / medium / high effort. It helps, but most misses stay at the end. |
| E4 | Does chunking fix it? | Pieces of 4,000 lines reach 0.998, at $0.07 instead of $0.40 per document. |
| A1 | Do other models break too? | At 40,000 lines Sonnet 5.5 stays at 0.93 to 1.00 and GPT-6 Luna drops to 0.70 to 0.87. Qwen3-30B-A3B falls from about 0.70 at 1,000 lines to 0.00 to 0.18 at 5,000, and Qwen3-4B mostly fails the answer format or runs out of output. |
| B1 | Does the model know what it missed? | It is underconfident on long documents, and asking for a self-report lowered recall at 40,000 lines. |
| B2 | Do injected violations look real? | People were at chance for bare `except:`, but claude-haiku-5-5 told injected from real at 0.825 (bare) and 0.921 (docstrings), mostly by remembering the original library. Recognizable sites were not found more often. |

- Paper: [`paper/paper.tex`](paper/paper.tex)
- Blog: [`thoroughness.blog.md`](thoroughness.blog.md)

## Files

| File | What it does |
|---|---|
| `checker_lib.py` | Finds the violations of a rule in Python code (bare `except:`, docstrings that must name every parameter) |
| `inject_lib.py` | Loads the pinned corpus, builds documents with N injected violations, moves (E2) and splits (E4) documents |
| `score_lib.py` | Builds prompts, parses answers, scores recall and false positives |
| `llm_client.py` | Cached calls to Anthropic, OpenAI and OpenAI-compatible servers (every answer stored under a hash of the request) |
| `run_lib.py` | Runs a grid of (N, L, document) cells and writes one result row per call |
| `analysis_lib.py` | Tables and plots of the result rows, with bootstrap intervals and list prices |
| `validity_lib.py` | B2 labeling sheets and their scoring |
| `calibration_lib.py` | B1 analysis: self-reports against measured recall |
| `fit_lib.py`, `serve_vllm_modal.py` | A1b: check that prompts fit an open model's window, serve open models with vLLM on Modal |
| `thoroughness.API.ipynb` | The library step by step, offline (one saved model answer included) |
| `thoroughness.example.ipynb` | Reproduces every experiment from `saved_results/` |
| `thoroughness_utils.py` | Helpers for the two notebooks |
| `saved_results/` | Result rows of every experiment, the B2 sheets and labels, one cached demo answer |
| `corpus_manifest.json` | The 629 pinned Python 3.15.1 standard library files with their sha256 |
| `test/` | Unit tests, plus Docker tests that run both notebooks |

## Run it

Everything runs offline from `saved_results/`. No API key is needed for the
notebooks or the tests.

### With Docker (recommended)

From the project directory:

```bash
./docker_build.sh
```

```bash
./docker_jupyter.sh
```

Open the link it prints, then `thoroughness.API.ipynb` and
`thoroughness.example.ipynb`, and run all cells.

Run the tests inside Docker:

```bash
./docker_cmd.sh "cd /git_root/class_project/msml610/Fall2026/projects/UmdTask784_MSML610_Fall2026_Benchmark_for_LLM_thoroughness && PYTHONPATH=\$PYTHONPATH:. python -m pytest test/test_*.py -k \"not Test_docker\" -q"
```

### Without Docker

The corpus is pinned to Python 3.15.1 and every file must match its sha256, so
use that exact version. On macOS, Homebrew's `python@3.15` passes. On Linux,
uv's Python 3.15.1 fails the check (its `ssl.py` is patched), so use Docker or a
Python built from source (for example with pyenv).

```bash
python3.15 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## How to read the results

- L is the number of lines and N is the number of violations. Recall is the
  share of the violations that the model finds, and a complete answer finds all
  of them.
- There are two rules. "Bare except" means that an `except` must name an
  exception type. "Undocumented parameters" means that a docstring must mention
  every parameter of its function.
- Every document comes from the 629 pinned files and a seed, so every machine
  builds the same ones.
- The notebooks show the class version, with 5 documents per cell. The
  ThoroughBench paper uses 10 documents for its main cell (bare `except:`,
  N = 100, 40,000 lines). [`saved_results/README.md`](saved_results/README.md)
  lists which files each experiment of the paper uses.

## Reproduce an experiment

Paid runs need `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`). Always do a dry run
first: it prints the number of calls, which ones are cached, and with
`--count_tokens` the exact input tokens.

```bash
python run_lib.py --provider anthropic --model claude-haiku-5-5 --rule bare_except --ns 10 100 --ls 5000 10000 20000 40000 --n_docs 5 --modes list --max_tokens 64000 --out results/e1_bare.jsonl --dry_run --count_tokens
```

Drop `--dry_run --count_tokens` to run it. The other experiments add one option
to the same command: `--rotate 0.4` (E2), `--effort low` or `--effort high
--max_tokens 128000` (E3), `--chunk_lines 4000` (E4), `--self_report` (B1).
Then plot, for example:

```bash
python analysis_lib.py results/e1_bare.jsonl --plot recall_vs_length --png results/e1.png --title "Recall against length" --table results/e1.csv
```

## Data and cost

- `results/` and `cache/` are git-ignored. The full model answers (cache) and
  the A1 serving records are in the team Google Drive folder
  ["MSML610 Thoroughness - results and cache"](https://drive.google.com/drive/folders/1qyBhu9J2v-I7Z7tXkQCIFMqnyIV7akl1)
  (ask the team for access).
- `thoroughness.example.ipynb` prints the list price of every saved result file.
  The E1 to E4 answers cost about $27 at Anthropic list prices.

## Design decisions

- Ground truth by construction: every base document is checked clean before
  injection, and the checker must find exactly the injected lines after it.
- Natural sites (undone real fixes) and synthetic sites (added blocks), with
  decoys, so looking added does not give the answer away. Recall is reported per
  kind.
- List mode for long documents: a 40,000-line rewrite would not fit any output
  limit.
- Every call is cached, so results can be rescored without paying again.
