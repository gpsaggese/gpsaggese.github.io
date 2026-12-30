# Agentic EDA Bake-off

This harness runs several EDA agents over the same datasets and records the
results in one scorecard. It is part of the Agentic Data Science project; see
`../docs/plan.md`. It was first merged in `gpsaggese/tutorials#706` and moved
here when that repo was archived.

Each existing agent, plus a couple of external baselines, gets wrapped behind
one interface. The harness then runs all of them on a fixed set of datasets and
produces a single table that compares them.

## Usage

From the repo root (inside the dev container):

```bash
python research/agentic_data_science/bakeoff/run_bakeoff.py --list
python research/agentic_data_science/bakeoff/run_bakeoff.py --run
python research/agentic_data_science/bakeoff/run_bakeoff.py --run --agent dummy --dataset uci_heart
pytest research/agentic_data_science/bakeoff/test
```

`--run` writes `results/scorecard.csv`.

## Layout

| File | Contents |
|---|---|
| `datasets.py` | `Dataset` and the registry of the four datasets |
| `agents.py` | `Agent` interface, `AgentResult`, `DummyAgent` |
| `scoring.py` | `Scorecard` / `ScoreRow`, CSV output |
| `run_bakeoff.py` | CLI |
| `benchmarks.py` | Benchmark loaders and scorers |
| `dabstep_scorer.py` | Official DABstep scorer (vendored) |
| `download_benchmarks.py` | Download, sample and check the benchmarks |
| `benchmark_sample.json` | Fixed task sample used by every run |
| `task_agents.py` | Agents that answer benchmark tasks |
| `run_benchmarks.py` | Run agents on the benchmarks and summarize |
| `da_agent_port.py` | DA-Agent's prompt, actions and loop, run without Docker |
| `data/` | local cache for real datasets (not committed) |
| `results/` | run outputs (not committed) |

## Interfaces

An agent implements `name` and `run(dataset) -> AgentResult`. The harness calls
`agent.timed_run(dataset)`, which times the run and turns an exception into a
recorded failure, so one broken agent does not stop the bake-off.

For each (agent, dataset) pair, the scorecard records `runs_ok`, `runtime_s`,
`n_insights` and the error. The `insight_quality` and `code_quality` columns are
already in the schema but stay blank until the scoring PR fills them.

## Datasets

The four datasets are `uci_heart` (classification), `nyc_taxi` (regression),
`openaq` (regression) and `amazon_reviews` (text). `load()` returns a small
synthetic sample with the real schema, so everything runs offline.
`load(real=True)` reads `data/<name>.csv` or a wired `real_loader`. If neither
exists it raises, naming the source.

## Benchmarks

The datasets above have no answer key. For Milestone 1 we score agents on four
public benchmarks with known answers, using each benchmark's own scoring rules
(`benchmarks.py`):

| Name    | Benchmark         | Tasks we use               | Data source                     |
| :------ | :---------------- | :------------------------- | :------------------------------ |
| dabench | InfiAgent-DABench | 256 dev questions          | GitHub                          |
| qrdata  | QRData            | 411 questions              | GitHub                          |
| dacode  | DA-Code           | 71 tasks with text answers | GitHub + Google Drive (`gdown`) |
| dabstep | DABstep           | 10 dev tasks               | Hugging Face                    |

Every agent runs on the same 50 tasks per benchmark, listed in
`benchmark_sample.json` (seed 0). DABstep has only 10 tasks with public answers,
so all 10 are used. Two DA-Code tasks (`di-text-026`, `data-sa-061`) were removed from the
sample because their folders ship only a `README.md` and no data, so DA-Code
has 48 tasks; the summary counts only tasks in the sample.

```bash
pip install -U gdown huggingface_hub brotli
python research/agentic_data_science/bakeoff/download_benchmarks.py --download
python research/agentic_data_science/bakeoff/download_benchmarks.py --check
```

Google Drive often refuses scripted downloads of DA-Code's `source.zip`. If it
does, download it in a browser from
<https://drive.google.com/file/d/1eM_FVT1tlY4XXp6b7TrKzgTWOvskrjTs/view> (3.4 GB),
then run:

```bash
python research/agentic_data_science/bakeoff/download_benchmarks.py --download \
  --dacode-zip ~/Downloads/source.zip
```

`--check` confirms, for every sampled task, that its data files exist, that the
gold answer scores 1, and that an empty answer scores 0.

Limits to keep in mind when reading results:
- DA-Code: 429 of its 500 tasks are scored on files the agent writes (CSV, plots,
  models). They are not used here
- DABstep: its 450 test answers are hidden; scoring them needs a leaderboard
  submission
- InfiAgent-DABench: question 734 is skipped because its label repeats an answer
  name with different values

## Running agents on the benchmarks

`run_benchmarks.py` runs agents on the sampled tasks and scores their answers
(`task_agents.py`). Every agent gets the same prompt and the same model, set by
`BAKEOFF_MODEL`, so differences come from the agent.

| Agent         | What it is                              | Needs                                    |
| :------------ | :-------------------------------------- | :--------------------------------------- |
| `claude_code` | Claude Code, headless (Agent SDK)       | Claude Code login or `ANTHROPIC_API_KEY` |
| `smolagents`  | Hugging Face smolagents `CodeAgent`     | `BAKEOFF_MODEL` (LiteLLM id) and its key |
| `da_agent`    | DA-Agent from DA-Code, run locally      | `BAKEOFF_MODEL` (LiteLLM id) and its key |
| `open_ds_star`| OpenDsStar, IBM's open DS-STAR          | `BAKEOFF_MODEL`, `pip install OpenDsStar`|
| `oracle`      | Returns the gold answer (pipeline test) | nothing                                  |

```bash
pip install claude-agent-sdk smolagents litellm OpenDsStar
export BAKEOFF_MODEL=anthropic/claude-sonnet-5   # same model for every agent
python research/agentic_data_science/bakeoff/run_benchmarks.py --agents oracle --limit 3
python research/agentic_data_science/bakeoff/run_benchmarks.py --agents claude_code --limit 2
python research/agentic_data_science/bakeoff/run_benchmarks.py --update-prices --summary
```

Each run appends one line to `results/benchmark_runs.jsonl` (answer, score,
tokens, cost, time, error); runs already there are skipped, so an interrupted
run resumes. `--summary` prints accuracy per agent and benchmark with a 95%
bootstrap confidence interval, tokens and dollars per task, and dollars per
correct answer. Runs on a free OpenRouter model (`...:free`) are priced at the
paid rate of the same model, so agents can be compared on cost; get the rates
once with `run_benchmarks.py --update-prices`. Agents work in `results/work/`, on copies of the
data files. The steps of each run (code, tool calls, outputs and errors, with long
fields cut in the middle) go to `results/traces/<agent>/<benchmark>/<task_id>.json`,
named in the run's `trace_file`, for failure analysis. Every prompt also asks for a final
`CONFIDENCE: <0-100>` line, the agent's estimated probability that its answer is
scored correct; it is stored as `confidence` and removed from the answer before
scoring.

A run records an `error` only when something on our side failed, such as the
model API (a wrong key, an outage). An agent that gives up, runs out of steps,
or writes code its sandbox refuses simply fails the task (score 0, reason in
`extra.gave_up`), so `--retry-errors` reruns only the real errors. The runner
stops before the first task if a setting is missing (e.g. `BAKEOFF_MODEL` for
the LiteLLM agents, or a non-Claude model for `claude_code`), at once on a usage
quota such as OpenRouter's free daily limit, and after 5 errors in a row.

DA-Agent normally runs its actions in a Docker container. `da_agent_port.py`
keeps its prompt, actions and loop (copied from DA-Code, MIT license) and runs
the actions in the task's working directory instead, so no Docker is needed.

## Adding an agent

1. Subclass `Agent` with a wrapper that adapts the existing agent
   (`schema_agent`, `intermediate_v0_timeseries_agent`, AgenTUI, PandasAI) to
   `run(dataset) -> AgentResult`.
2. Add it to `agents.all_agents()`.
3. Run `run_bakeoff.py --run`. The new agent appears in the scorecard.
