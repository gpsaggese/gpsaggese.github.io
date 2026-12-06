# AI Knowledge Management for Development Teams

Decision-aware question answering over Architecture Decision Records (ADRs):
extract each decision, link it to the code it governs, and answer "why was this
designed this way?" with citations, abstaining when no rationale is recorded.

- Master issue: gpsaggese/gpsaggese.github.io#745
- Team: Gowtham S, Surendra Kumar, Saurabh Gujar
- Spec: `research/ideas/draft.AI_Knowledge_Management_Development.md`

## Status

- The project is split along the two lanes of the workflow diagram
  ([docs/architecture.md](docs/architecture.md)):

| PR   | Content                                                       | Status      |
| :--- | :------------------------------------------------------------ | :---------- |
| PR 1 | Project skeleton from the course template                      | Merged      |
| PR 2 | Offline half: records, code links, graph, staleness, gaps        | Merged      |
| PR 3 | Online half: search, routing, cited answers, verifier, UI       | This PR     |

- This directory includes both the offline foundation and the online pipeline
- It runs on 10 decision records of `eclipse-edc/Connector` at one pinned commit
- Generated answers and embedding search use an OpenAI API key; offline builds,
  BM25 retrieval, and tests can run without one

# The Online Half

## What It Does

- PR 3 builds on the records, code links, graph, staleness scores, and gap
  rankings introduced in PR 2
- **Hybrid search:** chunks decision records and code, combines BM25 keyword
  search with embedding similarity, and merges results using reciprocal rank
  fusion. BM25 retrieval also works without an API key.
- **Question routing:** routes questions to decision records, code search, or
  graph lookups. Supports rule-based routing and model-based routing for
  selecting graph operations.
- **Decision graph expansion:** adds linked code and related decisions to the
  answer context, follows replacement chains, and identifies newer decisions
  that affect an older record.
- **Answers with citations:** generates answers grounded in retrieved records
  and code, links claims to their sources, and abstains when no rationale is
  recorded.
- **Citation verification:** checks cited evidence with an NLI model, removes
  unsupported claims, and abstains when no supported answer remains.
- **Decision warnings:** carries staleness, missing code links, and replacement
  information into the answer so readers can assess the evidence.
- **Plain-language explanations:** adds optional “In plain words” summaries,
  codebase term definitions, and explanations of each decision's pipeline
  stages.
- **Web interface:** provides Decisions, Ask, Evaluation, and Documentation gaps
  views, with source drawers, pipeline traces, a verifier threshold slider, and
  B0–B4 comparisons.
- **Evaluation tools:** adds answer evaluation across B0–B4, routing and intent
  question sets, grading sheets, and result reports.
- **Online tests and packaging:** adds tests for retrieval, routing, expansion,
  answers, verification, explanations, and HTTP endpoints, and packages the UI
  assets with `adrqa`.

## Layout

- `src/adrqa/`: the offline and online pipeline package
- `src/adrqa/static/`: web interface scripts, styles, and HTML
- `tests/`: unit, HTTP, and corpus integration tests
- `specs/`: design notes, corpus measurements, and draft answer keys
- `specs/04-online-pipeline.md`: retrieval, routing, answering, and verification
- `specs/05-evaluation.md`: evaluation design and B0–B4 comparisons
- `specs/06-runtime.md`, `specs/07-ui.md`: runtime and interface design notes
- `eval/`: reports, grading sheets, and prior evaluation artifacts
- [docs/architecture.md](docs/architecture.md): the full architecture, both halves
- `docs/offline-guide.md`: the previous PR 2 README
- `*.API.ipynb`, `*.example.ipynb`, `*_utils.py`: offline demonstrations and
  utilities
- `Dockerfile`, `docker_*.sh`: the course container setup
- `requirements.txt`: original course packages plus online dependencies
- `pyproject.toml`: package metadata, runtime dependencies, and UI package data

# How to Run

## With Docker (Course Setup)

- The course notebooks, paired Python files, utility module, Dockerfile, and
  Docker scripts remain available. The notebooks demonstrate the offline
  pipeline; use the CLI and web interface above for the online pipeline.

- `requirements.txt` includes both the original course packages and the online
  dependencies. The package's runtime dependencies are also declared in
  `pyproject.toml`. The existing `requirements.lock` covers PR 2 only and does
  not install the online dependencies.

- Build and enter the course container:

```bash
./docker_build.sh
./docker_bash.sh
```

- Inside the container, change to this project directory, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m adrqa build
python -m pytest
```

## Without Docker

- Run these commands from this project directory. You need Python 3.11 or newer
  and git.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
```

- On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`.

- Copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL`
  to enable generated answers. Set `OPENAI_EMBEDDING_MODEL` for hybrid search.
  Keep `.env` out of version control.

```bash
.venv/bin/python -m adrqa doctor
```

- `doctor` checks configuration and lists the chat models available to your key.
  Before the first build, it also reports the clone and offline data as missing.
  Run `build`, then run `doctor` again.

- Hugging Face uses its default cache directory unless you set `HF_HOME`. B4
  verification downloads its NLI model on first use.

## Build and Ask Questions

- Build the offline knowledge base, search index, and decision explanations:

```bash
.venv/bin/python -m adrqa build
```

- Without an API key, the build produces offline data, search chunks, and
  template explanations. Embedding generation requires a key; generated answers
  require a key and a chat model.

- Inspect retrieved evidence:

```bash
.venv/bin/python -m adrqa retrieve "Why was the Atomikos transaction extension removed?"
```

- Generate an answer, optionally with a plain-language summary:

```bash
.venv/bin/python -m adrqa ask "Why was the Atomikos transaction extension removed?" --config B4
.venv/bin/python -m adrqa ask "Why was the Atomikos transaction extension removed?" --config B4 --plain
```

- The `--config` option selects which features participate:

| Configuration | Features |
| --- | --- |
| B0 | Code-only retrieval and answers |
| B1 | Adds decision records |
| B2 | Adds code links and routing |
| B3 | Adds decision-aware context expansion |
| B4 | Adds citation verification; the full pipeline |

## Web Interface

```bash
.venv/bin/python -m adrqa ui
```

- Open `http://localhost:8610`. The server listens on the local machine; press
  Ctrl+C to stop it.

- **Decisions:** inspect each record through Parse, Link to code, Graph,
  Staleness, and Index, with explanations of the pipeline output.
- **Ask:** view answers and their routing, retrieval, expansion, generation,
  verification, and outcome stages. Compare B0–B4 and inspect how the verifier
  threshold affects the result.
- **Evaluation:** compare answers to the evaluation questions across
  configurations.
- **Documentation gaps:** inspect complex modules with limited decision
  coverage.

- Citations and file names open source excerpts in a side drawer. Answers can
  include plain-language summaries and definitions of codebase terms. API
  responses and embeddings are cached in `.cache/`; new questions and changed
  models or prompts can incur API usage.

- To regenerate decision explanations:

```bash
.venv/bin/python -m adrqa explain
```

## Tests

```bash
.venv/bin/python -m pytest
```

- The tests use fake model responses and do not require an API key. Tests marked
  `corpus` require the generated build artifacts and are skipped until those
  artifacts exist. The tokenizer may download its encoding data on first use.

# Results

## Evaluation

- Run the answer comparison and write `eval/results.md`:

```bash
.venv/bin/python -m adrqa eval
```

- Grade answers using `eval/grading_sheet.csv`, save the completed grades as
  `eval/grades.csv`, and rerun the evaluation to incorporate them. Unchanged
  model requests reuse cached responses.

- Run routing and intent evaluations:

```bash
.venv/bin/python -m adrqa eval-routing --set routing
.venv/bin/python -m adrqa eval-routing --set routing_general
.venv/bin/python -m adrqa eval-intent
```

- `eval/` includes existing evaluation artifacts, the historical
  `before_verifier_fix/` snapshot, and PR 2's `offline_results.md`. These are
  results from prior runs. Running evaluation writes new reports into this
  directory. The answer keys in `specs/gold/` are drafts awaiting a second
  reviewer.

# Design Choices and Tuning Knobs

## Design Choices

- **Pinned commit**: records and code are read at one SHA for reproducible
  inputs
- **No checkout**: `GitStore` reads git objects directly, avoiding Windows path
  limits
- **Hybrid retrieval**: keyword and embedding ranks are combined using
  reciprocal rank fusion
- **Decision-aware context**: linked code and replacement records help explain
  how decisions evolved
- **Verified answers**: B4 checks cited evidence and removes unsupported claims
  before returning an answer
- **Caching**: embeddings and model responses are reused when their inputs and
  models are unchanged
- **Offline continuity**: `lizard==1.25.0` preserves PR 2's complexity
  measurements

## Tuning Knobs

| Knob                    | Setting                            | Where                      |
| :---------------------- | :--------------------------------- | :------------------------- |
| Chat model              | A model available to your key      | `OPENAI_CHAT_MODEL`        |
| Embedding model         | Model used for vector search       | `OPENAI_EMBEDDING_MODEL`   |
| Router                  | Model-based or rule-based routing  | `ROUTER`                   |
| Pipeline configuration  | B0 through B4                      | `--config`                 |
| Stale warning threshold | 15 by default                      | `STALE_WARN_THRESHOLD`     |
| Verification threshold  | 0.5 by default                     | `NLI_THRESHOLD`            |
| Model cache directory   | Hugging Face default               | `HF_HOME`                  |

# Known Limits and Next Steps

## Known Limits

- **Corpus coverage**: answers use the 10 selected records and their linked code
- **Linking precision**: name-based links can include unrelated files, affecting
  retrieved context
- **Staleness**: commit counts are a warning signal; they include implementation
  commits
- **Verification**: NLI scores estimate support from cited text and depend on
  the chosen threshold
- **Answer keys**: the labels in `specs/gold/` are drafts awaiting a second
  reviewer
- **Dependency lock**: `requirements.lock` covers PR 2 only; use
  `requirements.txt` for the online pipeline

## Next Steps

- Review the answer keys with a second teammate
- Run the corpus tests after building the knowledge base
- Rerun the online evaluations with the selected chat and embedding models
- Update the graph for new commits instead of rebuilding at one pinned SHA
