# Benchmarking Data Science Agents

- **Goal**: Put published agent benchmark results into one table that can be
  inspected and reproduced offline
- **Input**: Public SWE-bench, GAIA and MLE-bench leaderboard snapshots, and
  the DSBench results published in its paper
- **Output**:
  - A unified table in `data/scores.csv.gz`
  - Raw snapshots and their provenance in `data/raw/`; hand-typed results in
    `data/manual/`
  - A model alias map and a benchmark taxonomy in `data/`
  - Notebooks showing the schema, benchmark coverage and cross-benchmark analysis
- **Users**: Students and researchers comparing submitted systems within a benchmark

## Team and Project Scope

| Team Member | Contributions |
| :---------- | :------------ |
| Yaswanth (`Yashu16`) | Docker setup, SWE-bench loader, API notebook; cross-benchmark correlation analysis |
| Aksshaj (`AksshajErigisetty`) | GAIA loader, time plot, example notebook, README; GAIA reproducibility audit |
| Rahul (`rahulcs6104`) | Schema, validation, downloads, unified table, upstream PR; MLE-bench, DSBench, model aliases, taxonomy; research paper |

- Course project: [issue #934][issue]
- Specification: [Benchmarking Data Science Agents][spec]
- The project collects published results; it runs an agent only in the
  adapted GAIA audit (see Reproducibility Audit)
- The benchmarks' metrics measure different tasks
  - Compare scores within the same benchmark and split
  - `model` holds one canonical name per model, so a model can be found on
    several benchmarks; cross-benchmark rank analysis uses this shared identity

## Quick Start

- Start Docker Desktop
- From an existing repository checkout, initialize the shared helpers dependency:

  ```bash
  > git -c submodule.helpers_root.url=https://github.com/gpsaggese/helpers.git \
      submodule update --init helpers_root
  > PROJECT_PATH=class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents
  > cd "$PROJECT_PATH"
  > export DOCKER_ENGINE=docker
  > ./docker_build.sh
  ```

- Run the Docker wrappers from a repository path without spaces
  - The shared wrapper currently uses unquoted filesystem paths
  - The direct Docker commands below support paths containing spaces
- Launch JupyterLab and open the URL printed by the command:

  ```bash
  > ./docker_jupyter.sh
  ```

- Run notebook cells from top to bottom, with the project directory as the kernel's
  working directory:
  - `benchmarking_agents.example.ipynb`: inspect the committed results and time plot
  - `benchmarking_agents.API.ipynb`: schema, loader, alias and taxonomy
    walkthrough
- Read the compressed table directly in Python:

  ```python
  import pandas as pd

  scores = pd.read_csv(
      "data/scores.csv.gz",
      keep_default_na=False,
      na_values={"cost_usd": [""]},
  )
  ```

- The explicit CSV options preserve empty published names and missing numeric costs
- The committed data needs no download or API credentials

## Data Provenance

- The SWE-bench and GAIA snapshots were retrieved on 2026-11-23, MLE-bench on
  2026-12-01; the DSBench rows were typed in on 2026-12-01
- The table contains 17,735 score rows after exact duplicate removal
- Every row records a `source_url` and `retrieved` date

| Benchmark | Published Source | Recorded Revision | Score Rows | Retrieved |
| :-------- | :--------------- | :---------------- | :--------- | :-------- |
| SWE-bench | [Leaderboard JSON][swe-source] | `193160a463a435d05cf44a1fa9dc5eac832113c3` | 323 | 2026-11-23 |
| GAIA | [Public results dataset][gaia-source] | `4b950a33b8d76784ea3dc2e660c7823a0fde03c0` | 17,271 | 2026-11-23 |
| MLE-bench | [README leaderboard table][mle-source] | `507f92e1138bb6e40dac5c6ee7a6758e6424bf97` | 112 | 2026-12-01 |
| DSBench | [Paper, Tables 4 and 6][dsbench-source] | arXiv v3 (2025-04-11) | 29 | 2026-12-01 (typed) |

- `data/raw/provenance.json` records the source, revision, retrieval date, and SHA256
  of each saved snapshot
- `build_scores_table()` checks snapshot hashes before parsing
- SWE-bench, MLE-bench and DSBench percentages are converted to fractions;
  GAIA scores are already fractions
- One row represents a submission at one difficulty
  - SWE-bench and DSBench use `all`
  - GAIA uses `all`, `level1`, `level2`, and `level3`
  - MLE-bench uses `low`, `medium`, `high`, and `all` (competition complexity)
  - Null difficulty scores are skipped and logged; zero scores are retained
- Empty GAIA model families remain `model_raw=""` with `model="unknown"`
- Exact duplicate rows are removed; distinct submissions by the same model remain
- `date` describes a submission; `retrieved` describes the saved snapshot
- GAIA means in the example are submission averages, not question-weighted scores
- The time plot reconstructs a cumulative best from dates in one saved snapshot
  - It uses overall scores, a maximum per date, and a cumulative maximum
  - It does not represent an archive of historical daily leaderboards

### MLE-bench and DSBench

- MLE-bench publishes its leaderboard as a markdown table in its README
  - Only the main table is read: the README says its "Additional Leaderboard
    Submissions" are not comparable
  - The score is "Any Medal (%)" over 75 Kaggle competitions, as a fraction;
    the `±` error bars are dropped
- DSBench publishes results only in its paper, so `data/manual/dsbench.csv`
  holds the rows of Tables 4 and 6 typed in by hand, with the table of each
  row
  - `data/manual/sources.json` records the paper version and the typing date
  - Data analysis uses task-level accuracy (the paper's headline number);
    data modeling uses the Relative Performance Gap, which measures model
    quality, while "task success" counts only bug-free runs
  - The `Human` baseline rows are left out: they aren't agents

## Model Aliases

- Leaderboards spell the same model differently, e.g., `claude-sonnet-4` and
  `claude-4-sonnet`, so `data/model_aliases.csv` maps each spelling to one
  canonical name; `model_raw` keeps the published name
- Canonical names follow the vendor's naming, `<family>-<version>-<size>`,
  e.g., `claude-3.7-sonnet`, `gpt-4o`, `gemini-3-pro`
  - Snapshot dates and `preview` or `experimental` tags are dropped, unless
    the dated versions are different releases (e.g., DeepSeek-V3 and
    DeepSeek-V3-0324 stay apart)
  - The June and October 2024 Claude 3.5 Sonnet are different models: dated
    names map to `claude-3.5-sonnet-20240620` or `claude-3.5-sonnet-20241022`,
    and an undated name stays `claude-3.5-sonnet`, since it can be either
  - Ensembles and undisclosed models map to `unknown`
- An alias applies to every benchmark (`all`) or to one benchmark
  - DSBench's "Claude", "Gemini" and "GPT-4" are specific versions (paper
    Appendix A), while a bare GAIA `claude` can be any version and stays as
    it is
- The file is rejected if a key repeats, a canonical name is empty, or an
  alias leads to another alias
- With the aliases, 27 models have an overall score on 2+ benchmarks, 7 on 3+
  and 1 on all 4 (GPT-4o)
  - Shared models per pair: SWE-bench and GAIA 23, SWE-bench and MLE-bench 7,
    GAIA and MLE-bench 5, GAIA and DSBench 4, SWE-bench and DSBench 3,
    MLE-bench and DSBench 2

## Benchmark Taxonomy

- `data/taxonomy.csv` classifies 9 benchmarks by task style, metric, task
  count and the tools an agent needs
  - The 4 benchmarks in the table, plus DA-Code, DataSciBench, DABstep,
    InsightBench and BLADE from the repo's survey in
    `research/agentic_data_science/deep-research-report.md`
  - `in_table` says whether the benchmark's results are in the scores table
- Task style and tools are our classification, from each benchmark's paper
- `plot_taxonomy_heatmap()` draws the benchmark x tool grid

## Cross-benchmark Analysis

- `get_model_scores()` selects one overall split per benchmark:
  SWE-bench Verified, GAIA test, MLE-bench main and DSBench data analysis
- It reduces multiple submissions from the same model to the maximum score
  across agents; the median is shown as a sensitivity check
- `compute_rank_correlations()` reports pairwise Spearman correlations over
  shared models, plus the shared-model count and a 95% bootstrap interval
  - Models are resampled with replacement using a fixed seed
  - Pairs with fewer than five shared models are reported as `NA`; this
    excludes the three DSBench pairs rather than silently lowering the cutoff
- `compute_level_stability()` compares rankings across GAIA difficulty levels
  within validation and test, and MLE-bench low/medium/high
- The heatmap annotates each coefficient with `n`; scatter plots show shared
  models, and the radar plot compares within-benchmark rank percentiles
- The GAIA/MLE-bench pair has only five models and changes sign under median
  aggregation; GAIA's test-level stability count also includes opaque numeric
  labels, so interpret both results cautiously
- Scores are not directly comparable across benchmarks: resolved rate,
  accuracy, medal rate and RPG measure different outcomes
  - The analysis compares rankings, not raw score magnitudes
  - Overlap is small and intervals may be wide; model versions, evaluation
    dates, scaffolds and tools also differ
  - Correlation describes association, not causation or a universal ranking

## Research Paper and Blog

- `paper/paper.pdf` reports the analysis: the unified table, the
  cross-benchmark rank correlations, the stability across difficulty levels,
  and the adapted GAIA audit
- `paper/paper.tex` holds the title and abstract and includes one file per
  section (`paper/01_introduction.tex` to `paper/08_code_and_data.tex`) and
  `paper/reference.tex`
- `paper/figures/make_figures.py` regenerates the four figures from the
  committed data with the plotting functions of `benchmarking_agents_utils.py`
- Rebuild the PDF from the repo root with
  `make -C <project dir>/paper RUN_LATEX_ACTIONS="--skip_action open_pdf"`;
  `paper/Makefile` links to the shared `papers/template/Makefile`
- `benchmarking_agents.blog.md` summarizes the results of the paper in a short
  blog post; its figures are in `benchmarking_agents.blog.figs/`

## Structure of the Dir

| Directory | Description |
| :-------- | :---------- |
| `benchmarking_agents.blog.figs/` | Figures of the blog post |
| `data/` | Compressed unified table, model alias map, benchmark taxonomy |
| `data/raw/` | Saved snapshots and hash-stamped provenance |
| `data/audit/` | Fixed GAIA IDs, audit results, configuration, and pilot archives |
| `data/manual/` | Results typed in from papers (DSBench) and their source |
| `paper/` | Research paper: LaTeX sections, references, and the built PDF |
| `paper/figures/` | Paper figures and the script that draws them |
| `test/` | Utility tests, notebook integration tests, and small fixtures |

## Description of Files

- Python and Markdown files, alphabetical by path:

| File | Description | Cluster |
| :--- | :---------- | :------ |
| `benchmarking_agents.API.py` | Paired API notebook source | Notebooks |
| `benchmarking_agents.blog.md` | Blog post summarizing the paper | Paper |
| `benchmarking_agents.example.py` | Paired example analysis source | Notebooks |
| `benchmarking_agents_utils.py` | Schema, loaders, table builder, downloads, and analysis helpers | Shared Utilities |
| `docker_scripts.README.md` | Shared Docker wrapper reference | Infrastructure |
| `fetch_leaderboards.py` | Download snapshots or rebuild the table offline | Data Collection |
| `gaia_scorer.py` | Unchanged official GAIA scorer; see provenance and license | Audit |
| `paper/figures/make_figures.py` | Regenerate the paper figures from the committed data | Paper |
| `README.md` | Setup, provenance, refresh, and review instructions | Documentation |
| `run_gaia_audit.py` | Resumable, budget-limited GAIA validation audit | Audit |
| `test/__init__.py` | Test package marker | Tests |
| `test/test_benchmarking_agents_utils.py` | Offline utility tests | Tests |
| `test/test_docker_template.py` | Docker notebook integration tests | Tests |
| `test/test_run_gaia_audit.py` | Offline audit CLI and durable accounting tests | Tests |

## Description of Executables

- `fetch_leaderboards.py` collects data or rebuilds the saved table
- `run_gaia_audit.py` freezes or resumes the adapted GAIA validation audit
- Shell scripts manage the project image and container sessions
- Detailed wrapper flags are described in [docker_scripts.README.md](docker_scripts.README.md)

| Command | Purpose |
| :------ | :------ |
| `./docker_build.sh` | Build the project image |
| `./docker_jupyter.sh` | Start JupyterLab in the image |
| `./docker_cmd.sh "<command>"` | Execute a command in a temporary container |
| `./docker_bash.sh` | Start an interactive container shell |
| `./docker_exec.sh` | Enter a running project container |
| `./docker_clean.sh` | Remove project Docker images and containers |
| `./docker_push.sh` | Publish the project image when explicitly needed |
| `./run_jupyter.sh` | Jupyter entry point used inside the container |
| `./version.sh` | Report image package versions during the build |
| `./fetch_leaderboards.py --help` | Show the data collection CLI |
| `python run_gaia_audit.py --help` | Show the resumable audit CLI |

### Output Dir

- The fetch script writes to `--dst_dir`, which defaults to `data`
- `--overwrite` permits replacing the destination's generated files
- The class repository's 500 KB per-file limit motivates gzip for the large files

```text
data/
    scores.csv.gz
    model_aliases.csv     (curated, read by the build)
    taxonomy.csv          (curated)
    raw/
        swe_bench_leaderboards.json
        gaia_results.json.gz
        mle_bench_readme.md
        provenance.json
    manual/               (typed in, read by the build)
        dsbench.csv
        sources.json
```

## Refresh the Data

- Set the container project path from the project directory:

  ```bash
  > P=/git_root/class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents
  ```

- Rebuild the unified table from the saved snapshots, without network access:

  ```bash
  > ./docker_cmd.sh "cd $P && ./fetch_leaderboards.py --dst_dir data --overwrite --no_download"
  ```

- Download one benchmark and rebuild the table; the other snapshots and their
  provenance entries stay as they are:

  ```bash
  > ./docker_cmd.sh "cd $P && ./fetch_leaderboards.py --dst_dir data --overwrite --benchmarks mle_bench"
  ```

- Download current results for all benchmarks and rebuild the table; this
  replaces the saved data, and GAIA changes often:

  ```bash
  > ./docker_cmd.sh "cd $P && ./fetch_leaderboards.py --dst_dir data --overwrite"
  ```

- Override source revisions when intentionally updating the snapshot:

  ```bash
  > ./docker_cmd.sh "cd $P && ./fetch_leaderboards.py --dst_dir data --overwrite --swe_bench_sha <commit> --gaia_revision <revision> --mle_bench_sha <commit>"
  ```

- The Hugging Face rows service serves the latest dataset revision
  - The fetcher warns if it differs from the requested revision
  - Provenance records the actual revision and verifies it stayed stable during fetch
- Review changed data and provenance together before committing a refresh

## Run the Unit Tests

- Pass the test file explicitly; the course-level collection hook blocks directory
  collection:

  ```bash
  > ./docker_cmd.sh "cd $P && python -m pytest test/test_benchmarking_agents_utils.py"
  ```

- Run the paired example script:

  ```bash
  > ./docker_cmd.sh "cd $P && python benchmarking_agents.example.py"
  ```

- Sync notebook edits made in the percent-format Python file:

  ```bash
  > ./docker_cmd.sh "cd $P && jupytext --sync benchmarking_agents.example.py"
  ```

- Run the notebook integration tests from the project directory on the host, with
  the helpers test environment configured; they build the image and run both
  notebooks:

  ```bash
  > python -m pytest test/test_docker_template.py
  ```

### Direct Docker Commands for Paths Containing Spaces

- These commands use the same Dockerfile and image as the wrappers:

  ```bash
  > docker build -t gpsaggese/umd_msml610_benchmarking_data_science_agents .
  > ROOT=$(git rev-parse --show-toplevel)
  > P=/git_root/class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents
  > docker run --rm --network none \
      -v "$ROOT:/git_root" \
      -e PYTHONPATH=/git_root:/git_root/helpers_root \
      -e CSFY_GIT_ROOT_PATH=/git_root \
      -e CSFY_HOST_OS_NAME="$(uname -s)" \
      -e MPLBACKEND=Agg \
      -w "$P" \
      gpsaggese/umd_msml610_benchmarking_data_science_agents \
      python -m pytest test/test_benchmarking_agents_utils.py
  ```

- Replace the final command with `python benchmarking_agents.example.py` to check
  the paired script in the same offline container

## Description of Architecture

- `fetch_leaderboards.py` is the network entry point
- `benchmarking_agents_utils.py` contains parsing, validation and analysis over local files
  - The CLI calls its download helpers only when downloading is requested
  - Tests and notebooks use local data, including cross-benchmark analysis
- Curated inputs are plain CSV files read by the utility module: the DSBench
  rows (`data/manual/`), the model aliases and the taxonomy
- Notebooks call the shared utility module for reusable plotting logic
- Notebook `.py` and `.ipynb` files are kept paired with Jupytext

[issue]: https://github.com/gpsaggese/gpsaggese.github.io/issues/934
[spec]: https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/draft.Benchmarking_Data_Science_Agents.md
[swe-source]: https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/193160a463a435d05cf44a1fa9dc5eac832113c3/data/leaderboards.json
[gaia-source]: https://huggingface.co/datasets/gaia-benchmark/results_public/tree/4b950a33b8d76784ea3dc2e660c7823a0fde03c0/2023
[mle-source]: https://github.com/openai/mle-bench/blob/507f92e1138bb6e40dac5c6ee7a6758e6424bf97/README.md
[dsbench-source]: https://arxiv.org/abs/2409.07703v3

# Review roadmap

- Use this map to review the data pipeline and the example analysis
- **Purpose**: Inspect published benchmark submissions reproducibly offline
- Entry points, in run order:
  - `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/fetch_leaderboards.py`: optional snapshot refresh or offline rebuild
  - `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.API.py`: schema, loader, alias, taxonomy and correlation API walkthrough
  - `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.example.py`: saved-table analysis, model coverage, correlation, capability plots and level stability
- Layers, bottom first:
  - `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents_utils.py`: schema, model aliases, loaders, table build, fetch, taxonomy, correlations and plots
  - `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/fetch_leaderboards.py`: CLI orchestration
- **Cycles in the local Python import graph**: none

## Testing

- From the project directory with the helpers environment configured:

  ```bash
  > python -m pytest test/test_benchmarking_agents_utils.py test/test_run_gaia_audit.py
  > ./docker_cmd.sh "cd $P && python -m pytest test/test_benchmarking_agents_utils.py test/test_run_gaia_audit.py"
  ```

## Reproducibility Audit

- **Status**: All 20 frozen questions are complete: 2 correct, 18 incorrect,
  **10.00% accuracy** (95% Wilson interval: **2.79%–30.10%**). The published
  reference is 30.19%; the descriptive gap is -20.19 percentage points. Scored
  dates are December 3–5, 2026 UTC. No audit runner is active.
- **Operational findings**: Forty-eight generation rejections affected 13 selected
  questions; one context-limit failure was recorded. All selected failures stayed
  in the denominator. Recorded totals are 114 requests and 431,107 tokens,
  including estimates and resumed partial attempts; prior pilot charges are separate.
- **Target**: The saved 2024 Hugging Face Agents and Llama-3-70B result is 16/53
  (30.19%) on GAIA level-1 validation. The chosen free-tier replacement uses
  Groq `openai/gpt-oss-120b` and `smolagents==1.26.0` `CodeAgent`.
  - This changes the model, framework, prompts, tools, and runtime limits.
  - It is an **adapted audit**, not an exact replication.
- **Sample**: Twenty IDs were fixed with seed 42 before model calls. All 11
  attachment questions were excluded from the 53-question population; 42 were
  eligible. The omitted attachments can bias comparison with the original score.
- **Results**: `data/audit/gaia_audit.csv` stores IDs, correctness, setup, model
  request counts, token counts, and UTC dates. Token counts include conservative
  estimates for known rejected generations. Pilot scores are archived separately.
- **Analysis**: Part 3 of `benchmarking_agents.example.ipynb` reads local results,
  shows per-question outcomes and exclusions, and compares Wilson intervals for
  the audit and original reference. Two related published smolagents scores are
  included as points; their source does not report a denominator.
  - `data/audit/published_references.json` records source URLs, revision, download
    date, and snapshot hash. Its configuration name is not a verified run date.
  - All notebook cells execute offline without credentials or model calls.
- **Access**: Accept the gated GAIA dataset conditions with your Hugging Face
  account, then configure `HF_TOKEN` and `GROQ_API_KEY` privately outside Git.
  Never commit questions, answers, predictions, attachments, traces, or credentials.
- **Run**: Inside the pinned project Docker image, from this directory:

  ```bash
  docker> python run_gaia_audit.py --dst_dir data/audit --dry_run
  docker> python run_gaia_audit.py --dst_dir data/audit --prepare_only
  docker> python run_gaia_audit.py --dst_dir data/audit
  ```

- The saved sample and configuration must match when resuming; completed IDs are
  skipped. Review pending reservations before any restart after a hard crash.
- **Cost and time**: The account was verified on Groq's Free plan; no paid upgrade
  was selected. The local limit is 180,000 tokens per UTC day, below the verified
  200,000-token allowance. Requests are separated by at least 60 seconds, with six
  agent steps plus a possible final fallback. Twenty questions can take hours and
  multiple daily quota windows. Provider failures and all exclusions are reported.
- **Interpretation**: Small samples, tool limits, changed setup, and provider
  rejections limit causal conclusions. Confidence interval overlap does not prove
  replication. Protocol development used some selected IDs, so this is not an
  independent held-out evaluation. The free-tier clarification with Dev remains open.
- See [audit setup and accounting](data/audit/README.md) and the
  [public GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA).

## Files and Reading Time

- Reading speeds, in lines per minute: skim 100; code 20; docs/data 30; tests 40
- Total estimated reading time: 523 minutes, about 9 hours
- Rows are ordered by code, doc, test, and data
  - Code starts with shared support, followed by entry points in workflow order
  - Docs and fixtures are alphabetical; tests follow the pipeline
  - Read a file's documentation before its code and its tests afterward
- Compressed snapshots, large raw exports, paired notebook JSON, the images of
  the paper and the blog, the PDF, and the `paper/Makefile` symlink have no
  separate reading time; inspect their summaries, paired Python source, or
  LaTeX source

| Read | File | Kind | Lines | Mins | Changed | Docs | Tests |
| :--- | :--- | :--- | ----: | ---: | :------ | :--- | :---- |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_name.sh` | code | 12 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/version.sh` | code | 28 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents_utils.py` | code | 2098 | 105 | yes | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_benchmarking_agents_utils.py` |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.API.py` | code | 369 | 19 | yes | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_docker_template.py` |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.example.py` | code | 519 | 26 | yes | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_docker_template.py` |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/fetch_leaderboards.py` | code | 149 | 8 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_build.sh` | code | 40 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_jupyter.sh` | code | 90 | 5 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/run_jupyter.sh` | code | 35 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_cmd.sh` | code | 52 | 3 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_bash.sh` | code | 38 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_exec.sh` | code | 25 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_clean.sh` | code | 26 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_push.sh` | code | 25 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/run_gaia_audit.py` | code | 513 | 26 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_run_gaia_audit.py` |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/gaia_scorer.py` | code | 104 | 6 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/gaia_scorer.provenance.json` | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_benchmarking_agents_utils.py` |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/figures/make_figures.py` | code | 137 | 7 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | doc | 624 | 21 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/docker_scripts.README.md` | doc | 887 | 30 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | doc | 174 | 6 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/README.md` | doc | 27 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/README.md` | doc | 23 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/gaia_scorer.LICENSE` | doc | 202 | 7 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/01_introduction.tex` | doc | 48 | 2 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/02_related_work.tex` | doc | 39 | 2 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/03_data.tex` | doc | 124 | 5 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/04_method.tex` | doc | 77 | 3 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/05_results.tex` | doc | 138 | 5 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/06_limitations.tex` | doc | 51 | 2 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/07_conclusion.tex` | doc | 12 | 1 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/08_code_and_data.tex` | doc | 29 | 1 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/paper.tex` | doc | 73 | 3 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/reference.tex` | doc | 105 | 4 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.blog.md` | doc | 181 | 7 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/__init__.py` | test | 0 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test__from_json.test1/input/rows.json` | test | 1 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test__from_json.test1/input/rows.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test1/input/raw/gaia_results.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test1/input/raw/mle_bench_readme.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test1/input/raw/provenance.json` | test | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test1/input/raw/swe_bench_leaderboards.json` | test | 37 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test2/input/raw/gaia_results.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test2/input/raw/mle_bench_readme.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test2/input/raw/provenance.json` | test | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test2/input/raw/swe_bench_leaderboards.json` | test | 37 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test3/input/raw/gaia_results.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test3/input/raw/mle_bench_readme.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test3/input/raw/provenance.json` | test | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test3/input/raw/swe_bench_leaderboards.json` | test | 37 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/manual/dsbench.csv` | test | 4 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/manual/sources.json` | test | 7 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/raw/gaia_results.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/raw/mle_bench_readme.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/raw/provenance.json` | test | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test4/input/raw/swe_bench_leaderboards.json` | test | 37 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/manual/dsbench.csv` | test | 4 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/manual/sources.json` | test | 7 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/model_aliases.csv` | test | 2 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/raw/gaia_results.json.gz` | test | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/raw/mle_bench_readme.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/raw/provenance.json` | test | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_build_scores_table.test5/input/raw/swe_bench_leaderboards.json` | test | 37 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_dsbench.test1/input/dsbench.csv` | test | 4 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_dsbench.test3/input/dsbench.csv` | test | 2 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test1/input/gaia_results.json` | test | 26 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test2/input/gaia_results.json` | test | 14 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test3/input/gaia_results.json` | test | 14 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test4/input/gaia_results.json` | test | 26 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test5/input/gaia_results.json` | test | 1 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_gaia.test6/input/gaia_results.json` | test | 14 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_mle_bench.test1/input/README.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_mle_bench.test3/input/README.md` | test | 21 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_model_aliases.test1/input/model_aliases.csv` | test | 4 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_model_aliases.test2/input/chain.csv` | test | 3 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_model_aliases.test2/input/duplicate.csv` | test | 3 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_model_aliases.test2/input/empty.csv` | test | 2 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_swe_bench.test1/input/leaderboards.json` | test | 58 | 2 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_swe_bench.test2/input/leaderboards.json` | test | 17 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_swe_bench.test3/input/leaderboards.json` | test | 16 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_load_taxonomy.test2/input/taxonomy.csv` | test | 9 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_make_provenance_entry.test1/input/sample.txt` | test | 1 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_plot_taxonomy_heatmap.test1/input/taxonomy.csv` | test | 3 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test1/input/audit.csv` | test | 4 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test2/input/audit.csv` | test | 7 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test3/input/audit.csv` | test | 1 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test4/input/audit.csv` | test | 5 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test5/input/audit.csv` | test | 4 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/outcomes/Test_summarize_audit_results.test6/input/audit.csv` | test | 4 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_benchmarking_agents_utils.py` | test | 2056 | 52 | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_docker_template.py` | test | 48 | 2 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/test/test_run_gaia_audit.py` | test | 634 | 16 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/.dockerignore` | data | 143 | 5 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/.gitattributes` | data | 1 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/Dockerfile` | data | 138 | 5 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/bashrc` | data | 1 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.API.ipynb` | data | 2221 | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.blog.figs/fig1.correlation.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.blog.figs/fig2.swe_gaia_scatter.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.blog.figs/fig3.audit.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/benchmarking_agents.example.ipynb` | data | 3341 | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/audit_state.json` | data | 441 | 15 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/gaia_audit.csv` | data | 21 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/audit_state.json` | data | 198 | 7 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/gaia_audit.csv` | data | 9 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/preflight_config.json` | data | 32 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/preflight_state.json` | data | 31 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/preflight_structured_config.json` | data | 34 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/preflight_structured_state.json` | data | 24 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/run_config.json` | data | 35 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/runtime_environment.json` | data | 14 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_1024/sample.csv` | data | 54 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/audit_state.json` | data | 91 | 4 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/gaia_audit.csv` | data | 4 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/run_config.json` | data | 35 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/runtime_environment.json` | data | 14 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/pilot_2048_ambiguous/sample.csv` | data | 54 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/protocol_check.json` | data | 38 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/protocol_check_4096.json` | data | 19 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/protocol_check_instructions.json` | data | 18 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/protocol_check_jsonobject.json` | data | 20 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/protocol_tool_roundtrip.json` | data | 51 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/provider_rate_limit.json` | data | 19 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/provider_usage_reconciliation.json` | data | 13 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/published_references.json` | data | 26 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/run_config.json` | data | 36 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/runtime_environment.json` | data | 14 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/sample.csv` | data | 54 | 2 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/audit/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/manual/dsbench.csv` | data | 30 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/manual/sources.json` | data | 7 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/model_aliases.csv` | data | 46 | 2 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/raw/gaia_results.json.gz` | data | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/raw/mle_bench_readme.md` | data | 304 | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/raw/provenance.json` | data | 20 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/raw/swe_bench_leaderboards.json` | data | 4874 | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/scores.csv.gz` | data | compressed | - | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/data/taxonomy.csv` | data | 10 | 1 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/etc_sudoers` | data | 31 | 2 | no | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/gaia_scorer.provenance.json` | data | 15 | 1 | no | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/README.md` | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/Makefile` | data | symlink | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/figures/fig_audit.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/figures/fig_correlation.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/figures/fig_swe_gaia_scatter.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/figures/fig_taxonomy.png` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/paper/paper.pdf` | data | binary | - | yes | - | - |
| [ ] | `class_project/msml610/Fall2026/projects/UmdTask934_MSML610_Fall2026_Benchmarking_Data_Science_Agents/requirements.txt` | data | 14 | 1 | no | - | - |

- **Skipped**: build logs, runtime `*.log` files, `tmp.*` diagnostics, caches,
  and symlinks; these are not source or data artifacts to review
- Scripts can create log files beside their sources; ignore those logs
- Shell wrappers share their infrastructure tests outside this project directory
