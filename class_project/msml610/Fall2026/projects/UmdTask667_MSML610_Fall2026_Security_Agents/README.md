# AI Security Agents

- Compares AI security analysis agents on a labelled Python benchmark with known
  ground truth
  - Measures detection, false alarms, localization, CWE classification,
    explanations, and fixes
  - Uses only open-source agents and free model APIs

# Quick Start

- Build the image and start Jupyter from this directory:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Open `http://localhost:8888` (if the port is taken, run
  `./docker_jupyter.sh -p 8890` and open `http://localhost:8890`) and run the
  notebooks in order:
  1. `UmdTask667_MSML610_Fall2026_Security_Agents.API.ipynb`: the benchmark, the
     finding format, scoring, the LLM wrappers, and the Qwen agent graph (about 25 min)
  2. `UmdTask667_MSML610_Fall2026_Security_Agents.example.ipynb`: score and compare
     the committed results of the 12 tool configurations of the paper, the Qwen
     prompt and graph study, cost, and the answers to the 3 research questions
     (about 40 min)
- The notebooks need no API key and start no agent: they replay the findings in
  `results/normalized/`
- See `docker_scripts.README.md` for the details of the Docker scripts

# Docker

- The `Dockerfile` and `requirements.txt` are the same as in
  `class_project/project_template` (Python 3.12 slim image)
- The API notebook installs the only extra packages with
  `!pip install -q openai==3.40.0 langgraph==1.2.25`
- On macOS set `DOCKER_ENGINE=docker` before the Docker scripts, since the
  default engine is Apple's `container`
- Running the agents needs tools and keys that this image does not have, so it
  is done outside it (see "Setup to Re-run the Agents"):
  - `docker/vulnhuntr.Dockerfile` builds a separate Python 3.10 image for
    Vulnhuntr
  - `requirements-ai-deep-sast.txt` lists the packages of Cisco `ai-deep-sast`

# Project Description
- Which agent catches the most real vulnerabilities with the fewest false
  alarms, and gives clear explanations and working fixes?
- How do agents compare on seeded bugs, real CVEs, and safe code that looks
  risky?
- When an agent proposes a fix, how often does the fix remove the bug without
  breaking the code?

## Benchmark

- 62 Python snippets, each with a ground-truth label in its header

  | Pile               | Count | Vulnerable | Source                                      |
  | :----------------- | :---- | :--------- | :------------------------------------------ |
  | Seeded bugs        | 20    | Yes        | Written by us, OWASP Top 10:2025            |
  | Secure look-alikes | 18    | No         | 9 safe twins, 9 risky-looking but safe      |
  | Real CVEs, before  | 12    | Yes        | Upstream code at the parent of the fix      |
  | Real CVEs, after   | 12    | No         | Upstream code at the fix commit             |

- Seeded bugs cover 8 OWASP 2025 categories:
  - A01 Broken Access Control: 4
  - A02 Security Misconfiguration: 2
  - A04 Cryptographic Failures: 3
  - A05 Injection: 5
  - A07 Authentication Failures: 2
  - A08 Software or Data Integrity Failures: 2
  - A09 Security Logging and Alerting Failures: 1
  - A10 Mishandling of Exceptional Conditions: 1
- Real CVEs come from Django, PyJWT, Jinja, requests, urllib3, and Werkzeug
  - CWE and severity come from the GitHub Advisory Database
- Exploit tests run the attack on 31 snippets
  - The attack must succeed on the vulnerable snippet and fail on its safe twin

## Agents

| Agent                                  | Type                         | Role      |
| :------------------------------------- | :--------------------------- | :-------- |
| Codex CLI with Trail of Bits skills    | Agentic code reviewer        | Core      |
| Vulnhuntr                              | Source-to-sink LLM tracer    | Core      |
| Cisco `ai-deep-sast`                   | Static analysis plus LLM     | Core      |
| Plain LLM, one prompt                  | Same model, no agent loop    | Baseline  |
| Semgrep CE, Bandit                     | Rule-based static analysis   | Baseline  |
| Ensemble agent (LangGraph)             | Combines the agents above    | Built     |
| VulnLLM-R-7B, local with `llama.cpp`   | Fine-tuned security model    | Added     |

- Model: `openai/gpt-oss-120b` on the Groq free tier
  - Backup: Gemini free tier, or a local `gpt-oss:20b` through Ollama
  - Free-tier limits: 1,000 requests and 200,000 tokens per day, 8,000 tokens
    per minute, shared by all agents using the same key
- Vulnhuntr (pinned at commit `ead88c5`) runs in its own Python 3.10 Docker
  image and is limited by design:
  - Reports 7 vulnerability types only: LFI, RCE, SSRF, AFO, SQLI, XSS, IDOR
  - Reports no line numbers, so it is scored at snippet level only (its
    localization metrics are N/A)
  - Proposes no fixes
- VulnLLM-R-7B (UCSB) runs locally as a Q8_0 GGUF in `llama-server`, not on
  Groq: see `results/VULNLLM_R.md`
  - It is run alone with the authors' prompt (no agent loop, no CWE policy)
  - It reports a verdict and a CWE but no line, so the `native` prompt is scored
    at snippet level only; the `line` prompt asks for a line and is a separate
    run
  - An answer with no verdict is left out of the scored snippets, never counted
    as safe

## Metrics

- Snippet level: a snippet is flagged if the agent reports any finding on it
  - Precision, recall, F1, MCC
  - FPR: FP / (FP + TN), share of safe snippets flagged
  - FDR: FP / (FP + TP), what the brief calls "false positive rate"
  - Youden J: recall - FPR
- Finding level: a finding localizes the bug if it is within 3 lines of a
  labelled bug line
  - Strict mode also requires the CWE to match, or a related CWE
- Paired accuracy: the vulnerable snippet is flagged and its safe twin is not
- Later phases: explanation quality (1-5, blind, 3 raters), fix success rate,
  tokens and seconds per true positive

## Cumulative Results

- Snippet-level scores of every run in `results/scores.csv`, which
  `score_results.py` regenerates
  - Smoke tests (1-2 snippets) are omitted

  | Agent                 | Snippets | TP | FP | FN | TN | Precision | Recall | F1   | FPR  | MCC  |
  | :-------------------- | :------- | :- | :- | :- | :- | :-------- | :----- | :--- | :--- | :--- |
  | `ai_deep_sast`        | 16       | 3  | 1  | 5  | 7  | 0.75      | 0.38   | 0.50 | 0.13 | 0.29 |
  | `ai_deep_sast_quick`  | 62       | 15 | 6  | 17 | 24 | 0.71      | 0.47   | 0.57 | 0.20 | 0.28 |
  | `bandit`              | 62       | 12 | 7  | 20 | 23 | 0.63      | 0.38   | 0.47 | 0.23 | 0.15 |
  | `plain_llm`           | 62       | 27 | 16 | 5  | 14 | 0.63      | 0.84   | 0.72 | 0.53 | 0.34 |
  | `semgrep`             | 62       | 9  | 2  | 23 | 28 | 0.82      | 0.28   | 0.42 | 0.07 | 0.28 |
  | `semgrep_cisco_rules` | 62       | 15 | 6  | 17 | 24 | 0.71      | 0.47   | 0.57 | 0.20 | 0.28 |
  | `vulnhuntr`           | 62       | 15 | 6  | 17 | 24 | 0.71      | 0.47   | 0.57 | 0.20 | 0.28 |
  | `vulnllm_r` `r1`      | 62       | 11 | 3  | 21 | 27 | 0.79      | 0.34   | 0.48 | 0.10 | 0.29 |
  | `vulnllm_r` `line_r1` | 62       | 14 | 2  | 18 | 28 | 0.88      | 0.44   | 0.58 | 0.07 | 0.42 |

- Notes on the table:
  - `ai_deep_sast` `r2_partial` covers only the 16 snippets Cisco fully
    evaluated before the Groq daily quota ran out: do not compare it with the
    62-snippet rows
  - `semgrep_cisco_rules` is the Semgrep control for `ai_deep_sast_quick`, with
    the same detections
  - Vulnhuntr reports no line numbers, so only snippet-level metrics apply
- Vulnhuntr snippet-level counts above match `results/comparison_tables.md`
  (recall 13/20 seeded + 2/12 CVE = 15/32; FP 4/18 secure + 2/12 CVE = 6/30)
  - Its per-category metrics are shown separately (hits/total, from
    `results/comparison_tables.md`):

    | Category                                         | Recall | FP   |
    | :----------------------------------------------- | :----- | :--- |
    | Seeded                                           | 13/20  | -    |
    | CVE                                              | 2/12   | 2/12 |
    | Secure                                           | -      | 4/18 |
    | A01:2025 Broken Access Control                   | 5/7    | 2/6  |
    | A02:2025 Security Misconfiguration               | 2/2    | 0/1  |
    | A04:2025 Cryptographic Failures                  | 0/4    | 1/4  |
    | A05:2025 Injection                               | 5/10   | 2/12 |
    | A07:2025 Authentication Failures                 | 1/5    | 0/4  |
    | A08:2025 Software or Data Integrity Failures     | 2/2    | 1/2  |
    | A09:2025 Security Logging and Alerting Failures | 0/1    | 0/1  |
    | A10:2025 Mishandling of Exceptional Conditions   | 0/1    | -    |

  - `vulnllm_r` is the local VulnLLM-R-7B (Q8_0): `r1` uses its authors' prompt,
    `line_r1` adds numbered lines and asks for a line; see `results/VULNLLM_R.md`
    - Both runs have 62 of 62 valid verdicts and no answer cut at 8192 tokens
    - `line_r1` got no line in any of its 16 findings, so its localization metrics
      are N/A like `r1`'s: the two runs are two prompts, not a localization
      experiment
    - It has the highest MCC (0.42, `line_r1`) and flags only 2-3 of the 30 safe
      snippets, but catches only 11-14 of the 32 bugs (recall 0.34-0.44)
    - It catches 2-3 of the 12 CVEs and 9-11 of the 20 seeded bugs (Vulnhuntr: 2
      and 13; plain LLM: 7 and 20); its false alarms are 3 secure look-alikes in
      `r1`, and 1 look-alike and 1 fixed CVE in `line_r1`
    - Its Q8_0 file differs from the bf16 weights of the authors, and each run is
      one sample of 62 snippets: a gap of a few points is noise
- Observation: `ai_deep_sast_quick`, `semgrep_cisco_rules`, and `vulnhuntr` have
  identical snippet-level counts
  - The first two flag the same snippets: quick mode runs the same Semgrep rules
  - Vulnhuntr matches only by coincidence: its paired accuracy differs (0.24 vs
    0.19), so it flags a different set of snippets
- CVEs caught, of 12: Bandit 2, Semgrep 0, plain LLM 7, Vulnhuntr 2, VulnLLM-R 2
  (`r1`) and 3 (`line_r1`)
- Per-category breakdowns are in `results/comparison_tables.md`

- Bandit also flags both fixed versions of the CVEs it catches
- Neither tool finds missing login, IDOR, path traversal, plain-text password
  storage, XXE via `lxml`, or a check that fails open

# Structure of the Dir

| Dir                        | Description                                                         |
| :------------------------- | :------------------------------------------------------------------ |
| `benchmark/seeded/`        | 20 snippets with one planted vulnerability each                      |
| `benchmark/secure/`        | 18 safe snippets that look like vulnerabilities                     |
| `benchmark/cve/`           | 12 real CVEs as `_vuln` and `_fixed` pairs                          |
| `benchmark/exploit_tests/test/` | Tests that run each attack to prove the labels                      |
| `lib/`                    | Python modules shared by the runners, notebooks, and tests          |
| `analysis/`                | Per-category breakdowns and the Qwen ablation table                  |
| `paper/`                   | LaTeX paper, its data snapshot, figures, and tables (`make` builds it) |
| `blog/`                    | Blog post summarizing the paper, with its figures                    |
| `results/experiments/`     | Qwen single-call baseline and the A1/A2 study runs                   |
| `docker/`                  | Vulnhuntr Docker image and the hook that logs its API calls          |
| `runners/`                 | One script per agent, writing normalized findings                   |
| `results/raw/`             | Anonymized snippets, raw agent output, and the API usage ledger, git-ignored |
| `results/normalized/`      | Findings and run metadata in one format, one file per run           |
| `test/`                    | Unit tests for the libraries                                        |
| `third_party/`             | Checkouts of agents, `llama.cpp`, and model weights, git-ignored    |

# Description of Files

| File                     | Description                                                          | Cluster    |
| :----------------------- | :------------------------------------------------------------------- | :--------- |
| `.env.example`           | Names of the API keys to put in `.env`                               | Setup      |
| `UmdTask667_MSML610_Fall2026_Security_Agents.API.ipynb`, `.py` | Notebook on the benchmark, finding format, scoring, LLM wrappers, and Qwen agent graph | Notebooks |
| `UmdTask667_MSML610_Fall2026_Security_Agents.example.ipynb`, `.py` | Notebook that scores and compares the 12 committed configurations, the Qwen study, and cost | Notebooks |
| `UmdTask667_MSML610_Fall2026_Security_Agents_utils.py` | Notebook helpers: recall per category and the recall vs FPR plot | Notebooks |
| `Dockerfile`, `docker_*.sh`, `utils.sh` | Docker files, the same as `class_project/project_template` | Docker |
| `docker_scripts.README.md` | How to use the Docker scripts, copied from `project_template` | Docker |
| `benchmark/labels.csv`   | One row per snippet, generated from the snippet headers              | Benchmark  |
| `lib/benchmark_lib.py`   | Parse headers, validate the benchmark, strip answers, anonymize      | Benchmark  |
| `lib/findings_lib.py`    | Normalized finding format, SARIF and Bandit readers, storage         | Findings   |
| `lib/llm_lib.py`         | Prompt, cached OpenAI-compatible calls, answer parsing               | Agents     |
| `lib/rate_limit_lib.py`  | Rate limit headers, daily vs per-minute 429s, shared usage ledger    | Agents     |
| `pytest.ini`             | Loads the course `conftest.py` and sets test paths                   | Setup      |
| `requirements.txt`       | Packages of the Docker image, the same as `project_template`         | Setup      |
| `lib/runner_lib.py`      | Shared steps of all runners: anonymize, map back, write the run      | Agents     |
| `score_results.py`       | Score every run and print the metrics table                          | Evaluation |
| `lib/scoring_lib.py`     | Match findings to labels and compute metrics                         | Evaluation |
| `setenv.sh`              | Activate the host venv and add `helpers_root` to `PYTHONPATH`        | Setup      |
| `update_labels.py`       | Validate the benchmark and regenerate `labels.csv`                   | Benchmark  |
| `lib/vulnhuntr_lib.py`   | Parse Vulnhuntr logs into findings, summarize its API calls          | Agents     |
| `lib/vulnllm_lib.py`     | VulnLLM-R prompt, answer parser, and the cached review loop          | Agents     |

# Setup to Re-run the Agents

- Only needed to run an agent again: the notebooks run in Docker without it
- Prerequisites:
  - This repo, with the `helpers_root` submodule checked out
    - The code imports the course `helpers` library from it
  - [`uv`](https://docs.astral.sh/uv/)
  - Docker Desktop, for Vulnhuntr

- Create the venv and install the packages:
  ```bash
  > uv venv --python 3.11 .venv
  > source .venv/bin/activate
  > uv pip install -r requirements.txt \
      openai==3.40.0 python-dotenv==1.2.4 pytest==9.2.0 httpx \
      bandit==1.9.4 semgrep==1.182.1
  ```
  - `requirements.txt` has only the template packages; the others are what the
    runners and tests import
  - Cisco `ai-deep-sast` needs more packages: see
    `requirements-ai-deep-sast.txt` and `results/COMPARISON.md`

- Set up every new shell:
  ```bash
  > source setenv.sh
  ```
  - It finds `helpers_root` of this repo; to use another one, set `HELPERS_ROOT`
    first:
    ```bash
    > export HELPERS_ROOT=/path/to/umd_classes/helpers_root
    ```

- Add the free API key (only needed for LLM agents):
  ```bash
  > cp .env.example .env
  ```
  - Paste a Groq key after `GROQ_API_KEY=`
  - `.env` is git-ignored: never commit it

- Build the Vulnhuntr image (only needed for Vulnhuntr):
  ```bash
  > git clone https://github.com/protectai/vulnhuntr.git third_party/vulnhuntr
  > git -C third_party/vulnhuntr checkout ead88c5
  > docker build -f docker/vulnhuntr.Dockerfile -t vulnhuntr:ead88c5 \
      third_party/vulnhuntr
  ```
  - The image never uses the project venv
  - The Dockerfile works around 2 upstream packaging bugs (see its header)
  - Check: `docker run --rm vulnhuntr:ead88c5 --help`

- Build the VulnLLM-R server (only needed for VulnLLM-R):
  - It builds `llama.cpp`, downloads the weights at a pinned revision, and
    converts them to a GGUF file; the commands and versions are in
    `results/VULNLLM_R.md`
  - Start the server in its own terminal before running `run_vulnllm_r.py`

- Check that everything works:
  ```bash
  > python -m pytest -q
  > update_labels.py --check
  ```

# Description of Executables

| Command                       | Description                                                  |
| :---------------------------- | :----------------------------------------------------------- |
| `update_labels.py`            | Validate all snippets and regenerate `benchmark/labels.csv`  |
| `runners/run_semgrep.py`      | Run Semgrep CE on the anonymized benchmark                   |
| `runners/run_bandit.py`       | Run Bandit on the anonymized benchmark                       |
| `runners/run_plain_llm.py`    | Ask an LLM with one fixed prompt to review each snippet      |
| `runners/run_ai_deep_sast.py` | Run Cisco deep analysis, or check indexing with `--dry_run` |
| `runners/run_ai_deep_sast_quick.py` | Run Cisco's Semgrep-first scan with local Foundation-Sec-8B |
| `runners/run_vulnhuntr.py`    | Run Vulnhuntr in Docker on each snippet                      |
| `runners/run_vulnllm_r.py`    | Ask the local VulnLLM-R-7B to review each snippet            |
| `runners/run_repoaudit.py`    | Run RepoAudit with a local LLM on the anonymized benchmark   |
| `runners/run_qwen_agent.py`   | Run the LangGraph Qwen agent (analyze, verify, emit) via Ollama |
| `runners/run_qwen_baseline.py` | Qwen single-call baseline, no graph (Experiment 0)          |
| `runners/run_qwen_matrix.py`  | Prompt matrix (plain, CoT, few-shot, both) for 4B and 9B     |
| `runners/run_study_grid.py`   | A1 sweep and A2 localize grid (Experiments 2 to 4)           |
| `runners/run_qwen_followup.py`, `runners/run_qwen_9b_confirm.py` | Re-run the best Qwen configs under sampling |
| `analysis/breakdown.py`       | Recall and false positives by snippet type and OWASP category |
| `analysis/qwen_ablation.py`   | Side-by-side table of Qwen conditions                        |
| `score_results.py`            | Score every run and write `results/scores.csv`               |

## `update_labels.py`

- What it does:
  - Checks every snippet header, bug-line marker, size, and pair
  - Rejects words in the code that leak the label, e.g., `# safe query`
  - Regenerates `labels.csv`, or only checks it with `--check`

- Validate and regenerate the labels after editing snippets:
  ```bash
  > update_labels.py
  ```

- Check that the labels are in sync, e.g., before a commit:
  ```bash
  > update_labels.py --check
  ```

## `runners/run_semgrep.py` and `runners/run_bandit.py`

- What they do:
  - Write anonymized copies of the snippets to `results/raw/<agent>/<run_id>/`
  - Run the tool with default security rules and keep its raw output
  - Write `results/normalized/<agent>/<run_id>.findings.jsonl` and `.meta.json`

- Run both baselines:
  ```bash
  > runners/run_semgrep.py --run_id r1
  > runners/run_bandit.py --run_id r1
  ```

## `runners/run_plain_llm.py`

- What it does:
  - Sends each anonymized snippet, with line numbers, to the model
  - Caches every response, so a run stopped by a rate limit restarts for free
  - Works with any OpenAI-compatible API; the default is the Groq free tier

- Smoke test on 2 snippets:
  ```bash
  > runners/run_plain_llm.py --run_id smoke --max_snippets 2
  ```

- Full run:
  ```bash
  > runners/run_plain_llm.py --run_id r1
  ```

- Use the Gemini free tier instead:
  ```bash
  > runners/run_plain_llm.py \
      --run_id gemini_r1 \
      --agent plain_llm_gemini \
      --model gemini-2.5-flash \
      --base_url https://generativelanguage.googleapis.com/v1beta/openai/ \
      --api_key_env GEMINI_API_KEY
  ```

## `runners/run_vulnhuntr.py`

- What it does:
  - Runs one container per snippet, with only that snippet mounted
  - Passes the key from `.env` to Docker as `OPENAI_API_KEY`, by name only
  - Points Vulnhuntr at Groq: `OPENAI_BASE_URL=https://api.groq.com/openai/v1`,
    `OPENAI_MODEL=openai/gpt-oss-120b`
  - Turns each vulnerability type in Vulnhuntr's final report into one
    finding, with no line, if its confidence is at least `--min_confidence`
    (default 7, Vulnhuntr's own threshold)
  - Keeps each snippet's logs in `results/raw/vulnhuntr/<run_id>/out/`, so a
    rerun skips finished snippets whose code is unchanged

- Smoke test on 1 snippet:
  ```bash
  > runners/run_vulnhuntr.py --run_id smoke --snippet_ids SEED-001
  ```

- Full run:
  ```bash
  > runners/run_vulnhuntr.py --run_id r1
  ```

## `runners/run_vulnllm_r.py`

- What it does:
  - Sends each anonymized snippet to the local `llama-server` as one user
    message (the authors' prompt, no system prompt), with temperature 0 and at
    most `--max_tokens` (default 8192) tokens
  - Reads the verdict and CWE after the last `## Final Answer`
  - Caches every answer, so a stopped run restarts with the same command
  - Leaves a snippet with no valid verdict (e.g., an answer cut at
    `--max_tokens`) out of the scored snippets and counts it in `n_parse_errors`
  - Stores the GGUF checksum and the `llama.cpp` revision in the run metadata
  - Needs no API key and uses no rate-limit ledger

- Smoke test on 2 snippets:
  ```bash
  > runners/run_vulnllm_r.py --run_id smoke --max_snippets 2
  ```

- Full run with the authors' prompt, then with a requested line:
  ```bash
  > runners/run_vulnllm_r.py --run_id r1
  > runners/run_vulnllm_r.py --run_id line_r1 --prompt line
  ```

## Rate Limits

- Both Groq LLM runners:
  - Retry a per-minute 429 after its `retry-after` time
  - Stop with exit code 2 at the daily limit, writing no partial results:
    rerun the same command after the limit resets and the caches skip the
    finished snippets
  - Log the remaining requests (per day) and tokens (per minute) after each
    call
  - Append each call to `results/raw/groq_usage.jsonl`, since no header
    reports the tokens left today
    - A runner does not start a call (plain LLM) or a snippet (Vulnhuntr)
      that would go over `--daily_token_budget` (default 200,000) in the last
      24 hours
- Vulnhuntr cannot resume inside a snippet, so it only starts a snippet when
  `--snippet_token_reserve` (default 20,000) tokens are left
  - Its API calls are logged by `docker/vulnhuntr_hooks/sitecustomize.py`,
    which wraps the HTTP client without changing Vulnhuntr's code
- Check today's usage:
  ```bash
  > python -c "from lib import rate_limit_lib as r; \
      print(r.get_tokens_in_window(r.DEFAULT_LEDGER_FILE))"
  ```

## `score_results.py`

- What it does:
  - Refuses to score if the benchmark is invalid or `labels.csv` is out of sync
  - Scores a partial run (e.g., a smoke test) only on the snippets it reviewed
  - Prints one row of metrics per run and writes `results/scores.csv`

- Score all runs:
  ```bash
  > score_results.py
  ```

# Description of Workflows

- Add or change a snippet:
  - Edit the file in `benchmark/<type>/` and mark each bug line with
    `# {!LINE}`
  - Run `update_labels.py`, then `python -m pytest -q`
- Explore the results: run the two notebooks (see "Quick Start")
- Rebuild the paper: `make -C paper` (needs `pdflatex` or Docker); refresh its data
  with `python3 paper/tools/export_data.py`
- Run an agent and compare it:
  - Run its runner with a new `--run_id`
  - Run `score_results.py`

# Description of Architecture

- Labels:
  - The header docstring of each snippet is the single source of truth
  - `labels.csv` is generated from the headers and checked against them
- Anonymization:
  - Agents see copies without the header or markers
  - Copies have neutral names (`case_<hash>.py`), so `SAFE-` or `_vuln` never
    leak
  - `case_map.csv` maps findings back to snippet ids and original line numbers
- Runs:
  - Every agent writes the same finding format (`findings_lib.FINDING_COLUMNS`)
  - Run metadata records tool version, model, timing, and tokens
- Code style:
  - Follows the course coding conventions
  - Uses the course `helpers` library, which the Docker scripts put on
    `PYTHONPATH`