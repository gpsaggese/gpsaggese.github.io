# Framework Qualification: Goose and Aider

- Purpose: check that each framework of the comparison, on the local `qwen3:8b`,
  can execute its own Python code in the agent phase and save the requested output
- Plan, recorded before the run: `plan.json`
- Results, read from the job records: `results.json`
- Task: `task/qual_exec/`, not a benchmark case
  - The agent reads `/app/input/numbers.txt`, writes and runs
    `/app/solution/compute.py`, and saves the count, the sum, and the SHA-256 of the
    input to `/app/output/result.json`
  - The verifier reads the artifacts and never runs the script; the expected result
    is in `task/qual_exec/tests/expected_result.json`
  - The reward is 0 by design: the tests use only the groups `T1` to `T4`
- Model: `qwen3:8b` `Q4_K_M` on the project Ollama 0.40.16 server, port 11435,
  context 8192, thinking off, through the record-only proxy on port 11436
- Raw job dirs and logs: `jobs/`, ignored by Git

## Results

| Framework | Version | Model | Job | Agent-side execution | Output | Status |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Goose (`A5`) | v1.61.1 | `ollama/qwen3:8b` | `fts01a.g2.A5`, `fb23aed5-4915-493a-ade8-781148c1b4ff`, reused | `shell`: `python3 /app/solution/solve.py ...` at 18:34:49 UTC, in the agent phase 18:33:47 to 18:34:55 | `returns.csv` in the collected artifacts, named by the shell result | Qualified |
| Aider (`A6`) | 0.86.2 | `openai/qwen3:8b` | `qual.A6`, `710faf3f-e261-4de9-a7c5-60effcc9918d`, new | None: 1 model request; the reply asked to add `compute.py` to the chat, with no code and no command; the one-message mode ended the run | None: no file in `/app/solution` or `/app/output` | Not qualified; cause unknown |

- Goose: the evidence is the exploratory FTS-01A run of 2026-12-05, with the
  settings of `harbor/cohort/A5.json`; in the 2 saved Goose toy runs, the agent wrote
  `solve.py` and never ran it
- Aider: no saved run has a reply that proposes a shell command, so no trace shows
  whether Aider with `--yes` would run one

## Follow-Up: A6b

- The A6 result above stays as recorded: not qualified, cause unknown
- A6b is A6 plus one agent env var, `AIDER_FILE=/app/solution/compute.py`, which
  makes Aider add the designated script to the chat at startup: see `A6b.json`
  - The same rule for the financial tasks: `AIDER_FILE=/app/solution/solve.py`
    for `fts-01a`, `fts-01b`, and `fts-02a`, the script that each instruction
    designates
- The change and the success criterion were recorded before the run, in
  `plan_A6b.json`; the results are in `results_A6b.json`

| Framework | Version | Model | Job | Agent-side execution | Output | Status |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Aider (`A6b`) | 0.86.2 | `openai/qwen3:8b` | `qual.A6b`, `b0876e19-291b-4888-8863-01ab974360e7` | None: the agent wrote `compute.py` (edit applied, commit `213a5d4`), but no reply proposed a shell command and no Python ran | `solution/compute.py` only; no `result.json` | Not qualified; cause unknown |

## Decision on Aider

- Aider is closed with the status "agent-side execution not demonstrated", decided
  by the user on 2026-12-11: see `D65` in `docs/03-decisions.md`
- `A6` and `A6b` stay as feasibility results and are not in the denominator of the
  formal financial trials

## OpenCode: A7

- `A7` is OpenCode 1.19.6 on the local `qwen3:8b` of `A5`, through the proxy only:
  see `A7.json`; the plan and the offline pre-flight are in `plan_A7.json`, the
  results in `results_A7.json`

| Framework | Version | Model | Job | Agent-side execution | Output | Status |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| OpenCode (`A7`) | 1.19.6, Node v22.24.0 | `ollama/qwen3:8b` | `qual.A7`, `b965fe76-590b-4a03-a5bb-cc12244c811a` | Partly: one inline `python3 -c` piped to the missing `jq`; no script written; then 14 `sudo apt-get` attempts until the 600 s timeout | `output/result.json` empty (0 bytes); no `compute.py` | Not qualified |

- Thinking: off, verified on all 33 requests
- One external endpoint, `104.16.1.34:443`, was still seen in the agent phase; its
  host and purpose are unknown
- Reviewed by the user on 2026-12-11: all 33 logged model requests went to the
  local `qwen3:8b`; one external HTTPS connection remains unattributed
- Hypothesis, not observed: the compaction after every step came from prompts of
  about 6.4k tokens above the 6,144 tokens that the 2,048-token output limit leaves

## OpenCode: A7b Not Run

- OpenCode 1.19.6 rejects a model limit with the 8,192-token context and no output
  limit ("Missing key ... limit.output"); without any limit it resolves context 0
  and output 0: see `A7b_check.json`
- So no single change omits the output limit and keeps the context; A7b was not run
- Status of A7b: configuration checked, no trial run

## Decision on OpenCode

- OpenCode is closed, decided by the user on 2026-12-11: `A7` not qualified (job
  `qual.A7`, result unchanged), `A7b` configuration checked, no trial run: see `D66`
  in `docs/03-decisions.md`
