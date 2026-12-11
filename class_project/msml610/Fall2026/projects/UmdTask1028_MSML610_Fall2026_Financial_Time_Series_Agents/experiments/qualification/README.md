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
