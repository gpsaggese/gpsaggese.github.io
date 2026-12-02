# GAIA Adapted Audit

The sample and setup were prepared on December 2, 2026, before any live model
calls. The results CSV currently contains its header only; no audit accuracy
has been measured yet.

## Target and Sampling

This is an **adapted audit** using Groq's `openai/gpt-oss-120b` with
`smolagents==1.26.0` `CodeAgent`. It changes the model, framework, and tools
relative to the 2024 Hugging Face Agents and Llama-3-70B submission. It is not
a replication of that submission.

The source is `gaia-benchmark/GAIA`, configuration `2023_level1`, validation
split, revision `682dd723ee1e1697e00360edccf2366dc8418dd9`. There are 53
level-1 validation questions. All 11 questions with attachments are excluded
because this setup does not provide attachment-reading tools. Twenty IDs
were sampled from the remaining 42 with seed `42`, using sorted input IDs.

`sample.csv` records all 53 IDs, the selection flag, and every exclusion
reason. The other 22 eligible questions are unselected, not excluded.
Attachment exclusions may make this sample easier than the published
53-question population; report this selection difference with the scores.
Do not replace selected IDs after observing outputs.

## Frozen Setup

`run_config.json` records the exact model, framework, dataset revision, seed,
limits, tools, and SHA256 hashes of the runner, requirements, and official
scorer. The tools are web search (three results), page reading (3,000
characters), and the default restricted Python executor. There are no image,
audio, or attachment tools. Each agent receives only its question, with an
instruction to return only the short final answer; references stay outside
the agent context.

The agent limit is six steps, with no planning interval. Generation uses
temperature zero, low reasoning effort, and at most 1,024 completion tokens.
The local request allowance is 7,500 estimated input and output tokens,
with at least 60 seconds between model requests. A context-limit failure
counts as incorrect and is recorded in the checkpoint, retaining the
selected question in the denominator. Provider errors pause without scoring.

The Groq console confirmed the Free plan on December 2, 2026. This account's
limits for the target model were 30 requests/minute, 1,000 requests/day,
8,000 tokens/minute, and 200,000 tokens/day. The runner reserves a smaller
local allowance of 180,000 tokens per UTC day. This ledger covers only this
output directory, so simultaneous workloads must not share its allowance.
No paid plan was selected. The limits imply at least 20 minutes for 20
questions; multiple requests per question can take much longer, and token
limits may require resuming on another day.

## Files and Resume

`gaia_audit.csv` contains only the prescribed fields: task ID, correctness,
model ID, framework, steps, tokens, and run date. Here `steps` counts model
requests, including the framework's final fallback request. `audit_state.json`
records usage, pending reservations, and resource failure reasons. Questions,
references, predictions, attachments, and agent traces must never be committed.

Accept the dataset's access conditions and configure `HF_TOKEN` and
`GROQ_API_KEY` privately in the runtime environment. Keep credentials outside
the repository. From the project directory in the project Docker image:

```bash
docker> python run_gaia_audit.py --dst_dir data/audit --dry_run
docker> python run_gaia_audit.py --dst_dir data/audit --prepare_only
```

Review and commit the fixed manifest and configuration before starting live
model calls. The live command also resumes, skipping already completed IDs:

```bash
docker> python run_gaia_audit.py --dst_dir data/audit
```

Reusing a directory requires the same sample and configuration. A daily-limit
pause leaves completed rows intact; resume after the allowance resets.
After a hard crash, remove `.audit.lock` only after confirming no runner is
active. A pending reservation indicates uncertain provider usage: reconcile
that request before resuming, rather than clearing it and silently retrying.
