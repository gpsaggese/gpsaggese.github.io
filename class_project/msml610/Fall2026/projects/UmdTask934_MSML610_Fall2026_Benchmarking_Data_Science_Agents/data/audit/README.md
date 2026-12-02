# GAIA Adapted Audit

The sample and setup were prepared on December 2, 2026, before any live model
calls, and committed as `1bb132a`. Provider preflight exposed a tool-output
compatibility issue before any question was scored. The same sample is retained
for the revised structured-output setup below. The audit is in progress.
The results CSV contains completed questions only; partial accuracy must not
be presented as the final 20-question result.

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
CodeAgent uses its built-in structured-output mode, with the framework's strict
`ThoughtAndCodeAnswer` schema forwarded to Groq. CodeAgent still executes Python
and its local tools. The final fallback uses a strict `FinalAnswer` schema whose
answer is extracted before scoring. This avoids Groq interpreting plain-text
code generation as an undeclared native tool call. This format and associated
framework prompt differ from the original plain-text setup; the change was made
for protocol compatibility before any scored results were available.
The local request allowance is 7,500 estimated input and output tokens,
with at least 60 seconds between model requests. A context-limit failure
counts as incorrect and is recorded in the checkpoint, retaining the
selected question in the denominator. Known HTTP 400 generation rejections
(`tool_use_failed`, `json_validate_failed`) consume an agent step. The adapter
represents them as an explicit diagnostic execution error so CodeAgent can
recover within its existing step limit. Their full token reservations are
charged as estimates and recorded in `estimated_requests`. If the final
fallback is rejected, the question is incorrect with a recorded failure reason.
Other provider errors and daily limits pause without scoring.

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

The unsuccessful plain-text preflight is preserved in `preflight_config.json`
and `preflight_state.json`. Three requests were attempted on the first selected
ID: one returned 2,224 tokens of confirmed usage; two failed without usage.
Their full reservations (3,620 and 3,695 tokens) were conservatively charged,
for a total preflight budget charge of 9,539 tokens. The diagnosed failure was
HTTP 400, `tool_use_failed`. The provider console warned of delayed usage data.
No preflight answer was scored and no selected ID was replaced.

An initial structured-output trial also stopped before scoring: one request
returned 2,137 tokens and another was rejected with `json_validate_failed`.
The latter's full 3,765-token reservation was retained. This 5,902-token trial
is preserved in `preflight_structured_config.json` and
`preflight_structured_state.json`. Bounded handling of these known generation
rejections was then tested before starting the scored audit.

The main checkpoint retains both preflight charges (15,441 tokens total) in
the daily allowance under `preflight_tokens`, while its per-task usage and
results start afresh. CSV token counts describe the main audit and may contain
estimated requests, listed explicitly in the main state file. Neither those
counts nor the daily budget should be described as wholly provider-confirmed.
`runtime_environment.json` records the actual Python and package versions used
in the Docker image. No question was scored or replaced during preflight.

Protocol reference: [Groq structured outputs](https://console.groq.com/docs/structured-outputs).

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
