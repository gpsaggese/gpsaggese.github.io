# GAIA Adapted Audit

All 20 fixed questions are complete: **2 correct, 18 incorrect**, for **10.00%**
accuracy (95% Wilson interval: **2.79%–30.10%**). Scored rows span December 3–5,
2026 UTC; the final row was saved at December 5, 01:32:30 UTC (December 4,
8:32:30 PM Eastern). No runner is active and no request has pending usage.

The original published reference is 16/53, or 30.19%, a descriptive gap of
-20.19 percentage points. Its Wilson interval is 19.52%–43.54%. The intervals
overlap, while the published point is only about 0.08 percentage points above
our upper endpoint. This boundary comparison is not a matched statistical test:
the model, tools, prompts, framework, question populations, and dates differ.
Neither interval overlap nor closeness of endpoints establishes replication.

The audit records 114 model requests and 431,107 tokens, including conservative
estimates and partial attempts before resuming. There were 48 known generation
rejections across 13 selected IDs, plus one recorded context-limit failure.
These failures stayed in the denominator; no selected ID was replaced. The token
total is not wholly provider-confirmed and excludes separately carried prior
pilot/diagnostic charges. These observations identify operational limitations,
but do not isolate the causal contribution of each limitation to wrong answers.

The frozen setup uses a 2,048-token output allowance and explicit intermediate
CodeAgent and final-answer instructions.
The earlier eight rows are preserved in `pilot_1024/`; a three-row pilot is in
`pilot_2048_ambiguous/`. Neither pilot may be mixed into the final 20-question
results or presented as the final accuracy.

The protocol checks and pilots used some of these same selected IDs. The final
run is therefore not an independent held-out evaluation: protocol development
may introduce adaptation bias, even though the sample was not changed. No
reference answer was supplied to the agent or used to replace a selected ID.

## Why the Setup Changed

The 1,024-token pilot produced seven incorrect answers among eight completed
questions. Five of those seven questions experienced provider generation
rejections. This does not prove those errors caused every wrong answer, and
incorrect answers also occurred without generation rejections.

An unscored paired protocol check used the same pilot prompt and request schema,
changing only the output cap. At 1,024 tokens, the request was rejected with
`json_validate_failed` and an empty visible generation. At 2,048 tokens, it
returned valid schema-compliant output using 1,329 completion tokens. No reference
answer was supplied and neither response was scored. `protocol_check.json` stores
only validation metadata and token accounting, never the generated text.

This supports a cap-related failure route for this prompt, but does not prove
that increasing the cap fixes every rejection or every incorrect answer. The
2,048-token revised pilot still had six consecutive rejections on another prompt;
JSON-object mode and a 4,096-token allowance also failed on that prompt. These
unscored checks are preserved in `protocol_check_jsonobject.json` and
`protocol_check_4096.json`.

The original custom instruction, "Return only the short final answer", applied
globally and was ambiguous alongside CodeAgent's intermediate-code requirements.
The final instruction explicitly requires the CodeAgent JSON format at each
intermediate step, prohibits native tool calls, and limits the short-answer rule
to `final_answer`. With that change, the previously failing prompt returned valid
structured output using 82 completion tokens at the same 2,048-token allowance.
`protocol_check_instructions.json` records this unscored check.

A subsequent unscored integration check completed three agent steps and the final
fallback, producing a valid final response. It used four requests, including one
recorded generation rejection. `protocol_tool_roundtrip.json` stores the report
and usage ledger, not model output. Reference answers were never supplied or
scored in these checks. They establish an operational protocol path, not that
every future generation or final answer will be correct.

All 20 fixed IDs were scored under the final frozen configuration. Pilot scores
were not carried forward. Provider and resource failures are reported alongside
the end-to-end success rate, which must not be attributed solely to model ability.

## Target and Sampling

This is an **adapted audit** using Groq's `openai/gpt-oss-120b` with
`smolagents==1.26.0` `CodeAgent`. It changes the model, framework, and tools
relative to the 2024 Hugging Face Agents and Llama-3-70B submission. It is not
an exact replication.

The source is `gaia-benchmark/GAIA`, configuration `2023_level1`, validation
split, revision `682dd723ee1e1697e00360edccf2366dc8418dd9`. Of the 53 level-1
questions, all 11 attachment questions were excluded before sampling because
this setup has no attachment tools. Twenty IDs were sampled from the remaining
42 using seed `42` and sorted input IDs. The IDs were committed as `1bb132a`
before any model calls and remain unchanged after the protocol revision.

`sample.csv` records all 53 IDs, selection flags, and every exclusion reason.
The other 22 eligible questions are unselected, not excluded. Attachment
exclusions may make this sample easier than the published 53-question population;
report that difference and never replace selected IDs after observing outputs.

## Revised Setup and Accounting

`run_config.json` records the exact model, framework, dataset revision, sampling,
limits, tools, and source hashes. The agent has web search (three results), page
reading (3,000 characters), and the restricted Python executor. It has no image,
audio, or attachment tools. Reference answers stay outside the agent context.

The agent has six steps with no planning interval. Generation uses temperature
zero, low reasoning effort, and a 2,048-token completion allowance. CodeAgent's
strict `ThoughtAndCodeAnswer` schema is forwarded to Groq; the final fallback
uses a strict `FinalAnswer` schema and extracts its answer before scoring. The
request allowance is 7,500 estimated input and output tokens, with at least 60
seconds between requests. Context-limit failures stay in the denominator and
have a recorded reason.

Known HTTP 400 generation rejections (`tool_use_failed`, `json_validate_failed`)
consume an agent step through an explicit diagnostic execution error. Their full
reservations are charged conservatively and recorded as estimated requests. An
unusable final fallback is marked incorrect with a failure reason. Other provider
errors and daily limits pause the run. These operational failures must be reported
when interpreting the accuracy, rather than attributed solely to model ability.

The Groq console confirmed the Free plan on December 2, 2026: 30 requests/minute,
1,000 requests/day, 8,000 tokens/minute, and 200,000 tokens/day for this model.
No paid plan was selected. The local allowance is 180,000 tokens per UTC day.
The initial revised ledger carries all previous pilot and diagnostic charges,
including unknown reservations; moving results into an archive does not reset
available organization quota. Counts with generation failures contain estimates
and must not be described as wholly provider-confirmed.

The December 3 run first paused at the conservative local budget limit. A
dashboard-based quota credit was attempted, then invalidated: activity totals
did not represent the provider's rate-limit counter. The earlier snapshot is
retained in `provider_usage_reconciliation.json` as history, not available quota.
The code ignores all legacy credits and uses the raw conservative ledger.

At 02:56:43 UTC, a controlled same-ID resume captured HTTP 429 metadata:
TPD limit 200,000, used 199,746, requested 2,376, retry-after 917 seconds.
`provider_rate_limit.json` stores only whitelisted headers and numeric counters;
the response body and private question content were discarded. The activity
dashboard had shown only 94.3K tokens shortly before this response. That total
cannot safely release budget. The December 3 UTC raw ledger is 291,517 tokens,
including full estimates; it is not confirmed usage. Both 429 reservations remain
fully charged and documented as unknown usage. They were reviewed before clearing
pending state.

Retry-after indicates capacity for a request-sized retry, not a renewed full daily
allowance. Future runs must satisfy both the local ledger and provider limits;
a UTC date change alone does not establish that Groq quota is available.

## Files and Rerun

`gaia_audit.csv` contains only the prescribed fields: task ID, correctness,
model ID, framework, steps, tokens, and UTC run date. Steps count model requests,
including rejected generations and the final fallback. `audit_state.json` records
usage, estimates, prior-run charges, and pending requests. Runtime package versions
are in `runtime_environment.json`. Questions, references, predictions, attachments,
agent traces, and credentials must never be committed.

Accept GAIA access conditions and configure `HF_TOKEN` and `GROQ_API_KEY` privately
outside the repository. From the project directory in the project Docker image:

```bash
docker> python run_gaia_audit.py --dst_dir data/audit --dry_run
docker> python run_gaia_audit.py --dst_dir data/audit --prepare_only
```

The committed sample and configuration must be reviewed before any new model
calls. The following command starts or resumes the revised run, skipping
completed IDs in this directory:

```bash
docker> python run_gaia_audit.py --dst_dir data/audit
```

The sample and configuration must match on resume. After a hard crash, remove
`.audit.lock` only after confirming no runner is active. A pending reservation
must be reconciled without silently releasing its unknown usage.

References:
[Groq structured outputs](https://console.groq.com/docs/structured-outputs) and
[Groq reasoning configuration](https://console.groq.com/docs/reasoning).
