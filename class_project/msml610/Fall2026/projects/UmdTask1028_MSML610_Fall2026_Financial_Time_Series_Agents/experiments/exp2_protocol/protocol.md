# Experiment 2 Protocol (Frozen, Plan B)

**FROZEN** before formal trial 1 under the user's authorization of 2026-12-18
(final overnight execution). The commit that adds this file is the protocol
commit. `matrix.json` lists every slot. After trial 1, no part of this file, the
configs, the bundles, the verifiers, the runner code, or the grading rules
changes. A deviation is recorded in `docs/03-decisions.md` and in the results,
never silently applied.

- Decisions: `D76` (scope), `D77` (`FTS-09A`), `D82` and `D87` (`FTS-07A`),
  `D84` (`A8b`), `D85` (metrics), `D89` (no SPY data: Plan B), `D90` (common
  16,384 context, `A5i16`, `A7i16`), `D91` (the `exp2` environment and the final
  bundles), `D92` (this freeze)
- Supersedes `protocol_draft.md`, which stays as a record of the draft

## 1. Research Questions

- **RQ1, answered here**: can 3 autonomous agent frameworks driven by one local
  8B model (`qwen3:8b`) solve 8 financial time-series data science tasks under
  strict binary grading? Where and how do they fail?
- **RQ2, framework comparison**: how do Goose, OpenCode, and OpenHands differ
  on the same tasks, model, context, and isolation?
  - The output limit differs (none, 2,048, 4,096) and each framework keeps its
    own system prompt and tools
  - So no difference is attributed to the framework alone (`D76`)
- **RQ3, repeatability**: do 2 independent attempts on the same instance give
  the same outcome?
- **Unanswered by design**:
  - The historical versus synthetic comparison: no lawfully reusable,
    zero-cost, programmatic SPY source was found (`D89`). No synthetic data is
    called historical.
  - The model comparison: only `qwen3:8b` is eligible (`D79`, `D83`).

## 2. Selected Scope: Plan B

- 8 instances x 3 configurations x 2 attempts = **48 formal trials**
- Plan A (60 trials) needs 4 historical instances, which do not exist (`D89`)
- Plan B applies because the 8 synthetic instances, including `FTS-07A` (EDA)
  and `FTS-09A` (risk), each passed their Oracle and negative control on the
  frozen bundles (section 11)

| Instance | Case      | Capability                                  | Dataset type             |
| :------- | :-------- | :------------------------------------------ | :----------------------- |
| `S-01A`  | `FTS-01A` | Single-session simple returns               | Synthetic, private seed  |
| `S-01B`  | `FTS-01B` | Compounded returns                          | Synthetic, private seed  |
| `S-02A`  | `FTS-02A` | Missing trading sessions                    | Synthetic, private seed  |
| `S-03A`  | `FTS-03A` | Annualized rolling volatility               | Synthetic, private seed  |
| `S-04A`  | `FTS-04A` | Leakage-free feature engineering            | Synthetic, private seed  |
| `S-05A`  | `FTS-05A` | Chronological regression evaluation         | Synthetic, private seed  |
| `S-07A`  | `FTS-07A` | Exploratory data analysis (injected issues) | Synthetic, private seed  |
| `S-09A`  | `FTS-09A` | Risk: VaR, ES, drawdowns, Sharpe            | Synthetic, private seed  |

- **Data**: the private seed of `D76`, `data_version` `4fd4faef809b`
  - The 7 cases of `200f15bb2d82` are byte-identical: 54 of 54 files were
    regenerated with the same bytes
  - `FTS-07A` comes from the same seed
  - `FTS-07A`'s data-quality issues (duplicate dates, missing closes, rows out
    of order) are deliberate injections of its spec (`D82`), not market
    observations
- **Instructions**: each bundle's `instruction.md` is byte-identical to its
  case's `instruction.md`
  - The 6 existing cases are unchanged from Experiment 1 (`D76`)
  - `FTS-07A` and `FTS-09A` already say "one asset" and are source-neutral
  - No wording override is needed, because no historical instance exists

## 3. Configurations

| Config  | Framework (Harbor 0.27.0 adapter) | Context (server and framework) | Thinking                                  | Output limit                    | Qualification                    |
| :------ | :-------------------------------- | :----------------------------- | :---------------------------------------- | :------------------------------ | :------------------------------- |
| `A5i16` | Goose v1.61.1 (`goose`)           | 16,384; `GOOSE_CONTEXT_LIMIT`  | off: `reasoning_effort` none              | not sent                        | `qual.A5i16`: eligible (`D90`)   |
| `A7i16` | OpenCode 1.19.6 (`opencode`)      | 16,384; `limit.context`        | off: `reasoningEffort` none               | 2,048 (`max_tokens`)            | `qual.A7i16`: eligible (`D90`)   |
| `A8b`   | OpenHands SDK 1.69.0 (`openhands-sdk`) | 16,384; `max_input_tokens` | off: `litellm_extra_body` `reasoning_effort` none | 4,096 (`max_completion_tokens`) | `qual.A8b`: eligible (`D84`) |

- **Files**: `experiments/exp2_eligibility/A5i16.json`, `A7i16.json`,
  `A8b.json`, and `A8b.llm_config.json`
- **Model**:
  - `qwen3:8b`, Q4_K_M, 8.19 B parameters
  - Ollama id `500a1f067a9f`; config digest `sha256:500a1f06...b8b41`
  - Manifest sha256 `b3d9ba7c...648e7`; weights
    `sha256:a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f`
- **Server**: the dedicated project Ollama 0.40.16 on `127.0.0.1:11435`
  - Env: `OLLAMA_CONTEXT_LENGTH=16384`, `OLLAMA_NO_CLOUD=1`,
    `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`,
    `OLLAMA_KEEP_ALIVE=30m`, `OLLAMA_NOPRUNE=1`
  - It is separate from the user's Ollama app on 11434
- **Proxy**: the record-only proxy `harbor/fin_ts_agents_llm_proxy.py` on
  `127.0.0.1:11436` logs every request's metadata
- **Sampling**:
  - No configuration sends temperature or top-p, so the Modelfile defaults
    apply: temperature 0.6, top-p 0.95, top-k 20
  - No framework sends a seed, so sampling is stochastic and not seeded; 2
    attempts measure that variability
- **Images**:
  - `fin_ts_agents_agents:0.2.0`
    `sha256:f53ad59bfa1775bdcc47389ea690739af4fad553dd6bcfe75be0a18e13ac3049`:
    Goose, OpenCode, and the OpenHands venv
  - `fin_ts_agents_model_relay:0.1.0`
    `sha256:2efb9dbd17814dbd0f13870d1d574311ec5ce1eb955c2d26fcb02b5932911f8e`
  - `fin_ts_agents_bench:0.1.0` (the verifier base)
    `sha256:483ca8c11d8122e90f88d813b52af0909ac573e19efeb6cb44fac6e6a1eb9456`
- **Differences reported with every comparison**:
  - Framework, system prompt, tools, compaction, and stop rule
  - Output limit
  - LiteLLM sits between OpenHands and the server
  - The 3 configurations share the context, the model, the server, the
    isolation, the image, and the bundles
- **Differences from Experiment 1**:
  - Context 16,384 instead of 8,192
  - Agent image 0.2.0 instead of 0.1.0
  - Fresh instances from a new seed
  - 2 new cases and 1 new framework
  - Experiment 1 results are never pooled with these

## 4. Bundles and Hashes

- Built with `harbor/fin_ts_agents_build_tasks.py --environment exp2`
  - Private dir: `exp2_private/final/tasks`
  - `tree_sha256`:
    `9dd2a72351d7ec8e93908f89f1588c96ee9698001c2db1ef94272020f00a812a`
- **Task hash**: the SHA-256 of the sorted JSON map from `task/relpath` to each
  file's SHA-256
  - It covers the instruction, the environment, the tests, the hidden inputs,
    the expected outputs, and the reference
  - The runner recomputes it before every attempt and refuses a mismatch
  - The hashes are in `matrix.json`
- **Environment**: byte-identical to
  `experiments/exp2_eligibility/task/qual_exec_iso_v2/environment`, where `C4`
  was demonstrated for all 3 configurations
- **Limits** (`task.toml`, unchanged):
  - Agent 600 s, verifier 600 s, image build 600 s
  - Artifact volumes: tmpfs, 64 MB and 16,384 entries
  - Grader caps: 50 MB and 10,000 entries (`D53`)

## 5. Grading

- **Formal outcome**: the strict binary reward of `D11`, 1 only if every
  verifier test passes
  - The tests run in a networkless verifier on the visible input and the hidden
    variants
  - Groups:
    - `T1` submission
    - `T2` format
    - `T3` numeric, on the visible input
    - `T4` stability
    - `T5` robustness, on the hidden variants
    - `T6` financial, temporal, or data-quality checks
- **Tolerances and contracts**: those of each case's spec at the protocol
  commit; the cases are unchanged since `3ab22cc`
- **Diagnostics never change the reward**: the 13 metrics of
  `docs/02.9-design.diagnostic_metrics.md` are computed by
  `fin_ts_agents_diagnostics.py`
  - Verified task success, code generation, execution success, artifact
    completion, schema compliance, numerical accuracy with coverage,
    hidden-test success, temporal correctness, timeout, error recovery,
    runtime, reproducibility agreement, consistency
- **Failure labels** (`FAILURE_LABELS`, in precedence order):
  - `infrastructure_failure`, `timeout`, `no_submission`, `tool_use_failure`,
    `contract_violation`, `numerical_error`, `execution_error`,
    `generalization_failure`, `financial_methodology_error`,
    `temporal_leakage`
  - One first-failure label, plus every other label that applies
  - An unusable output is never given a financial or temporal label
- **Denominators**:
  - Primary: passes over the 16 scheduled trials per configuration
  - Secondary: passes over the scored trials
  - Conditional metrics report their eligible denominator and their coverage
  - Unscored and unassessable trials are shown apart: never counted as
    failures in a conditional metric, never dropped from the scheduled count
- **Error recovery**: computed from the per-tool-call outcomes in each trial's
  preserved agent trajectory (`agent/trajectory.json`), parsed after the
  matrix
  - A trial without a parsable trajectory is unassessable for this metric

## 6. Attempts, Retries, Timeouts

- **Attempt**: one Harbor job with fresh containers, fresh volumes, and a fresh
  framework session on the frozen bundle
  - Nothing of another attempt is visible: no submission history, no session
    store
  - The model server may reuse a cached prompt prefix across trials, which
    changes speed, not sampling: a recorded limitation
  - Independence beyond that is not claimed
- **Timeout**: 600 s of agent time, then Harbor stops the agent and grades
  what is in `/app/solution` and `/app/output`
- **Retries** (`D12`):
  - An exception that the runner's fixed table labels `infra_failure` is
    retried at most 2 times, right after the attempt
  - An agent failure, an agent timeout, a non-zero agent exit, or a zero
    reward is never retried
  - A slot still failing after 2 retries is **unscored**
- **Labels needing a human**: `needs_inspection`, `review`, and `stop_config`
  stop the runner. Nothing is relaunched until the evidence is inspected and
  the decision is recorded.

## 7. Trial Order

- Instances in the fixed order 01A, 01B, 02A, 03A, 04A, 05A, 07A, 09A
- **Round 1**: attempt 1 of all 24 instance-config pairs
  - The configurations rotate by instance index mod 3: `A5i16 A7i16 A8b`, then
    `A7i16 A8b A5i16`, then `A8b A5i16 A7i16`, and so on
- **Round 2**: attempt 2, the round-1 sequence reversed
- Round 1 finishes before round 2 starts
- Position counts are in `matrix.json`: each configuration is first 5 or 6
  times out of 16
- No time cutoff: the matrix runs to its end. If it is stopped early, the
  completed round-1 block stays balanced, and every unrun slot is reported as
  not run.

## 8. Runner and Checks

- **Runner**: `exp2_private/final/run_exp2_matrix.py` (private: it holds local
  paths), adapted from the frozen follow-up runner
  - One trial at a time, one inference workload
  - Atomic writes of `experiments/exp2_trials/slots.json`
  - It skips `done` slots and stops at `running` or `needs_inspection` slots
  - It never relaunches a job whose dir exists
- **Before each attempt**, the runner checks:
  - The task hash
  - The environment files against `harbor/task_template_exp2`
  - The 3 image IDs
  - The server: version 0.40.16, the listed digest, the manifest, the weights
    layer, a context of 16,384 with cloud off, and that it is up
  - The frozen files at the protocol commit
  - The proxy port is free
  - No leftover trial container
  - At least 25 GiB of free disk
  - At least 10% free memory; it waits up to 10 min for memory before
    stopping
- **After each attempt**:
  - **Passive isolation**: a `docker inspect` of the agent container shows
    only the `*_agent_isolated` network and only the 2 tmpfs volumes
  - The request log names only `qwen3:8b`
  - The gates "model requests local" and "no key or hosted endpoint" hold
  - The server held the model at a 16,384 context
  - A failed check marks the slot `needs_inspection` and pauses the matrix
  - A container that the poller did not see is recorded as "isolation
    unverified" and does not pause the matrix
- **Evidence kept per trial** (private): the Harbor job dir with the trajectory,
  the artifacts, and the verifier outputs; the runner summary; the request
  log; and the inspect files

## 9. Regrading

- After the matrix, every saved submission is regraded once with the frozen
  verifier, with no agent and no model: the follow-up method of `D75`
  - Each slot gets a copy of its frozen bundle in which `solve.sh` only copies
    the saved files into `/app/solution` and `/app/output`
  - The Harbor oracle agent runs it, and the networkless verifier grades it
- **Compared**:
  - Rewards
  - Each test's identity and outcome, `T1` to `T6`
  - Failed-test sets
  - The submission fingerprints
- **Reported**: the regrade agreement rate, and every difference
  - A difference in failure-message text is reported apart from an outcome
    difference
- The original rewards stay the formal results

## 10. Missing and Unassessable Outcomes

- **Unscored**: an infrastructure failure after 2 retries, or a slot that never
  ran. It is reported with its reason.
- **Unassessable**: a diagnostic whose required evidence is missing, e.g., a
  numerical accuracy without a usable output. It is shown with its coverage,
  never imputed.

## 11. Validation Before the Freeze

- Plan: `experiments/exp2_validation/final_plan.json`, written before the
  bundles were built
- Results: `experiments/exp2_validation/final_results.json`
- Each of the 8 frozen bundles passed its Oracle (reward 1, every test
  passed). Each negative got reward 0 with exactly its pre-registered
  failed-test set.
