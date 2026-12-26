# Experiment 2 Protocol

**DRAFT — AWAITING USER APPROVAL**

- Written by the coordinator on 2026-12-17 from the state of commit `3ab22cc`
  and the overnight records; **not frozen**: no part of it binds a trial until
  the user approves a final version and it is frozen as in `D74`
- No formal Experiment 2 trial has run; every number below is either measured
  in a recorded job or labelled as an estimate
- Decisions: `D76` (scope), `D77` (`FTS-09A`), `D80` and `D86` (data), `D82`
  (`FTS-07A`), `D83` and `D84` (configurations), `D85` (metrics), `D87`
  (`FTS-07A` amendments)

## 1. Readiness at a Glance

- **Ready**: 3 eligible frameworks on 1 model; 6 existing cases on fresh
  private synthetic instances, each validated through Harbor with its Oracle
  and a negative control; `FTS-09A` validated the same way on development data
  and on a private synthetic instance; the diagnostic evaluator
- **Blocked**: 4 of the 10 task instances of the target matrix need the
  historical SPY file, which the user downloads by hand (`D80`, `D86`)
- **Built overnight**: `FTS-07A`, by a case subagent; 145 case tests and its
  Harbor validation on development data passed; it needs the user's review
  (decision 4)
- **Not built**: `FTS-10A` (deferred: it needs the SPY file), `FTS-08A`
  (out of scope tonight)

## 2. Candidate Task Instances

| ID      | Case      | Capability                         | Data                                | State                                   |
| :------ | :-------- | :--------------------------------- | :---------------------------------- | :-------------------------------------- |
| `S-01A` | `FTS-01A` | Single-session simple returns      | Synthetic, private seed of `D76`    | Validated: Oracle 1, negative 0         |
| `S-01B` | `FTS-01B` | Compounded returns                 | Synthetic                           | Validated: Oracle 1, negative 0         |
| `S-02A` | `FTS-02A` | Missing trading sessions           | Synthetic                           | Validated: Oracle 1, negative 0         |
| `S-03A` | `FTS-03A` | Rolling annualized volatility      | Synthetic                           | Validated: Oracle 1, negative 0         |
| `S-04A` | `FTS-04A` | Leakage-free features              | Synthetic                           | Validated: Oracle 1, negative 0         |
| `S-05A` | `FTS-05A` | Chronological regression           | Synthetic                           | Validated: Oracle 1, negative 0         |
| `H-01A` | `FTS-01A` | Single-session simple returns      | SPY window, matched to `S-01A`      | Blocked: SPY file                       |
| `H-03A` | `FTS-03A` | Rolling annualized volatility      | SPY window, matched to `S-03A`      | Blocked: SPY file                       |
| `H-07A` | `FTS-07A` | Exploratory data analysis          | SPY window with injected issues     | Validated on development data; blocked  |
| `H-09A` | `FTS-09A` | Risk: VaR, ES, drawdowns, Sharpe   | SPY window, scan rule of `D77`      | Validated on development data; blocked  |
| `H-10A` | `FTS-10A` | Forecasting (stretch)              | SPY                                 | Not built                               |

- **Matched pairs** `S-01A`/`H-01A` and `S-03A`/`H-03A`: same contract,
  grader, tolerances, and row counts per variant; only the input values
  differ
  - **Open**: the instructions of `FTS-01A` and `FTS-03A` describe "one
    synthetic asset" on "the synthetic calendar of this task"; `D76` keeps them
    byte-identical, which would misdescribe a SPY input; see decision 3 of
    section 15
- **Windows**: `H-01A` and `H-03A` are fixed by a rule recorded before any
  price was read (private, `D86`); `H-07A` and `H-09A` need conditions on the
  prices and will be chosen by a scan rule written before the scan
- **Fallback, not proposed**: `FTS-09A` on a synthetic instance of the private
  seed exists and passed its Oracle and negative (section 11), but `D76`
  assigns it to SPY; using it needs the user's approval

## 3. Agent Configurations

| Config | Framework (version)      | Model, weights                           | Context (server) | Thinking                          | Output limit    | Qualification                        |
| :----- | :----------------------- | :--------------------------------------- | :--------------- | :-------------------------------- | :-------------- | :----------------------------------- |
| `A5i`  | Goose v1.61.1            | `qwen3:8b` Q4_K_M, `sha256:a3de86cd...`  | 8,192            | off (`GOOSE_THINKING_EFFORT=off`) | not sent        | Follow-up isolation; Experiment 1    |
| `A7i`  | OpenCode 1.19.6          | same                                     | 8,192            | off (`reasoningEffort` none)      | 2,048           | Follow-up isolation; Experiment 1    |
| `A8b`  | OpenHands SDK 1.69.0     | same                                     | 16,384           | off (`litellm_extra_body`)        | 4,096           | `qual.A8b`, eligible (`D84`)         |
| `A8`   | OpenHands SDK 1.69.0     | same                                     | 8,192            | **on** (setting not forwarded)    | not sent        | `qual.A8`, eligible (`D79`)          |
| `A9`   | Goose v1.61.1            | `qwen2.5-coder:7b`                       | 8,192            | n/a                               | not sent        | Not eligible (`D79`)                 |
| `A10`  | Goose v1.61.1            | `llama3.1:8b`                            | 8,192            | n/a                               | not sent        | Not eligible (`D83`)                 |

- **Model identity**: `qwen3:8b`, Ollama id `500a1f067a9f`, config digest
  `sha256:500a1f06...`, weights `sha256:a3de86cd...`
  (`experiments/cohort/local_model.json`); served by the project Ollama 0.40.16
  on `127.0.0.1:11435` with `OLLAMA_NO_CLOUD=1`, `OLLAMA_NUM_PARALLEL=1`,
  `OLLAMA_MAX_LOADED_MODELS=1`
- **Sampling**: no configuration sends temperature or top-p; the Modelfile
  defaults apply to all (temperature 0.6, top-p 0.95, top-k 20); the
  record-only proxy logs every request so that any sent field is visible
- **Proposed set**: `A5i`, `A7i`, `A8b`: 3 frameworks on 1 model with thinking
  off
  - `A8` is the same framework and model as `A8b` with thinking on: it is an
    ablation, not a 4th framework
- **Differences that stay**, to be reported with every comparison (`D76`):
  framework, system prompt and tools, output-token limit (none, 2,048, 4,096),
  and, unless decision 1 of section 15 equalizes it, the context
  - No difference in results is attributed to the framework alone

## 4. Matrix Options

- Trials = task instances x configurations x 2 attempts

| Trials | Instances                  | Configs                    | Supported today? | Why                                                   |
| -----: | :------------------------- | :------------------------- | :--------------- | :---------------------------------------------------- |
|     60 | 10: `S-*`, `H-01A`, `H-03A`, `H-07A`, `H-09A` | `A5i`, `A7i`, `A8b` | Conditionally | Needs the SPY file, the 4 historical validations, and the `FTS-07A` approval |
|     66 | 11: the 10 and `H-10A`     | 3                          | No               | `FTS-10A` is not built                                |
|     80 | 10                         | 4: the 3 and `A8`          | No               | No 4th eligible framework; `A8` is an ablation of `A8b` |
|     88 | 11                         | 4                          | No               | Both reasons above                                    |

- **Recommended**: the 60-trial matrix, once its conditions hold
- If the SPY file is not available, the only matrix that the validated tasks
  support is 6 instances x 3 configurations x 2 attempts = 36 trials; it drops
  the historical and new-case questions of `D76`, so it is not proposed

## 5. Estimated Execution Time

- **Measured inputs**:
  - Experiment 1 launcher wall time per trial: `A5i` mean 216.2 s (median
    111.7 s, 1 timeout of 6); `A7i` mean 640.6 s (6 timeouts of 6)
  - The 12 Experiment 1 trials ran from 03:19:55 to 04:45:43 UTC, 429 s per
    trial with all overheads
  - `A8b` has no financial trial: its qualification job took 136.5 s on a toy
    task; the timeout bounds it at about 640 s
- **Scenarios**: low, `A8b` as fast as `A5i`; central, `A8b` halfway; high,
  every trial at the timeout; `A7i` and `A8` at 640.6 s in every scenario
- **Fixed overhead**: about 45 minutes for the preflight checks, the server
  start and warm-up, and the clean regrade of every trial (estimate)

| Trials | Low    | Central | High   |
| -----: | :----- | :------ | :----- |
|     60 | 6.7 h  | 7.9 h   | 11.4 h |
|     66 | 7.3 h  | 8.6 h   | 12.5 h |
|     80 | 10.3 h | 11.4 h  | 15.0 h |
|     88 | 11.2 h | 12.5 h  | 16.4 h |

- The new cases have longer instructions (`FTS-09A` 3,060 tokens) and may time
  out more often than the Experiment 1 cases: plan for the high column

## 6. Limits and Retries

- **Time**: agent 600 s, verifier 600 s, image build 600 s (`task.toml`),
  unchanged from Experiment 1 (`D76`)
- **Resources**: one trial at a time; the capped launcher puts each job dir on
  its own 4 GiB disk image and refuses to start below 20 GiB of free host disk
  or Docker VM disk; artifact volumes are `tmpfs` capped at 64 MB and 16,384
  entries; the grader caps a submission at 50 MB and 10,000 entries (`D53`)
- **Memory**: `qwen3:8b` takes 6.92 GiB at a 16,384 context; during
  `qual.A8b` the host had 0.6% free and 4.3% reclaimable memory at its lowest:
  close other applications before the run
- **Retries** (`D12`): a confirmed infrastructure failure is retried at most 2
  times; an agent failure, an agent timeout, or a zero score is never retried

## 7. Attempts and Trial Order

- **2 independent attempts** per configuration and task instance: each is its
  own Harbor trial with fresh containers and volumes, on the same bundle and
  task hash; nothing of attempt 1 reaches attempt 2
  - The Ollama server may reuse a cached prompt prefix across trials; it
    changes speed, not the sampling, and is recorded as a limitation
- **Order**, to spread time effects (thermal state, memory, server uptime)
  evenly over configurations:
  - Round 1 runs attempt 1 of all 30 slots, round 2 attempt 2 of all 30
  - Within a round, the instances follow a fixed order, and the configurations
    rotate per instance (`A5i A7i A8b`, `A7i A8b A5i`, `A8b A5i A7i`, ...) so
    that each configuration is first, second, and third equally often
  - Round 2 runs the round-1 sequence in reverse
  - The slot list is written to `slots.json` and committed before trial 1, as
    in `D74`
- **With mixed contexts** (decision 1), the server restarts at every context
  change: the rotation then becomes blocks by configuration, with the block
  order reversed in round 2, and the block confound is recorded

## 8. Metrics and Failure Labels

- **Formal outcome**: the strict binary reward of `D11`; no diagnostic changes
  it
- **Primary result**: per configuration, passes over the 20 scheduled trials;
  unscored trials shown apart (`D74`)
- **Diagnostics**: the 13 metrics and the failure labels of
  `docs/02.9-design.diagnostic_metrics.md`, computed by
  `fin_ts_agents_diagnostics.py` after the regrade (`D85`)
  - Consistency uses the 2 attempts; error recovery needs per-tool-call exit
    statuses, which the runner must record before trial 1

## 9. Regrading

- **Clean regrade** (`D25`): after the last trial, re-run the verifier image
  with `--network none` on every stored submission and compare every test
  outcome with the run record; every one of the scheduled rewards must
  reproduce before any result is reported

## 10. Isolation Checks

- Per trial: the agent service only on the internal network `agent_isolated`,
  with the `model_relay` sidecar to the record-only proxy; the verifier with
  `network_mode: none` (`D70`, `D51`)
- Per trial: the proxy log shows only `qwen3:8b` on the project server, and no
  request with an authorization header beyond the dummy key
- Before trial 1: the `C4` probe of `D69` on each configuration's compose, and
  the tree hash of every bundle recorded in the slot list

## 11. Validation Evidence

| Instance          | Reference (Oracle)            | Negative control                         | Record                                   |
| :---------------- | :---------------------------- | :--------------------------------------- | :--------------------------------------- |
| `FTS-09A`, dev    | Reward 1, 11 of 11 tests      | `lookahead_peak`: reward 0, as planned   | `experiments/exp2_validation/fts09a_*`   |
| `S-01A` to `S-05A`, `FTS-09A` synthetic | Reward 1 on all 7, every test passed | 1 per case: reward 0 on all 7, exactly the predicted failure set | `experiments/exp2_validation/synthetic_*` |
| `H-*`             | Not run: no SPY file          | Not run                                  |                                          |
| `FTS-07A`, dev    | Reward 1, 12 of 12 tests      | `keep_last_duplicate`: reward 0, as planned | `experiments/exp2_validation/fts07a_*` |

## 12. Integration Checks of 2026-12-17

- **Experiment 1 integrity**: since the release `b592cb6`, no committed or
  working-tree change touches the follow-up records, the 6 case dirs, `tasks/`,
  or `data/`; the private follow-up dir has no file changed; the one runner
  change, in the released `e012b9f`, only adds the `openhands-sdk` patterns
- **Existing tasks**: the 6 cases build and validate on the fresh instances
  (section 11); their case files are unchanged
- **Tests** in `fin_ts_agents_bench:0.1.0`:
  - `test/` and the case dirs of `FTS-01A` to `FTS-05A` and `FTS-09A`: 681
    passed, 1 failed
  - `cases/fts_07a` and `test/test_fin_ts_agents_historical.py`: 159 passed
  - The 1 failure, `test_fin_ts_agents_imports.py::Test_find_violations::test1`,
    already fails at the released commit `b592cb6`: the import rules do not
    cover `harbor/cohort/test_fin_ts_agents_cohort_configs.py`; to fix before
    trial 1
- **Dataset fingerprints**: synthetic `data_version` `200f15bb2d82`; per-bundle
  fingerprints in `experiments/exp2_validation/synthetic_results.json`; the SPY
  calendar validated against the State Street NAV history (`D86`)
- **Commit gates**: every overnight commit passed the 9 course checks, with
  `check_merged_branch` skipped as always on this clone (`D7`)

## 13. Before Trial 1

- The user's decisions of section 15
- The SPY file frozen; the 4 historical instances built, with the Oracle and a
  negative through Harbor on each
- The runner records per-tool-call exit statuses (error recovery)
- The import-rule test fixed
- The final protocol, the slot list, and the bundle hashes committed

## 14. Framework and Model Differences

- One model, `qwen3:8b`, for every proposed configuration: the comparison
  varies the framework, not the model
- Each framework has its own system prompt, tools, compaction, and stop rule;
  these are part of what is compared and are not equalized
- The output limit differs (none, 2,048, 4,096) and the context may differ (8,192
  or 16,384): both are reported next to every per-configuration result

## 15. Decisions for the User

1. **Common context**: requalify `A5i` and `A7i` at 16,384 and run all three
   at 16,384 (one server setting, full rotation), or keep 8,192 for them and
   16,384 for `A8b` (recorded confound, block order)
2. **The SPY file**: the manual Stooq download of `D80`, then the freeze
   script, the 4 historical instances, and their Harbor validation
3. **Historical instructions of `FTS-01A` and `FTS-03A`**: keep them
   byte-identical (they say "synthetic asset") or change only the data
   description for the SPY instances, with the diff recorded
4. **`FTS-07A`**: approve the case, including the amendments of `D87`
5. **Matrix**: 60 trials as above; 66, 80, and 88 are not supported today
6. **Freeze**: approve a final version of this protocol, which is then frozen
   and committed before trial 1
