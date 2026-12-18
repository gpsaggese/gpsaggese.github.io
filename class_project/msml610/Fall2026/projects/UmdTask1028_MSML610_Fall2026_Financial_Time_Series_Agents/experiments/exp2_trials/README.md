# Experiment 2 Formal Trials: Results

- The 48 formal trials of the frozen Plan B protocol: 8 synthetic task instances x
  3 agent configurations x 2 attempts, run on 2026-12-18 from 08:13:58 to
  14:18:54 UTC, one at a time, each in a fresh Harbor job, in the frozen order
  (round 1, then round 2 in reverse)
- Protocol: `experiments/exp2_protocol/protocol.md` and `matrix.json`, frozen in
  commit `f864865` (`D92`), recorded in `slots.json` before trial 1
- Deviations and findings recorded during and after the matrix:
  - `D93` (commit `ea85f96`): the host-side trial summary no longer follows a
    link that an agent submitted; slot 2 is scored as an agent failure; no
    outcome changed
  - `D94`: OpenCode's file search downloads ripgrep at first use; the isolated
    network blocks it, so every `glob` call fails; nothing frozen changed
  - `D95`: error recovery reads each framework's own record of its tool calls,
    since no `trajectory.json` holds a per-call outcome
  - `D96`: 3 submissions that hold a link are regraded by a supplementary
    method; the formal rewards are unchanged
- Model: `qwen3:8b` Q4_K_M on the dedicated Ollama 0.40.16 server, weights
  `a3de86cd...`, context 16,384, thinking off, Modelfile sampling defaults, no
  seed
- Configurations (protocol section 3): Goose 1.61.1 `A5i16`, OpenCode 1.19.6
  `A7i16`, OpenHands SDK 1.69.0 `A8b`; same model, context, server, isolation,
  image, and bundles; the output limit, system prompt, tools, and stop rule
  differ, so no difference is attributed to the framework alone (`D76`)
- **Data**: synthetic instances from the private seed of `D76`, `data_version`
  `4fd4faef809b`. No historical market data was used: the historical versus
  synthetic research question is **unanswered** (`D89`), and nothing here is a
  real-market evaluation
- Files:
  - `slots.json`: the state of each slot, written by the runner before and
    after each launch
  - `results.json`: one record per trial: reward, tests, the submission
    tree hash, runtimes, model requests, tool-call outcomes, regrade reward and
    method
  - `fingerprints.json`: the per-file sha256 of each submission, by slot; a
    link is recorded as `symlink`; a dir of more than 50 files (the 2 Goose
    virtual environments) is summarized by its tree hash and counts, and the
    full map stays in the private dir
  - `metrics.json`: the 13 diagnostic metrics of
    `docs/02.9-design.diagnostic_metrics.md`, per configuration, task, attempt,
    and overall, each with its numerator, eligible denominator, and scheduled
    count; the failure labels
  - `fin_ts_agents_exp2_results.py`: the collector that writes both files from
    the private evidence
  - `../exp2_regrade/results.json` and `../exp2_regrade/links_results.json`:
    the regrade
  - `../exp2_figures/`: the figures and their script
  - `../exp2_release/`: the reproduction materials: the seed, the frozen
    hashes, the 48 saved submissions, the regrade, and the metric script
- The submissions, outputs, verifier messages, agent traces, and request logs
  stay in the private dir, outside the repo

## Result

- **Strict binary success is rare**: 2 of 48 trials passed every verifier test
  - OpenHands `A8b` on `FTS-03A` (annualized rolling volatility), attempt 1:
    9 of 9 tests
  - OpenCode `A7i16` on `FTS-01B` (compounded returns), attempt 2: 20 of 20
    tests
  - Goose `A5i16` passed no trial
- **Neither pass repeated**: the other attempt of each pair failed, so
  OpenCode and OpenHands each have 1 mixed pair, Goose has none, and no pair
  passed twice
- **Where trials stop**: half of the trials submitted no script (24 of 48); of
  the 24 scripts, 14 ran on the visible input; 11 trials delivered every required
  output; 4 passed the format test `T2`
- **Partial correctness hides behind strict failure**: 8 of the 10 trials with
  comparable values matched at least 60% of them, and 6 matched all of them, but
  only 2 of those 10 passed every test
- Every trial was scored at its first launch: no infrastructure failure, no
  retry, no unscored trial; isolation was seen and correct in all 48
- n = 16 trials per configuration: the counts describe this run; no
  significance test is applied and no ranking of frameworks is claimed

## Totals

| Measure | Goose `A5i16` | OpenCode `A7i16` | OpenHands `A8b` |
| :--- | :--- | :--- | :--- |
| Primary: passes / 16 scheduled | 0/16 | 1/16 | 1/16 |
| Secondary: passes / scored | 0/16 | 1/16 | 1/16 |
| Unscored or not run | 0 | 0 | 0 |
| Retries | 0 | 0 | 0 |

## Rewards by Task and Attempt

- Each cell: attempt 1 / attempt 2 reward; `T` marks an agent timeout, `E` a non-zero agent exit; `-` not run

| Case | Goose `A5i16` | OpenCode `A7i16` | OpenHands `A8b` |
| :--- | :--- | :--- | :--- |
| `FTS-01A` | 0 / 0 T | 0 T / 0 T | 0 / 0 |
| `FTS-01B` | 0 / 0 | 0 E / 1 T | 0 / 0 |
| `FTS-02A` | 0 T / 0 T | 0 T / 0 E | 0 / 0 |
| `FTS-03A` | 0 / 0 | 0 T / 0 T | 1 / 0 |
| `FTS-04A` | 0 T / 0 | 0 T / 0 E | 0 / 0 T |
| `FTS-05A` | 0 T / 0 T | 0 E / 0 E | 0 / 0 |
| `FTS-07A` | 0 / 0 | 0 T / 0 E | 0 / 0 |
| `FTS-09A` | 0 T / 0 T | 0 T / 0 E | 0 / 0 |

## Attempt Pairs

| Pairs | `A5i16` | `A7i16` | `A8b` |
| :--- | :--- | :--- | :--- |
| Pairs with 2 scored attempts | 8 | 8 | 8 |
| Both passed | 0 | 0 | 0 |
| Both failed | 8 | 7 | 7 |
| Mixed | 0 | 1 | 1 |
| Same first-failure label (share of both-failed pairs) | 0.750 | 0.429 | 0.857 |

## Sensitivity: Timed-Out Passes

- The formal outcome is the strict reward of protocol section 5; section 6
  grades what a timed-out agent left, so `x2.fts01b.A7i16.a2` counts as a pass
- PRD `R22` calls a run over the time limit an agent failure, in the context of
  runs that do not pass; read alone, it would count this trial as a failure
- The original scores stay as recorded; this table only recounts them

| Rule | Goose `A5i16` | OpenCode `A7i16` | OpenHands `A8b` | All | Pairs: both failed / mixed / both passed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Frozen protocol (reported) | 0/16 | 1/16 | 1/16 | 2/48 | 22 / 2 / 0 |
| A timed-out trial counts as a failure | 0/16 | 0/16 | 1/16 | 1/48 | 23 / 1 / 0 |

## Per Family

- Strict passes over scheduled trials (`R25`); the families of
  `fin_ts_agents_types.FAMILY_NAMES`; every metric per family and per
  configuration and family is in `metrics.json` (`by_family`,
  `by_config_family`)

| Family | Cases | Goose | OpenCode | OpenHands | All |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `FTS-01` Financial Returns | `FTS-01A`, `FTS-01B` | 0 / 4 | 1 / 4 | 0 / 4 | 1 / 12 |
| `FTS-02` Market Calendars and Data Quality | `FTS-02A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-03` Rolling Statistics and Volatility | `FTS-03A` | 0 / 2 | 0 / 2 | 1 / 2 | 1 / 6 |
| `FTS-04` Temporal Feature Engineering | `FTS-04A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-05` Time-Series Model Evaluation | `FTS-05A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-07` Exploratory Data Analysis | `FTS-07A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |
| `FTS-09` Financial Risk and Drawdowns | `FTS-09A` | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 6 |

## Diagnostic Metrics

- Each cell: value (numerator / eligible denominator); coverage is the eligible denominator over the scheduled trials

| Metric | `A5i16` | `A7i16` | `A8b` | All |
| :--- | :--- | :--- | :--- | :--- |
| `verified_task_success_rate` | 0.000 (0/16; cov 16/16) | 0.062 (1/16; cov 16/16) | 0.062 (1/16; cov 16/16) | 0.042 (2/48; cov 48/48) |
| `code_generation_rate` | 0.562 (9/16; cov 16/16) | 0.438 (7/16; cov 16/16) | 0.500 (8/16; cov 16/16) | 0.500 (24/48; cov 48/48) |
| `execution_success_rate` | 0.556 (5/9; cov 9/16) | 0.714 (5/7; cov 7/16) | 0.500 (4/8; cov 8/16) | 0.583 (14/24; cov 24/48) |
| `artifact_completion_rate` | 0.250 (4/16; cov 16/16) | 0.125 (2/16; cov 16/16) | 0.312 (5/16; cov 16/16) | 0.229 (11/48; cov 48/48) |
| `schema_compliance_rate` | 0.000 (0/4; cov 4/16) | 1.000 (2/2; cov 2/16) | 0.400 (2/5; cov 5/16) | 0.364 (4/11; cov 11/48) |
| `hidden_test_success_rate` | 0.000 (0/9; cov 9/16) | 0.143 (1/7; cov 7/16) | 0.125 (1/8; cov 8/16) | 0.083 (2/24; cov 24/48) |
| `temporal_correctness` | n/a (0/0; cov 0/16) | 0.500 (1/2; cov 2/16) | 0.000 (0/1; cov 1/16) | 0.333 (1/3; cov 3/48) |
| `timeout_rate` | 0.500 (8/16; cov 16/16) | 0.562 (9/16; cov 16/16) | 0.062 (1/16; cov 16/16) | 0.375 (18/48; cov 48/48) |
| `error_recovery_rate` | 0.846 (11/13; cov 13/16) | 0.562 (9/16; cov 16/16) | 1.000 (5/5; cov 5/16) | 0.735 (25/34; cov 34/48) |
| `reproducibility_agreement` | 1.000 (16/16; cov 16/16) | 1.000 (16/16; cov 16/16) | 1.000 (16/16; cov 16/16) | 1.000 (48/48; cov 48/48) |
| `numerical_accuracy` | 0.667 (2117/3175 values; cov 0.299; 4 trials) | 1.000 (997/997 values; cov 0.094; 2 trials) | 0.899 (2300/2558 values; cov 0.241; 4 trials) | 0.804 (5414/6730 values; cov 0.211; 10 trials) |
| `runtime` (agent phase) | median 587.5 s (Q1 85.9, Q3 600.1; n 16) | median 600.1 s (Q1 460.2, Q3 600.1; n 16) | median 283.0 s (Q1 176.0, Q3 381.3; n 16) | median 434.8 s (Q1 177.3, Q3 600.1; n 48) |
| `consistency_rate` | 1.000 (8/8 pairs) | 0.875 (7/8 pairs) | 0.875 (7/8 pairs) | 0.917 (22/24 pairs) |

- Reading the metrics:
  - `verified_task_success_rate` is the strict reward; every other metric is a
    diagnostic and never changes a reward
  - Conditional metrics count only eligible trials: e.g., execution success
    is over trials that submitted a script, schema compliance over trials
    whose outputs were all present
  - `numerical_accuracy` pools the values that could be compared on the
    visible input; `cov` is their share of the expected values
  - `error_recovery_rate`: trials with a failed tool call followed by a later
    successful one, over trials with at least one failed call; each framework
    is read from its own record (`D95`), so the 3 values are not compared as
    a framework property; 14 of 48 trials had no failed call or no record
  - `reproducibility_agreement`: regrade reward equals the original reward
  - `consistency_rate`: both attempts of a pair have the same strict outcome

## First-Failure Labels

| First failure | `A5i16` | `A7i16` | `A8b` | All |
| :--- | :--- | :--- | :--- | :--- |
| `contract_violation` | 6 | 3 | 5 | 14 |
| `no_submission` | 5 | 3 | 8 | 16 |
| `numerical_error` | 0 | 1 | 1 | 2 |
| `timeout` | 5 | 8 | 1 | 14 |
| none (passed) | 0 | 1 | 1 | 2 |

- One first-failure label per trial, in the precedence order of
  `FAILURE_LABELS`; `timeout` applies only when the timed-out submission
  lacks the script or a required output, so its count is below the timeout
  rate: a timed-out trial with a script and every output gets its next
  applicable label, or none if it passed

## All Applicable Labels

| Label | `A5i16` | `A7i16` | `A8b` |
| :--- | :--- | :--- | :--- |
| `contract_violation` | 9 | 5 | 6 |
| `execution_error` | 4 | 2 | 4 |
| `financial_methodology_error` | 0 | 1 | 0 |
| `no_submission` | 7 | 9 | 8 |
| `numerical_error` | 3 | 1 | 2 |
| `temporal_leakage` | 0 | 1 | 1 |
| `timeout` | 5 | 8 | 1 |

## Regrade

- Frozen method (protocol section 9): 48 slots; 45 regraded, 3 refused by Harbor before any container started
  - Same reward: 45 of 45; same outcome on every test: 45 of 45; message-only differences: 31
- Supplementary method (`D96`), for the 3 refused slots: 3 regraded
  - Same reward: 3 of 3; same outcome on every test: 3 of 3; message-only differences: 3
  - `x2.fts01a.A7i16.a1`: 1 link(s), reward 0 -> 0, 9 tests
  - `x2.fts07a.A5i16.a2`: 3 link(s), reward 0 -> 0, 12 tests
  - `x2.fts04a.A5i16.a2`: 3 link(s), reward 0 -> 0, 14 tests
- Together: 48 of 48 rewards and 48 of 48 per-test outcome sets agree; the original rewards stay the formal results

## Framework and Environment Observations

- **The runner's labels are retry-control labels**: `agent_failure` means an
  agent-side exception or a zero reward, never retried; it is not the outcome
  - `x2.fts01b.A7i16.a2` is labelled `agent_failure` because the agent hit the
    600 s limit, yet its reward is 1: it wrote `solve.py` and `returns.csv`
    before the limit, Harbor graded them (`should_grade True`), and every test
    passed
  - Its `solve.py` reads only `prices.csv` from the input dir: no reference,
    test, or hidden path
  - The formal outcome is the reward (protocol section 5), so it is a pass
- **OpenCode `glob` (`D94`)**: no `glob` call succeeded in any trial
  - 8 of 16 OpenCode trials called `glob`; in 6 of them, failed `glob` calls
    were 97% to 100% of all finished tool calls; 5 of those 6 ran to the
    600 s limit, and the sixth ended with the EPIPE exit below
  - This is a framework-environment limitation of `A7i16` in the isolated
    setting, not a model ability
- **OpenCode exit (`D90`)**: 7 of 16 OpenCode trials ended with
  `NonZeroAgentExitCodeError`; each `opencode.txt` holds "EPIPE: broken pipe,
  write"; scored as agent failures, never retried
- **Goose virtual environments**: on `FTS-04A` and `FTS-07A` attempt 2, Goose
  created a Python virtual environment inside `/app/solution` (859 regular
  files and 3 links each); its links are why `D96` was needed
- **Agent timeouts**: Goose 8 of 16, OpenCode 9 of 16, OpenHands 1 of 16

## Limitations

- **Synthetic data only**: no historical instance exists (`D89`), so the
  historical versus synthetic question is unanswered
- **Small samples**: 16 trials per configuration and 2 attempts per pair; the
  counts describe this run, and no significance test is applied
- **One model**: `qwen3:8b` at a 16,384 context; other models are not compared
  (`D79`, `D83`)
- **Configurations differ beyond the framework**: output limit (none, 2,048,
  4,096), system prompt, tools, compaction, and stop rule (`D76`)
- **Unseeded sampling**: 2 attempts measure run-to-run variation; the model
  server may reuse a cached prompt prefix across trials, which changes speed,
  not sampling
- **Diagnostics are conditional**: each conditional metric reports its eligible
  denominator and coverage; error recovery uses 3 different per-framework
  records (`D95`) and is not compared across frameworks as a property
- **Slot 2 bookkeeping**: its live-sampled fields (memory, installed version,
  agent env, server context) were lost in the `D93` crash and are reported as
  not recorded

## Figures

- `../exp2_figures/fin_ts_agents_exp2_figures.py` draws every figure from
  `results.json` and `metrics.json`; each is saved as PNG and PDF
  - `fig1_outcome_pipeline`: trials reaching each stage, from a submitted
    script to strict success
  - `fig2_task_by_framework`: verifier tests passed per task, framework, and
    attempt
  - `fig3_numerical_accuracy`: numerical accuracy with its coverage
  - `fig4_failure_labels`: first-failure label per scored trial
  - `fig5_runtime`: agent execution time per trial, with the 600 s limit
  - `fig6_consistency`: attempt pairs: both pass, mixed, both fail
  - `fig7_strict_vs_diagnostic`: strict reward against numerical accuracy

## Slots

| Order | Trial | Reward | Exception | Agent s | Trial s | Requests | Tests | First failure | Harbor job ID |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `x2.fts01a.A5i16.a1` | 0 |  | 73.8 | 114.6 | 2 | 1/9 | `no_submission` | `bd672485-4fac-49a5-a9dd-1c9c1f336c7a` |
| 2 | `x2.fts01a.A7i16.a1` | 0 | AgentTimeoutError | 600.2 | 686.5 | 106 | 1/9 | `timeout` | `02abac58-fb6f-4cb7-8dfe-7a147a509854` |
| 3 | `x2.fts01a.A8b.a1` | 0 |  | 365.1 | 410.6 | 6 | 4/9 | `contract_violation` | `eec8978e-4432-49ff-973f-8fc5d06d67ef` |
| 4 | `x2.fts01b.A7i16.a1` | 0 | NonZeroAgentExitCodeError | 177.5 | 228.0 | 8 | 11/20 | `numerical_error` | `db785c56-d119-41a1-b9d3-da7ae7609953` |
| 5 | `x2.fts01b.A8b.a1` | 0 |  | 257.9 | 309.8 | 12 | 2/20 | `contract_violation` | `588fc516-b1ca-4fb1-9545-d870fb41c685` |
| 6 | `x2.fts01b.A5i16.a1` | 0 |  | 89.9 | 134.8 | 5 | 3/20 | `contract_violation` | `cacd61d2-c676-40e0-8d97-3563b48473f6` |
| 7 | `x2.fts02a.A8b.a1` | 0 |  | 299.3 | 345.5 | 14 | 1/22 | `no_submission` | `71f53eca-3015-4ead-9a81-6ce15ce8586a` |
| 8 | `x2.fts02a.A5i16.a1` | 0 | AgentTimeoutError | 600.1 | 631.4 | 6 | 1/22 | `timeout` | `20aa6846-b0e7-481f-b163-b459b0094b2e` |
| 9 | `x2.fts02a.A7i16.a1` | 0 | AgentTimeoutError | 600.1 | 637.3 | 146 | 1/22 | `timeout` | `5f5a7e1b-529d-44b1-8c9e-46918e3d02af` |
| 10 | `x2.fts03a.A5i16.a1` | 0 |  | 71.4 | 101.1 | 6 | 1/9 | `no_submission` | `f1a62460-f899-43e7-ad77-647aca19842a` |
| 11 | `x2.fts03a.A7i16.a1` | 0 | AgentTimeoutError | 600.1 | 634.1 | 148 | 1/9 | `timeout` | `3b88b8ba-f199-47e4-bde5-6e1081374f09` |
| 12 | `x2.fts03a.A8b.a1` | 1 |  | 428.0 | 493.1 | 17 | 9/9 |  | `523de355-a8a6-48bf-a272-fbfb2980f323` |
| 13 | `x2.fts04a.A7i16.a1` | 0 | AgentTimeoutError | 600.1 | 634.4 | 181 | 1/14 | `timeout` | `8ce89ec1-fc17-4890-8891-91a1003727bb` |
| 14 | `x2.fts04a.A8b.a1` | 0 |  | 476.5 | 523.8 | 9 | 4/14 | `numerical_error` | `7e0e12c6-2c5d-4d6f-aebd-6bf02ef01f9a` |
| 15 | `x2.fts04a.A5i16.a1` | 0 | AgentTimeoutError | 600.5 | 640.7 | 113 | 3/14 | `contract_violation` | `25dc4d85-f02b-4a70-9ee3-747053825fd9` |
| 16 | `x2.fts05a.A8b.a1` | 0 |  | 186.3 | 225.8 | 2 | 1/12 | `no_submission` | `93fcc03a-28a7-441a-9478-39363f0737fe` |
| 17 | `x2.fts05a.A5i16.a1` | 0 | AgentTimeoutError | 600.1 | 628.2 | 26 | 2/12 | `timeout` | `b0c8d979-0766-49ff-8e5a-c40afdb66fba` |
| 18 | `x2.fts05a.A7i16.a1` | 0 | NonZeroAgentExitCodeError | 569.7 | 612.6 | 62 | 2/12 | `contract_violation` | `1e8ef3f7-6ce5-4f02-959e-c8ce0e75f0a6` |
| 19 | `x2.fts07a.A5i16.a1` | 0 |  | 72.5 | 133.3 | 5 | 1/12 | `no_submission` | `b454fd8c-508b-47d1-a138-2d53916180ed` |
| 20 | `x2.fts07a.A7i16.a1` | 0 | AgentTimeoutError | 600.1 | 633.6 | 202 | 1/12 | `timeout` | `3ed7b6ab-1219-407b-843c-5327d0924dc9` |
| 21 | `x2.fts07a.A8b.a1` | 0 |  | 176.7 | 213.9 | 2 | 1/12 | `no_submission` | `cf04fd9c-03d5-4a44-9e57-829e37b56f96` |
| 22 | `x2.fts09a.A7i16.a1` | 0 | AgentTimeoutError | 600.1 | 631.3 | 99 | 2/11 | `timeout` | `8e516e50-4e39-4182-81cd-706f8a5a81c8` |
| 23 | `x2.fts09a.A8b.a1` | 0 |  | 139.5 | 184.3 | 2 | 1/11 | `no_submission` | `5b87c64b-14d3-4bf0-b7d0-a4b1feca7649` |
| 24 | `x2.fts09a.A5i16.a1` | 0 | AgentTimeoutError | 600.1 | 632.4 | 59 | 4/11 | `contract_violation` | `8b02c374-7f53-48cc-b156-55333bf99045` |
| 25 | `x2.fts09a.A5i16.a2` | 0 | AgentTimeoutError | 600.1 | 642.5 | 12 | 2/11 | `timeout` | `2b2bfcfb-90e3-421d-ab44-2790cc6bdf5d` |
| 26 | `x2.fts09a.A8b.a2` | 0 |  | 141.4 | 186.4 | 2 | 1/11 | `no_submission` | `b06a70c8-6945-4b40-abdb-9121d224559a` |
| 27 | `x2.fts09a.A7i16.a2` | 0 | NonZeroAgentExitCodeError | 536.0 | 565.1 | 103 | 2/11 | `contract_violation` | `317e623a-ae72-498e-8d1b-05de3dc9bcaa` |
| 28 | `x2.fts07a.A8b.a2` | 0 |  | 174.0 | 216.5 | 2 | 1/12 | `no_submission` | `720a58eb-de83-4f3b-8771-caa638257a0f` |
| 29 | `x2.fts07a.A7i16.a2` | 0 | NonZeroAgentExitCodeError | 441.6 | 470.8 | 132 | 1/12 | `no_submission` | `ec77f4eb-7666-49ed-b7a4-9a480e356dd3` |
| 30 | `x2.fts07a.A5i16.a2` | 0 |  | 224.8 | 255.2 | 14 | 1/12 | `no_submission` | `1fe77951-f5fa-4990-b823-56b80edf5842` |
| 31 | `x2.fts05a.A7i16.a2` | 0 | NonZeroAgentExitCodeError | 466.4 | 492.5 | 78 | 2/12 | `contract_violation` | `b68b812c-4be8-4b24-b280-961833cc5b19` |
| 32 | `x2.fts05a.A5i16.a2` | 0 | AgentTimeoutError | 600.1 | 642.5 | 33 | 2/12 | `timeout` | `9da44787-1ef9-44e0-b778-ef389d9b61e4` |
| 33 | `x2.fts05a.A8b.a2` | 0 |  | 171.4 | 218.7 | 2 | 1/12 | `no_submission` | `f41f33b1-9493-40aa-a259-4eeed6372693` |
| 34 | `x2.fts04a.A5i16.a2` | 0 |  | 575.0 | 611.9 | 23 | 2/14 | `contract_violation` | `2f816522-519f-4dc3-b3e7-bb86184ae777` |
| 35 | `x2.fts04a.A8b.a2` | 0 | AgentTimeoutError | 600.1 | 652.6 | 8 | 2/14 | `timeout` | `b0914e39-83d5-46d8-b599-bd72b7b1ef85` |
| 36 | `x2.fts04a.A7i16.a2` | 0 | NonZeroAgentExitCodeError | 374.5 | 404.1 | 15 | 1/14 | `no_submission` | `76336e5c-e216-451b-af07-c8d2c79915bd` |
| 37 | `x2.fts03a.A8b.a2` | 0 |  | 423.4 | 480.1 | 17 | 3/9 | `contract_violation` | `9d8d001c-c489-4227-bd75-bcea15d01706` |
| 38 | `x2.fts03a.A7i16.a2` | 0 | AgentTimeoutError | 600.1 | 666.6 | 148 | 1/9 | `timeout` | `c930779e-1516-4406-b66b-ff88a0b66985` |
| 39 | `x2.fts03a.A5i16.a2` | 0 |  | 54.4 | 86.1 | 6 | 1/9 | `no_submission` | `b57283cf-96fc-4704-a927-3648dcbbe651` |
| 40 | `x2.fts02a.A7i16.a2` | 0 | NonZeroAgentExitCodeError | 148.7 | 179.7 | 7 | 1/22 | `no_submission` | `f6183433-f241-43f6-8efd-136f64474803` |
| 41 | `x2.fts02a.A5i16.a2` | 0 | AgentTimeoutError | 600.2 | 631.2 | 6 | 1/22 | `timeout` | `91c4a724-1fd4-4a9d-8e4c-35d59f80f17c` |
| 42 | `x2.fts02a.A8b.a2` | 0 |  | 286.6 | 346.2 | 14 | 1/22 | `no_submission` | `0ccbb360-1df8-4eeb-829a-6e991841979d` |
| 43 | `x2.fts01b.A5i16.a2` | 0 |  | 136.9 | 165.6 | 8 | 2/20 | `contract_violation` | `1d58d951-4326-427f-9b25-40ee8c3f932b` |
| 44 | `x2.fts01b.A8b.a2` | 0 |  | 367.3 | 407.1 | 14 | 2/20 | `contract_violation` | `674ffa80-7033-467a-ad43-cebeb6de93cb` |
| 45 | `x2.fts01b.A7i16.a2` | 1 | AgentTimeoutError | 600.1 | 639.4 | 91 | 20/20 |  | `69a44806-df4e-4c0f-b597-d84a7cf0267b` |
| 46 | `x2.fts01a.A8b.a2` | 0 |  | 279.3 | 320.3 | 9 | 4/9 | `contract_violation` | `ba6cd68f-fea5-47e3-90d9-32accd95fe4e` |
| 47 | `x2.fts01a.A7i16.a2` | 0 | AgentTimeoutError | 600.1 | 639.4 | 43 | 2/9 | `timeout` | `553725e7-84e7-4277-a4e3-d7222b157543` |
| 48 | `x2.fts01a.A5i16.a2` | 0 | AgentTimeoutError | 600.1 | 632.1 | 144 | 3/9 | `contract_violation` | `c7656fab-b47e-43ea-8467-51ae3c150bd9` |
