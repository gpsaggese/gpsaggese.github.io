# Matched Trial Protocol of the Follow-up

- **Status**: frozen on 2026-12-13 (local date), approved by the user, before
  any follow-up trial (`R17`, `D74`)
  - The commit of this file is recorded in
    `experiments/followup_trials/slots.json` before trial 1
  - The inputs, the graders, the prompts, and the configurations stay fixed
    after the first result; any later change is logged as a decision that names
    the trials it affects
- **Scope**: Goose `A5i` and OpenCode `A7i` on the 6 follow-up tasks of `D69`:
  12 planned trials, 1 attempt per framework and task
- **Outside every count**:
  - The earlier Goose pilot of `D67` and `D68` (`experiments/pilot_goose/`,
    `experiments/pilot_goose_regrade/`) on the published bundles
  - The model-free validation jobs of `experiments/followup_bundles/`,
    `experiments/followup_fts05a/`, and `experiments/followup_dataset/`
  - The qualification and isolation diagnostics

## Configurations

| Setting              | Goose `A5i`                                         | OpenCode `A7i`                                        |
| :------------------- | :-------------------------------------------------- | :---------------------------------------------------- |
| Config file          | `experiments/followup_isolation/A5i.json`           | `experiments/followup_isolation/A7i.json`             |
| Framework version    | Goose `v1.61.1`, preinstalled, `skip_install=true`  | OpenCode `1.19.6`, preinstalled, `skip_install=true`  |
| Harbor               | `0.27.0`, agent `goose`                             | `0.27.0`, agent `opencode`                            |
| Model                | `qwen3:8b`, `Q4_K_M`                                | the same                                              |
| Model digest         | `sha256:a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f` | the same                  |
| Model server         | Ollama `0.40.16` on `127.0.0.1:11435`, through the record-only proxy on `11436` | the same          |
| Context window       | 8,192 tokens                                        | 8,192 tokens                                          |
| Output-token limit   | none sent: the server default                       | explicit `limit.output` 2,048, sent as `max_tokens` 2048 |
| Thinking             | off, `reasoning_effort` none                        | off, `reasoning_effort` none                          |
| Sampling             | none sent: model defaults                           | no temperature sent: model defaults                   |
| Tool permissions     | `GOOSE_MODE` auto                                   | `--dangerously-skip-permissions`, no web tools        |
| Agent image          | `fin_ts_agents_agents:0.1.0` `sha256:64eb45c8...`   | the same image                                        |
| Relay image          | `fin_ts_agents_model_relay:0.1.0` `sha256:2efb9dbd...` | the same image                                     |

- The output-token limit is a known difference that OpenCode needs (`D69`):
  OpenCode keeps 6,144 tokens of the window for its input, while Goose sends no
  limit and the server default applies; it is recorded and not equalized

## Tasks and Shared Hashes

- Each pair of trials uses one bundle, built once with `--environment followup`
  from the private data; the runner checks its task hash before each trial

| Pair | Case      | Bundle    | Task hash, shared by both trials                                   |
| ---: | :-------- | :-------- | :----------------------------------------------------------------- |
|    1 | `FTS-01A` | `fts-01a` | `842ccf134711fdec57607c240390038ff200425093845dc69ef49d3e5ab7943a` |
|    2 | `FTS-01B` | `fts-01b` | `7f74908a764f3fca861e345801a4b27463699ceaa3eeb925f57eac56f79cc229` |
|    3 | `FTS-02A` | `fts-02a` | `990871be948bf4f088a9c2254faddda684b5f68bbf0337cc331a0ae80d13edda` |
|    4 | `FTS-03A` | `fts-03a` | `2c9d77af0f1866d0ade3be7b6c23c486511b3ebfeb4f6d459059dd60c64bb920` |
|    5 | `FTS-04A` | `fts-04a` | `ae6f54d3dfb15a8519c36a03c044c0c844d5872fde383404247f0d1e0bcb9338` |
|    6 | `FTS-05A` | `fts-05a` | `806e40f460d5a52f268e379cd1fd132242c6f603a44b05092486249c6816ed56` |

- Hash method: sha256 of `json.dumps(files, sort_keys=True)`, where `files` maps
  each path of the task in the builder's `tree_hash.json` to its sha256
- The readiness evidence of each bundle is in
  `experiments/followup_dataset/manifest.json`

## Run Order

- One trial at a time on the same host, each in a fresh Harbor job with `-n 1`,
  through `harbor/fin_ts_agents_run_capped.py`
- The framework that goes first alternates by pair, so neither framework always
  runs first on a task or later in the session

| Order | Trial              | Order | Trial              |
| ----: | :----------------- | ----: | :----------------- |
|     1 | `fu.fts01a.A5i`    |     7 | `fu.fts03a.A7i`    |
|     2 | `fu.fts01a.A7i`    |     8 | `fu.fts03a.A5i`    |
|     3 | `fu.fts01b.A7i`    |     9 | `fu.fts04a.A5i`    |
|     4 | `fu.fts01b.A5i`    |    10 | `fu.fts04a.A7i`    |
|     5 | `fu.fts02a.A5i`    |    11 | `fu.fts05a.A7i`    |
|     6 | `fu.fts02a.A7i`    |    12 | `fu.fts05a.A5i`    |

## Execution

- Each trial is one call, from the project dir:
  ```bash
  > python3 harbor/fin_ts_agents_run_cohort.py \
      --config experiments/followup_isolation/<A5i|A7i>.json \
      --task <PRIVATE>/bundles/<bundle> --job_name <trial> \
      --jobs_dir <PRIVATE>/trials/jobs --summary_dir <PRIVATE>/trials/summaries
  ```
  - `<PRIVATE>` is the private dir of the follow-up, outside the repo
  - The runner starts the record-only proxy with a fresh log for the trial and
    stops it after the job; the job runs through the capped launcher with `-n 1`
- Fresh sessions: each trial is a new Harbor job with new containers, volumes,
  and agent session; no agent state passes between trials
  - The project model server of `D54` runs for the whole matrix and is stopped
    after it; it keeps the weights loaded, not any conversation
- A passive `docker inspect` of the agent and relay containers records the
  isolation of each trial; nothing runs inside the agent container
- `experiments/followup_trials/slots.json` holds the state of each slot: its
  status, its job name and Harbor job ID, its attempts, and UTC times, written
  before and after each launch
  - On a resume, a slot that is not `pending` or `done` is inspected first: a
    finished job is recorded from its job dir, and a running one is waited for;
    no trial is ever launched twice
- The matrix runs once, slot after slot; a check before a trial that fails stops
  the matrix before that trial

## Time Limits and Resources

- Agent phase: 600 seconds per trial, from `task.toml` `[agent]
  timeout_sec`, the same for both frameworks (`R19`, `R39`)
- Verifier: 600 seconds; each run of `solve.py` by the verifier: 120 seconds,
  and 360 seconds for all the runs of one grade, as each instruction states
- Environment build: 600 seconds; agent and verifier: 2 CPUs and 2,048 MB each

## Checks Before Each Trial

- The bundle task hash equals the table above
- The environment files equal `net_check`, and the agent and relay image IDs
  equal the table above
- The model server is Ollama 0.40.16, and the 3 identifiers of
  `experiments/cohort/local_model.json` match
  - The server lists `qwen3:8b` with the digest
    `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`
  - Its manifest file has the sha256
    `b3d9ba7c899cfd112df2574c6a91458a70b724c5e4e50dfffd75574b2d1648e7`
  - The weights layer of the manifest is the model digest above
- The proxy port is free, so the runner's proxy is the only one
- The capped launcher's disk checks pass
- A failed check stops the session before the trial; it is not a trial result

## Scoring

- A trial **passes** if it ends without a Harbor exception and its
  `reward.json` has reward 1: every verification test of `T1` to `T6` passes on
  the hashed bundle
- **Primary result** (`D74`): per framework, the number of verified tasks passed
  out of the 6 scheduled tasks, e.g., `Goose 3 / 6`
  - Unscored trials are shown separately next to it, with their reasons, e.g.,
    `1 unscored`; an unscored trial never counts as passed
- **Secondary result** (`D74`): passed over scored trials, the rate of `R21`
- **Pairs**: per task, both passed, only Goose passed, only OpenCode passed, or
  both failed; a pair with an unscored trial is listed apart as incomplete
- Each trial that does not pass gets its categories from the tags of its failed
  tests (`D28`)
- The 12 results are paired by task, for a per-task comparison of the 2
  frameworks; with 6 tasks, the study reports counts and makes no claim of a
  significant difference

## Failure Attribution and Retries

- Each trial is labeled `passed`, `agent_failure`, or `infra_failure` by the
  fixed table of `02.7` (`D28`)
  - `AgentTimeoutError` is an agent failure, unless independent evidence
    establishes an infrastructure failure (`D12`, `R22`)
  - A reward 0 with `grader_error` 1 is an agent failure, unless the evidence of
    `D57` shows an infrastructure cause
  - A job with the launcher label `infra_or_agent_review` is decided with
    evidence before scoring (`D57`)
  - A model request that does not reach the local model through the relay, or a
    runtime capture that shows the agent container off the internal network,
    is an infrastructure failure
- A confirmed infrastructure failure is retried at most 2 times with the same
  bundle hash, model digest, and configuration; an agent failure is never
  retried, and a zero score or an agent timeout is kept (`D12`, `R21`)
  - An exception type that the fixed table labels `infra_failure` is confirmed
    by the table, and the retry runs right after it
  - A failure that needs evidence, e.g., `infra_or_agent_review` or a
    `grader_error`, is decided after the matrix and before the report; if the
    evidence confirms an infrastructure cause, its retry runs then, and the
    decision is logged
- A trial whose infrastructure failure is still unresolved after 2 retries is
  **unscored**
- Every relabel is logged as a decision

## Records of Each Trial

- As in `R23`: the agent's raw output, the result of each test, the agent and
  proxy logs, the runtime capture of the isolation, the configuration, the task
  hash, the tool versions, and UTC timestamps
- The private material stays outside the repo until the experiments end
  (`D35`); the repo gets only hashes, counts, test names, labels, and job IDs
- A regrade of the stored outputs must give the same test results (`R24`)

## Decisions of the Freeze (`D74`)

- The primary result is passes out of the 6 scheduled tasks; the scored-trial
  rate of `R21` is secondary
- 1 formal attempt per framework and task; the second attempt of `R20` is not
  run in the follow-up
- The output-token limit differs, as documented: OpenCode sends 2,048, and
  Goose sends none
