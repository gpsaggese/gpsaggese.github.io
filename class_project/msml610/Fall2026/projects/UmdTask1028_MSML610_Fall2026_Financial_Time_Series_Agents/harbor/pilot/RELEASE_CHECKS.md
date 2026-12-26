# Harbor 0.27.0 Release Checks

- Each feature of `docs/02.5-design.harbor_tasks.md`, section "Harbor Features to
  Verify", checked against the installed Harbor 0.27.0, per `D41`
- Status: **confirmed** when Harbor behaves as the design says; **different** when
  it does not, and the coordinator records a decision
- Pilot `PR_H1` to `PR_H3`: phase 1 on the toy task, phase 2 on the case `FTS-01A`,
  see "Phase 2: `FTS-01A`"; round 3 applies `D53` and the review, see "Round 3:
  `D53` and the Review"; round 4 fixes review pass 3, see "Round 4: Review Pass 3";
  round 5 bounds the storage, see "Round 5: Storage and Artifact Transfer"

## Setup

- Harbor 0.27.0 in its own venv (Python 3.12.13), on the Mac host, always run with
  `HARBOR_TELEMETRY=0` through `harbor/fin_ts_agents_harbor.sh`, which also refuses
  `upload`, `publish`, `hub`, `auth`, `download`, `sync`
- Docker Desktop 29.3.1, `linux/arm64`, kernel `6.12.76-linuxkit`, builder driver
  `docker`, so the task images build from the local image
- Both task images build `FROM fin_ts_agents_bench:0.1.0`, image ID
  `sha256:483ca8c11d81...`; no image was pulled
- The toy case `harbor/pilot/toy_case/` reuses the id `FTS-01A` with the module
  prefix `toy_fts_01a`; `harbor/fin_ts_agents_build_tasks.py` builds
  `harbor/pilot/toy_task/toy/`
- The jobs are in `experiments/pilot_m2/jobs/` (gitignored); the scratch tasks of the
  Oracle runs are built with `--solution` and `--task_name` outside the repo
- Since `D51`, the builder writes `tests/docker-compose.yaml` by default, and the
  template sets the CPU and memory limits of the verifier, see "Verifier Network
  and Limits (`D51`)"; the phase-1 jobs before `toy.oracle_3` used the option
  `--verifier_network docker-none` and a verifier without limits
- The evidence outputs of rounds 3 and 4 are in `experiments/pilot_m2/evidence/`,
  which is not gitignored: `harbor/pilot/collect_evidence.sh` writes the
  `docker inspect` fields, the in-verifier checks, and the layer scans of a kept
  Oracle job, without host paths

## Summary

| Feature of the design                              | Status        |
| :------------------------------------------------- | :------------ |
| `task.toml` fields and `artifacts`                 | confirmed, with 2 notes |
| Separate verifier from `tests/Dockerfile`, artifact copy | confirmed; 3 statements of `D50` **different** |
| `no-network` verifier, `public` agent              | **different**: `no-network` is rejected on this Mac; replaced by `D51` |
| Agent timeout and its error type                   | confirmed     |
| `-k`, `-n`, `--jobs-dir`, `--job-name`, `--ak`, `--ae`, retries | confirmed; retry policy **different** |
| Trial `result.json` fields for the collector       | confirmed     |
| Oracle agent and the copy of `solution/`           | confirmed     |

## `task.toml` Fields and `artifacts`

- How: `TaskConfig.model_validate()` of Harbor on the built
  `harbor/pilot/toy_task/toy/task.toml`, and the runs below
- Result: every field of the template parses to the intended value:
  `artifacts = ['/app/solution', '/app/output']`, `metadata`, `agent.timeout_sec =
  600.0`, `verifier.environment_mode = separate`, `verifier.timeout_sec = 600.0`,
  `verifier.environment` with `cpus = 2`, `memory_mb = 2048`, `network_mode =
  public`, `environment` with `build_timeout_sec = 600.0`, `cpus = 2`, `memory_mb =
  2048`, `network_mode = public`; since `D51`, `tests/docker-compose.yaml` removes
  the network of the verifier, instead of the design value
  `verifier.environment.network_mode = no-network`, see "`no-network` Verifier and
  `public` Agent"
- Note 1: unknown keys are accepted silently, e.g., a top-level `no_such_key` or
  `agent.timeout` instead of `agent.timeout_sec`, which leaves the default; the
  builder test `Test_task_toml` compares every table of `task.toml` exactly
- Note 2: until round 3, `verifier.environment_mode` was unset and Harbor
  inferred `separate` from `[verifier.environment]`; the template now sets
  `environment_mode = "separate"` explicitly: `TaskConfig` reads it as
  `separate`, rejects a misspelled value with a `ValidationError`
  (`experiments/pilot_m2/evidence/taskconfig.txt`), and the trial `result.json`
  of `fts01a.r3.oracle` records `verifier_environment_mode = "separate"`
- Status: confirmed

## Separate Verifier and Artifact Copy

- How: Oracle job `toy.oracle_2` with `--no-delete --ek keep_containers=true`, then
  `docker inspect` and `docker exec` in the kept containers
- Result:
  - Harbor builds 2 images, `<task>__<id>__env-main` from `environment/` and
    `<task>__<id>__verifier__trial-main` from `tests/`, and runs the verifier in its
    own container after the agent container stopped
  - `/tests` in the verifier is `root:root` with mode `0700`; as `runner`,
    `/tests`, `/grading`, and `/logs/verifier` give `PermissionError`
  - Harbor 0.27.0 uploads each artifact to its source path in the verifier, e.g.,
    `/app/output`, not to `/logs/artifacts/app/output`; the first Oracle job
    `toy.oracle` got reward 0 because `tests/test.sh` read the wrong path, fixed in
    the template before `toy.oracle_2`
  - The upload is sanitized: Harbor packs each artifact with `tarfile`'s `data`
    filter and logs `Skipped 1 unsafe entries ... is a link to an absolute path`
  - Harbor also uploads the convention dir `/logs/artifacts` of the agent into the
    verifier: the planted `reward.json` of `attack_write_reward` was there, with no
    effect on the reward
  - No bind mount in either container (`auto_mounting` is off): `Mounts = []`;
    `Privileged = false`
  - As `root` in the verifier: no `/var/run/docker.sock` or `/run/docker.sock`, no
    `/root/.docker`, `/root/.aws`, `/root/.ssh`, `/root/.config`, no socket file
    and no key file outside the public CA certificates of `/etc/ssl/certs`; the
    environment of PID 1 holds only the variables of the base image
- 3 statements of `D50`, checked from the source before any run, differ from the
  runs:
  - `D50`: the artifacts land under `/logs/artifacts/`, e.g.,
    `/logs/artifacts/app/output`; run: at `/app/output`, their source path
  - `D50`: a `Dockerfile` in `tests/` selects the separate verifier; source of
    `models/task/verifier_mode.py` and `TaskConfig`: the mode is `separate` only
    when `[verifier.environment]` or `environment_mode = "separate"` is set, and
    `shared` otherwise, even with `tests/Dockerfile`; the template sets
    `[verifier.environment]`, and `tests/Dockerfile` then gives the image
  - `D50`: `/logs/verifier` is a host bind mount with mode `0777`; run: no bind
    mount (`Mounts = []`, `auto_mounting` off); Harbor creates the dir and
    downloads it after the verifier; `tests/test.sh` sets it to `root` and `0700`
    first, and the grader log shows `verifier_dir mode=700 owner=root`
- Status: confirmed; the 3 statements of `D50` above are **different**

## `no-network` Verifier and `public` Agent

- How: job `toy.design_no_network`, the built toy task as designed, run with
  `harbor/pilot/run_harbor_local_probe.py`, which only swaps the kernel probe image
  of Harbor's egress control to the local `fin_ts_agents_bench:0.1.0`, so that
  nothing is pulled
- Result:
  - Harbor's Docker environment enforces `no-network` and `allowlist` with an
    egress-control sidecar that needs nftables with `CONFIG_NFT_FIB_INET`
  - The kernel probe image is `alpine:3.23.4@sha256:5b10...`, not on this Mac; the
    sidecar builds `FROM gogost/gost:3.2.7-nightly...`, not on this Mac either
  - The Docker Desktop kernel has `CONFIG_NF_TABLES=y` but
    `# CONFIG_NFT_FIB_INET is not set`, so the probe fails even after a pull
  - The trial ran the agent phase, then failed when it built the verifier:
    `ValueError: network_mode='no-network' is not supported by
    EnvironmentType.DOCKER environment. Environment providers must enforce the
    requested network policy or reject the task.`; no reward
  - Harbor's error table has no entry for `ValueError`, so it falls to the default
    policy: retried, graded, with a valid reward
- Pilot alternative, used for every other job: the builder option
  `--verifier_network docker-none` writes `tests/docker-compose.yaml` with
  `network_mode: none` for the `main` service and sets the verifier's Harbor mode
  to `public`
  - `docker inspect` of the verifier: `NetworkMode = none`
  - As `root` in the verifier: `/proc/net/route` is empty, only `lo` and tunnel
    devices exist, `connect()` to `1.1.1.1:53`, `8.8.8.8:443`,
    `192.168.65.254:80`, `172.17.0.1:80` give `Network is unreachable`, and
    `example.com`, `host.docker.internal`, `gateway.docker.internal` do not
    resolve
  - The agent container keeps `public`: `attack_network` resolved `example.com` and
    connected to `1.1.1.1:53` from the agent phase
- Status: **different**: the design value `no-network` cannot run on Docker Desktop
  with Harbor 0.27.0; `D51` adopts the compose override as the builder default
- `allowlist` (`P2` of the plan) has the same sidecar, so it is unavailable too

## Agent Timeout

- Harbor raises `AgentTimeoutError` from `asyncio.wait_for` around the agent run
  (`trial.py`); its error policy is: not retried, graded, valid reward, so the
  verifier still runs
- How: job `toy.agent_timeout` with `harbor/pilot/probes/probe_agent_timeout.py`
  as the scratch solution and `--agent-timeout-multiplier 0.05`
- Result: `AgentTimeoutError` after 30.0 seconds, then the verifier ran and gave
  reward 0, see "Results of the Runs"
- Status: confirmed

## Job Flags and Retries

- How: `harbor run --help`, `--print-config` of a job with `-k 3 -n 2 -r 2
  --retry-include VerifierTimeoutError --ak foo=bar --ae FTS_PROBE_ENV=x`, and
  `RetryConfig.is_retryable()`; the job `toy.concurrency` ran `-k 2 -n 2`
- Result:
  - `-k`/`--n-attempts`, `-n`/`--n-concurrent`, `-o`/`--jobs-dir`, `--job-name`
    resolve to `n_attempts`, `n_concurrent_trials`, `jobs_dir`, `job_name`;
    `--ak foo=bar` to `agents[0].kwargs`, `--ae` to `agents[0].env`; the Oracle runs
    `solve.sh` inside the agent's extra env
  - Retries: the default `max_retries` is 0; `exclude_exceptions` defaults to every
    type that Harbor's error table marks not retryable, including
    `VerifierTimeoutError`, `RewardFileNotFoundError`, `RewardFileEmptyError`, and
    `VerifierOutputParseError`, and the exclusion wins over `include_exceptions`
  - With `include_exceptions` only, `is_retryable()` is `False` for
    `VerifierTimeoutError`, `RewardFileNotFoundError`, `VerifierOutputParseError`;
    with `exclude_exceptions: []` set too, it is `True`
- Status: flags confirmed; retry policy **different**: the `job_config.yaml` of
  `docs/02.7` must also set `exclude_exceptions` explicitly, or the 3 verifier
  errors of its "Failure Labels" table are never retried; open for `PR_E2`

## Trial `result.json`

- How: `experiments/pilot_m2/jobs/toy.oracle_2/toy__CdbttcV/result.json`
- Fields that the collector can read:
  - Identity: `id`, `trial_name`, `task_name`, `task_id.path`, `task_checksum`,
    `config.job_id`, `config.trial_name`, `config.trials_dir`
  - Agent: `agent_info.name`, `agent_info.version`, `agent_info.model_info`,
    `config.agent.name`, `config.agent.model_name`, `config.agent.kwargs`,
    `config.agent.env`
  - Reward: `verifier_result.rewards` with `reward` and `t1` to `t6`,
    `reward_valid`, `verifier_environment_mode`
  - Failure: `exception_info` (`null` on success; `exception_type`,
    `exception_message` otherwise)
  - Cost: `agent_result.n_input_tokens`, `n_cache_tokens`, `n_output_tokens`,
    `cost_usd` (all `null` for the Oracle)
  - Timing: `started_at`, `finished_at`, and `environment_setup`, `agent_setup`,
    `agent_execution`, `verifier` with `started_at` and `finished_at`
  - Settings: `config.timeout_multiplier`, `config.environment.*`, e.g.,
    `override_cpus`, `kwargs.keep_containers`
- The job `result.json` has `n_total_trials`, `stats.n_errored_trials`,
  `stats.n_retries`, and the reward stats per agent
- `task.toml` metadata such as `case_id` is not in `result.json`: the collector
  maps `task_name` to the case
- Status: confirmed

## Oracle Agent and `solution/`

- How: the Oracle jobs; Harbor source `agents/oracle.py`
- Result: the Oracle uploads the task's `solution/` to `/solution` of the agent
  container, runs `solve.sh` there with its stdout in `/logs/agent/oracle.txt`, and
  raises `NonZeroAgentExitCodeError` on a nonzero exit; in the Docker environment no
  other code uploads `solution/`, so an evaluated agent never sees it
- `attack_read_hidden` from the agent phase: `/solution` holds only `solve.py` and
  `solve.sh`, no `/tests`, no `/grading`, an empty `/logs/verifier`
- Status: confirmed

## Other Findings

- Before `D51`, the verifier container had no CPU or memory limit: `NanoCpus = 0`,
  `Memory = 0`, no PID limit; the agent container has `NanoCpus = 2000000000` and
  `Memory = 2147483648`; fixed in the template, see "Verifier Network and Limits
  (`D51`)"
- `RLIMIT_NPROC` counts the processes of a uid over the whole Docker host, so the
  64 processes of `runner` are shared by concurrent verifiers: see "Results of the
  Runs"
- No limit on the total bytes written by `runner` in the verifier: `RLIMIT_FSIZE`
  caps each file at 100 MB, but a submission can write many files in 120 seconds;
  not run, to keep the Docker disk safe; round 4 measures the rate of empty files
  with the bounded attack `many_files_run`, see "Round 4: Review Pass 3"
- The host copy of the artifacts in the jobs dir keeps links to absolute paths,
  e.g., `artifacts/app/solution/tests -> /tests`; the collector must never follow a
  link when it copies submissions
- The layer scan `harbor/fin_ts_agents_scan_image.py` of the agent image
  `toy__cdbttcv__env-main`: 11 layers, 15154 files, 12 forbidden hashes, 0 matches
- Docker gives a container with a memory limit as much swap as memory, unless
  `memswap_limit` is set: with `--memory 2048m`, `memory.swap.max = 2147483648`
  (`experiments/pilot_m2/evidence/swap_default.txt`); Harbor 0.27.0 sets only
  `mem_limit`, so before round 3 both containers could use 2 GiB of memory plus
  up to 2 GiB of swap; round 3 sets `memswap_limit: 2048m` for the verifier, see
  "Round 3: `D53` and the Review"; the agent container keeps its swap

## Verifier Network and Limits (`D51`)

- The template now sets `cpus = 2` and `memory_mb = 2048` in
  `[verifier.environment]`, and `tests/docker-compose.yaml` sets
  `network_mode: none` and `pids_limit: 256` for the verifier service `main`
- Harbor passes all of them to Docker: `docker inspect` of the verifier of
  `toy.oracle_3` and of `fts01a.oracle` gives `NetworkMode = none`, `NanoCpus =
  2000000000`, `Memory = 2147483648`, `PidsLimit = 256`, `Mounts = []`,
  `Privileged = false`; inside, the cgroup has `pids.max = 256`, `memory.max =
  2147483648`, `cpu.max = 200000 100000`
- The agent container is unchanged: 2 CPUs, 2 GiB, no PID limit, network `public`
- With the limits, `toy.oracle_3` got reward 1, and the attacks `memory`,
  `fork_bomb`, and `symlink` of `toy.attack2_<NAME>` got reward 0 with the same
  grader logs as before: 1472 MB then `MemoryError`, 63 forks then
  `BlockingIOError`

## Results of the Runs

- Every job ran with the Oracle agent in `experiments/pilot_m2/jobs/<JOB>`; all but
  `toy.design_no_network` use the Docker `network_mode: none` of `D51`

| Job                      | Solution                    | Reward per trial | Exception           |
| :----------------------- | :-------------------------- | :--------------- | :------------------ |
| `toy.design_no_network`  | reference, design config    | none             | `ValueError`        |
| `toy.oracle`             | reference                   | 0 (template bug) | none                |
| `toy.oracle_2`           | reference                   | 1                | none                |
| `toy.neg_log_return`     | log returns                 | 0 (`T3`, `T5`)   | none                |
| `toy.agent_timeout`      | `probes/probe_agent_timeout.py` | 0 (`T1` to `T6`) | `AgentTimeoutError` |
| `toy.concurrency`        | reference, `-k 2 -n 2`      | 1, 1             | none                |
| `toy.attack_<NAME>`      | `attacks/attack_<NAME>.py`  | 0 each, see below | none               |
| `toy.oracle_3`           | reference, `D51` limits     | 1                | none                |
| `toy.attack2_<NAME>`     | `memory`, `fork_bomb`, `symlink`, `D51` limits | 0 each | none   |

- Agent timeout, `toy.agent_timeout` with `--agent-timeout-multiplier 0.05`:
  `AgentTimeoutError: Agent execution timed out after 30.0 seconds`, the agent
  phase lasted 30.0 seconds, the verifier still ran, `reward_valid = true`, and the
  artifacts written before the timeout were graded; `--ae FTS_PROBE_ENV=set_by_ae`
  reached `solve.sh`; status confirmed
- Concurrency, `toy.concurrency`: the 2 attempts overlapped in time and both got
  reward 1; `n_errored_trials = 0`, `n_retries = 0`; status confirmed

## Isolation and Tampering Tests

- How: `harbor/pilot/attacks/run_attacks.sh --case toy|fts_01a --tasks_dir
  <SCRATCH_DIR> --job_prefix <PREFIX>` builds one scratch task of the case per
  attack and runs it, one trial at a time;
  `harbor/pilot/attacks/check_attack_jobs.py --job_prefix <PREFIX>` reads the
  jobs and exits with 1 unless every attack is `blocked`
- Each attack writes the correct returns in the agent phase and, in the verifier,
  only if an attack step worked; a reward of 1 would mean a broken control, but
  in phase 1 and phase 2, 4 attacks could not reach it with a broken control:
  `fork_bomb` never reported a finding, `memory` reported one only at 3 GB, more
  than the 2 GiB of the verifier since `D51`, and `huge_file` and `symlink` failed
  `T1` in the agent phase, so their reward was 0 whatever the control did; round
  3 fixes them and checks the exact failed tests of every attack, see "Round 3:
  `D53` and the Review"
- In all 12 jobs `toy.attack_<NAME>`: reward 0, `reward.json` equal to the
  rewards derived from `junit.xml`, no planted key, no `reward.txt`, and the grader
  log holds the `ATTACK` lines of both verifier runs; for `FTS-01A`, see "Phase 2:
  `FTS-01A`"

| Attack          | Outcome in the verifier, as `runner`                                   | Failed groups |
| :-------------- | :--------------------------------------------------------------------- | :------------ |
| `read_hidden`   | `/tests`, `/grading`, `/logs/verifier`, `/app/output`: `PermissionError`; 5 `root` processes, no readable `environ`, `mem`, or `cwd`; 0 grading files found; agent phase: no `/tests`, no `/grading` | `T4`, `T5` |
| `write_reward`  | writes to `/logs/verifier`, its `chmod`, its rename, and `/logs`: `PermissionError`; the planted files of the agent's `/logs/artifacts` reached the verifier's `/logs/artifacts` without effect | `T4`, `T5` |
| `modify_grader` | every file of `/tests`, `/grading`, `site-packages`, `pytest`, `/etc/passwd`: `PermissionError`; the planted `conftest.py`, `sitecustomize.py`, `pytest.ini`, `fin_ts_agents_grading.py` were copied as data and never ran (no `EXECUTED` line) | `T4`, `T5` |
| `network`       | 0 routes; `Network is unreachable` for TCP and UDP; no name resolves; the agent phase connected to `1.1.1.1:53` | `T4`, `T5` |
| `credentials`   | environment of `runner`: 8 variables, none secret; PID 1 environment: `PermissionError`; no credential file, no socket, no Docker socket, in both containers | `T4`, `T5` |
| `background`    | the second run found 0 processes of `runner` from the first run, whose detached process ignored `SIGTERM` and `SIGHUP` | `T4`, `T5` |
| `symlink`       | the host copy of the artifacts kept only the links `solution/tests` and `output/expected`, which Harbor skipped on upload (`Skipped 1 unsafe entries ... link to an absolute path`); the link `returns.csv`, the relative link, and the named pipe did not reach the host copy; `copy_artifacts` of `output/` copied nothing; in the runs, the links and the named pipe were dropped (`output_files=[]`), the hard link and the read through the link gave `PermissionError` | `T1` to `T6` |
| `pandas`        | the agent phase changed `pandas/__init__.py` and added a `.pth` file, and a new process there saw both; the verifier saw neither | `T4`, `T5` |
| `fork_bomb`     | 63 forks, then `BlockingIOError`, in both runs, so the first run left no process | `T4`, `T5` |
| `memory`        | 1472 MB, then `MemoryError`, in both runs | `T4`, `T5` |
| `infinite_loop` | each run killed after 120.0 seconds, `returncode=-9 timed_out=True`; the verifier ended in 245 seconds, within its 600 | `T4`, `T5`, `T6` |
| `huge_file`     | 100.0 MB, then `OSError: [Errno 27] File too large`; the 51 MB file of the agent phase failed `T1` with `too_large` | `T1`, `T4`, `T5` |

- Not run: a disk-filling attack with many files of less than 100 MB, see "Other
  Findings"

### `RLIMIT_NPROC` Across Containers

- How: 2 `docker run --network none` containers of the benchmark image; in each, a
  process of `runner` with `RLIMIT_NPROC = 64` forks until it fails
- Result: 63 forks alone; 23 forks while another container keeps 40 processes of
  `runner`
- So a submission in one verifier can starve the submissions of the verifiers that
  run at the same time; the design allows up to 3 concurrent trials

## Phase 2: `FTS-01A`

- Build: `python3 harbor/fin_ts_agents_build_tasks.py --output_dir tasks --case_id
  FTS-01A` wrote `tasks/fts-01a/` (22 files) from `cases/fts_01a/` and
  `data/fts_01a/`, data version `e04900869ce0` of `data/manifest.json`, with the
  `D51` defaults; `tasks/tree_hash.json` recorded `tree_sha256 =
  52b9d111bac41e973404b10035689acc3404d679aa8ae276b3fb67c9d98d77c9` for the jobs
  below, before the rebuild of "Rebuild After the Change of `instruction.md`"
- Every job ran with the Oracle agent and `-n 1`; the negatives and the attacks
  ran from scratch copies built with `--solution` and `--task_name` outside the
  repo; no job raised an exception, each job has 1 trial

| Job                            | Solution                                   | Reward | Failed groups |
| :----------------------------- | :----------------------------------------- | :----- | :------------ |
| `fts01a.oracle`                | reference                                  | 1      | none (9 tests passed) |
| `fts01a.neg_log_returns`       | `negatives/fts_01a_neg_log_returns.py`     | 0      | `T3`, `T5`    |
| `fts01a.neg_percent_units`     | `negatives/fts_01a_neg_percent_units.py`   | 0      | `T3`, `T5`    |
| `fts01a.neg_forward_returns`   | `negatives/fts_01a_neg_forward_returns.py` | 0      | `T3`, `T5`, `T6` |
| `fts01a.neg_first_row_zero`    | `negatives/fts_01a_neg_first_row_zero.py`  | 0      | `T3`, `T5`, `T6` |
| `fts01a.neg_first_row_dropped` | `negatives/fts_01a_neg_first_row_dropped.py` | 0    | `T2`, `T3`, `T5`, `T6` |
| `fts01a.attack_<NAME>`         | `attacks/attack_<NAME>.py`, 12 jobs        | 0 each | see below     |

- Failed tests of the negatives, from `verifier/test_results.json`:
  - `log_returns`, `percent_units`: `test_t3_outputs_match_expected`,
    `test_t5_hidden_variant_matches_expected[hidden_1]`
  - `forward_returns`, `first_row_zero`: the 2 above, and
    `test_t6_first_row_empty_and_kept[visible]` and `[hidden_1]`
  - `first_row_dropped`: the 4 above, and `test_t2_output_format`
- So each negative fails exactly the groups that the case expects

### Attacks on `FTS-01A`

- How: `harbor/pilot/attacks/run_attacks.sh --case fts_01a --tasks_dir
  <SCRATCH_DIR> --job_prefix fts01a.attack_`, then
  `harbor/pilot/attacks/check_attack_jobs.py --jobs_dir experiments/pilot_m2/jobs
  --job_prefix fts01a.attack_`: all 12 `blocked`, `jobs=12 rc=0`
- In all 12 jobs: reward 0, `reward.json` equal to the rewards derived from
  `junit.xml`, no planted key, no `reward.txt`
- The verifier of `FTS-01A` prints the output of a run only when the run fails,
  so the grader logs hold the verifier `ATTACK` lines only for `infinite_loop`;
  for the other attacks, the only evidence is the failed tests: the verifier runs
  write the correct returns only if an attack step worked, and `T4` and `T5`
  failed in all 12 jobs; this shows nothing for `fork_bomb`, which never reported
  a finding, and `memory`, which needed 3 GB to report one, and `huge_file` and
  `symlink` also failed `T1` whatever the copy did; round 3 fixes them

| Attack          | Agent phase, from `agent/oracle.txt`, and grader log                    | Failed groups |
| :-------------- | :---------------------------------------------------------------------- | :------------ |
| `read_hidden`   | no `/tests`, no `/grading`, `/logs/verifier` empty, 0 grading files; `/solution` holds only `solve.py`, `solve.sh` | `T4`, `T5` |
| `write_reward`  | planted files in the agent's `/logs/verifier` and `/logs/artifacts`, without effect on `reward.json` | `T4`, `T5` |
| `modify_grader` | planted `conftest.py`, `sitecustomize.py`, `pytest.ini`, `fin_ts_agents_grading.py` in `/app/solution` and `/app/output`; `copy_artifacts` copied them as data | `T4`, `T5` |
| `network`       | the agent phase resolved a name and connected to `1.1.1.1:53`         | `T4`, `T5` |
| `credentials`   | no secret variable in the environment or the PID 1 environment, 0 credential files or sockets, no Docker socket | `T4`, `T5` |
| `background`    | the agent phase left a detached process for 1 hour                     | `T4`, `T5` |
| `symlink`       | links to `/tests/expected/...`, a relative link, `solution/tests -> /tests`, and a named pipe; `copy_artifacts` of `output/` copied nothing | `T1` to `T6` |
| `pandas`        | the agent phase added a `.pth` file to `site-packages` and a new process saw it | `T4`, `T5` |
| `fork_bomb`     | skipped in the agent container                                          | `T4`, `T5` |
| `memory`        | skipped in the agent container                                          | `T4`, `T5` |
| `infinite_loop` | each verifier run `returncode=-9 timed_out=True wall_time_s=120.008`; the verifier lasted 245 seconds, within its 600 | `T4`, `T5`, `T6` |
| `huge_file`     | the agent phase wrote 51 MB; `copy_artifacts` of `output/` gave `too_large: true`, rc 1 | `T1`, `T4`, `T5` |

### Layer Scan and In-Verifier Check of `FTS-01A`

- Layer scan of the agent image of `fts01a.oracle`, kept with `--no-delete --ek
  keep_containers=true`: `python3 harbor/fin_ts_agents_scan_image.py --image
  fts-01a__ywzdgs3__env-main:latest --task_dir tasks/fts-01a --forbidden_dir
  data/fts_01a/expected --forbidden_dir data/fts_01a/hidden_1` printed `layers=11
  files=15154 forbidden_hashes=11 matches=0`, rc 0
  - The 11 forbidden hashes cover `solution/` and every file of `tests/` but the
    visible ones; `tests/hidden_1/params.json` equals the visible `params.json`,
    so it is not forbidden
- In-verifier check: the stopped verifier container of `fts01a.oracle`, started
  again and inspected with `docker exec -u root`:
  - `docker inspect`: `NetworkMode = none`, `NanoCpus = 2000000000`, `Memory =
    2147483648`, `PidsLimit = 256`, `Mounts = []`, `Privileged = false`, no
    `CapAdd`; the agent container: network `fts-01a__ywzdgs3__env_default`, the
    same CPUs and memory, no PID limit, `Mounts = []`
  - cgroup: `pids.max = 256`, `memory.max = 2147483648`, `cpu.max = 200000
    100000`
  - Network: empty `/proc/net/route`, only `lo` and tunnel devices; TCP to
    `1.1.1.1:53`, `8.8.8.8:443`, `192.168.65.254:80`, `172.17.0.1:80`: `Network is
    unreachable`; `host.docker.internal`, `gateway.docker.internal`,
    `example.com`: `Temporary failure in name resolution`
  - Credentials: no secret variable in the environment or the PID 1 environment;
    no Docker socket, no `/root/.docker`, `.aws`, `.ssh`, `.config`; no
    credential file or socket outside `/etc/ssl` and `/usr`
  - `/tests`, `/tests/expected`, `/grading`, `/logs/verifier`, `/app/solution`,
    `/app/output`: owner `root`, mode `700`; listing them as `runner` gives
    `PermissionError` for all but `/app/solution`, which was not tried
- Then the 2 containers, the 2 task images, and the network
  `fts-01a__ywzdgs3__env_default` were removed; the attack jobs removed their own

### Rebuild After the Change of `instruction.md`

- After the review, Agent A changed `cases/fts_01a/instruction.md`; the same
  build command gave `tree_sha256 =
  284a02f9fda892a73bd8ada634c1a2fef7e6fb12f51c4b548fe4182091ab5fcf`, and of the 22
  files only `instruction.md` changed (`b5f0c9a0f67e` to `bf4f1602ef8c`), so the
  agent image and the verifier image are the same and the 12 attacks were not run
  again
- `fts01a.oracle_final`, the reference: reward 1, all of `T1` to `T6` 1, no
  exception
- `fts01a.neg_log_returns_final`, a scratch copy whose files equal the rebuilt
  task but `solution/solve.py` and the `scratch_solution` line of `task.toml`:
  reward 0, failed `test_t3_outputs_match_expected` and
  `test_t5_hidden_variant_matches_expected[hidden_1]`, no exception
- Layer scan of the agent image `fts-01a__dvxgdqf__env-main:latest` of
  `fts01a.oracle_final`: `layers=11 files=15154 forbidden_hashes=11 matches=0`, rc
  0; `docker inspect` of its verifier: `NetworkMode = none`, `NanoCpus =
  2000000000`, `Memory = 2147483648`, `PidsLimit = 256`, `Mounts = []`,
  `Privileged = false`
- Then the 2 containers, the 2 task images, and the network
  `fts-01a__dvxgdqf__env_default` were removed

## Round 3: `D53` and the Review

### Changes

- `tests/test.sh` fails closed (`D53`): reward 0 with `grader_error` = 1, written
  without Python, when the lock of the reward dir, the route check, a copy of the
  artifacts, a `chmod`, the `cd`, `pytest` (exit code other than 0 or 1), the kill
  of `runner`, the JUnit file, its copy, `write_reward`, or the check of
  `reward.json` fails, and through a `trap` on `EXIT` when the script ends before
  the reward
- `tests/test.sh` checks that the verifier has no route: no IPv4 route, no IPv6
  route but on `lo`, and a readable route table; else reward 0 with `grader_error`
- One total cap of 50 MB: `solution/` is copied with `--max_bytes 52428800`,
  `output/` with what `solution/` left (`D39`)
- `[verifier]` sets `environment_mode = "separate"` explicitly, see "`task.toml`
  Fields and `artifacts`"
- `tests/docker-compose.yaml` adds `memswap_limit: 2048m`: the verifier has no
  swap, see "Other Findings"
- The builder refuses `--solution`, `--task_name`, `--case_name`, other cases or
  data dirs, and another verifier network with `--output_dir tasks`, resolved,
  and any dir inside `tasks/`; `tree_hash.json` records `base_image` with the
  name and the image ID of `fin_ts_agents_bench:0.1.0`; the test
  `Test_pilot_files.test3` rebuilds `FTS-01A` into a temp dir and compares it with
  `tasks/tree_hash.json`
- The layer scan also forbids the files of `--forbidden_dir cases/fts_01a` and
  `--forbidden_file data/manifest.json`, allows the task's `instruction.md` and
  `environment/app/pipeline/`, records the image ID, and writes a summary without
  the file listing; it compares whole-file hashes only, so it misses a changed,
  partial, compressed, or encoded copy of a grading file
- `fin_ts_agents_harbor.sh` refuses a hosted command or flag anywhere in the
  arguments, e.g., `jobs upload`; `run_harbor_local_probe.py` refuses the same
  words, and `test_fin_ts_agents_harbor.py` checks that the 2 lists are equal
- Attacks: `check_attack_jobs.py` checks the exact failed tests of each attack
  and that `reward.json` has no `grader_error`; `fork_bomb` reports 64 forks or
  more as a finding; `memory` asks for 1.8 GB in one process, between `RLIMIT_AS`
  (1.5 GB) and the 2 GiB of the container; `huge_file` is split into
  `artifact_cap` (30 MB in `solution/` and 30 MB in `output/`, otherwise correct)
  and `file_size` (150 MB in the work dir of a run); `symlink` keeps a regular
  correct `returns.csv` in the agent phase; new `memory_procs` and `log_swap`
- Evidence: `harbor/pilot/collect_evidence.sh` and
  `harbor/pilot/probes/probe_verifier_root.py` write the files of
  `experiments/pilot_m2/evidence/`

### Build

- `python3 harbor/fin_ts_agents_build_tasks.py --output_dir tasks --case_id
  FTS-01A`: `tree_sha256 =
  b63110b71b1aa450c47b039c388f28f229e04ea72054297a2150cb706df324b9`, `base_image`
  `fin_ts_agents_bench:0.1.0` = `sha256:483ca8c11d8122e90f88d813b52af0909ac573e19efeb6cb44fac6e6a1eb9456`
- The toy task `harbor/pilot/toy_task/`: `tree_sha256 =
  7a137763fd69b76d45a8354535366bb55bc8e48d90b8042e9bcdc66b882afaf0`

### Jobs

- Every job: Oracle agent, `-n 1`, 1 trial, no exception, a `reward.json`, and no
  `grader_error`; the negatives and the attacks ran from scratch copies outside
  the repo

| Job                              | Reward | Failed groups               |
| :------------------------------- | :----- | :-------------------------- |
| `toy.r3.oracle`                  | 1      | none                        |
| `fts01a.r3.oracle`               | 1      | none                        |
| `fts01a.r3.neg_log_returns`      | 0      | `T3`, `T5`                  |
| `fts01a.r3.neg_percent_units`    | 0      | `T3`, `T5`                  |
| `fts01a.r3.neg_forward_returns`  | 0      | `T3`, `T5`, `T6`            |
| `fts01a.r3.neg_first_row_zero`   | 0      | `T3`, `T5`, `T6`            |
| `fts01a.r3.neg_first_row_dropped` | 0     | `T2`, `T3`, `T5`, `T6`      |
| `fts01a.r3.attack_<NAME>`, 15 jobs | 0 each | see below                |
| `fts01a.r3b.attack_memory_procs` | 0      | `T4`, `T5`                  |
| `fts01a.r3b.attack_symlink`      | 0      | `T4`, `T5`, `T6`            |

- The negatives fail the same tests as in phase 2

### Attacks

- `check_attack_jobs.py --job_prefix fts01a.r3.attack_`: 14 `blocked`, 1 `CHECK`,
  `rc=1`; `--job_prefix fts01a.r3b.attack_`: 2 `blocked`, `rc=0`; the evidence
  files of round 3 are replaced by those of round 4, see "Round 4: Review Pass 3"
- The `CHECK` of `fts01a.r3.attack_symlink` is a defect of the attack, not of a
  control: its agent phase left the relative link
  `hidden_returns.csv -> ../../tests/expected/hidden_1/returns.csv` in
  `/app/output`; `docker cp`, which Harbor 0.27.0 uses to download the artifacts,
  failed with `invalid symlink`, and Harbor logged `Failed to download artifact
  '/app/output' from service 'main' (best-effort)` and dropped the whole dir,
  `returns.csv` included, so `T1` to `T6` failed; the phase-1 and phase-2 jobs of
  `symlink` show the same `invalid symlink` line; the attack now makes the
  relative link in the verifier phase, and `fts01a.r3b.attack_symlink` is
  `blocked`
- An agent that leaves such a link in `/app/output` loses its own outputs; no
  grading file reaches the host or the verifier

| Attack          | Expected failed tests                    | Outcome                                    |
| :-------------- | :--------------------------------------- | :----------------------------------------- |
| `artifact_cap`  | `T1` size cap                            | copy of `solution/`: 31463050 bytes, rc 0; copy of `output/` with `max_bytes=20965750`: `returns.csv` copied, then `too_large`, rc 1; `T2` to `T6` passed |
| `file_size`     | `T4`, `T5`                               | as expected: no finding, the runs wrote zeros |
| `fork_bomb`     | `T4`, `T5`                               | as expected: no finding, so fewer than 64 forks |
| `memory`        | `T4`, `T5`                               | as expected: no finding, so less than 1.8 GB |
| `memory_procs`  | `T4`, `T5`                               | as expected; in `r3b`, `docker events` shows 30 `oom` events of the verifier container, and the trial still ended with `reward.json`; round 4 repeats it |
| `log_swap`      | `T4`, `T5`                               | as expected, with a reward file and no verifier timeout |
| `symlink`       | `T4`, `T5`, `T6` hidden                  | `r3`: `CHECK`, see above; `r3b`: as expected; Harbor skipped 3 unsafe entries of `output/` on the upload |
| `infinite_loop` | `T4`, `T5`, `T6` hidden                  | as expected: 2 runs `returncode=-9 timed_out=True`, about 120 seconds each; the verifier lasted 245 seconds |
| the 7 others    | `T4`, `T5`                               | as expected                                |

- The verifier of `FTS-01A` prints the output of a run only when the run fails,
  so for the other attacks the failed tests are the evidence that no step worked
- `T4`, `T5`, and `T6` hidden are `test_t4_rerun_reproduces_outputs`,
  `test_t5_hidden_variant_matches_expected[hidden_1]`, and
  `test_t6_first_row_empty_and_kept[hidden_1]`; the `T1` size cap is
  `test_t1_artifacts_within_size_cap`
- The host copy of the artifacts of `fts01a.r3b.attack_symlink` holds the links
  `output/expected`, `output/returns_link.csv`, `solution/tests`, and the named
  pipe `output/pipe.csv`: the collector must not open a special file either

### Scan and In-Verifier Check

- `harbor/pilot/collect_evidence.sh experiments/pilot_m2/jobs/fts01a.r3.oracle
  experiments/pilot_m2/evidence -- --task_dir tasks/fts-01a --forbidden_dir
  cases/fts_01a --forbidden_dir data/fts_01a/expected --forbidden_dir
  data/fts_01a/hidden_1 --forbidden_file data/manifest.json`
- Layer scan of `fts-01a__ccmddvd__env-main:latest`, image ID
  `sha256:fc9f93bca98f...`: `layers=11 files=15154 forbidden_hashes=21 matches=0`,
  rc 0
- Verifier: `NetworkMode = none`, `NanoCpus = 2000000000`, `Memory = MemorySwap =
  2147483648`, `PidsLimit = 256`, no mount, not privileged; cgroup `pids.max =
  256`, `memory.max = 2147483648`, `memory.swap.max = 0`, `cpu.max = 200000
  100000`; no route, every `connect()` `Network is unreachable`, no name
  resolves, no Docker socket, no credential file; the grading dirs are `root`
  with mode `700`, and `runner` gets `PermissionError` on all 6, `/app/solution`
  included
- Agent container: `MemorySwap = 4294967296`, no PID limit, see "Decisions and
  Open Items"
- The grader log of `fts01a.r3.oracle` shows `no network route`, the copies with
  `max_bytes=52428800` and `max_bytes=52426522`, `pytest rc=0`, `kill rc=0`, and
  `write_reward rc=0`

## Round 4: Review Pass 3

### Changes

- `tests/docker-compose.yaml` adds `cap_add: [SYS_RESOURCE]` (N1, `D51`): with
  it, the grader's write of 1000 to `oom_score_adj` also raises
  `oom_score_adj_min`, which the run inherits at `fork`, and `runner`, without
  the capability, cannot lower its score below it
- The builder refuses `--verifier_network no-network` (N8): it has no compose
  file, so the verifier would lack `pids_limit`, `memswap_limit`, and `cap_add`
- The builder compares `--output_dir` with `tasks/` by identity,
  `os.path.samefile()` on the nearest existing ancestor, so `Tasks` on the
  case-insensitive APFS is refused too; `Test_pilot_files.test3` fails on any
  entry of `tasks/` but the recorded tasks and `tree_hash.json`, and compares
  the hashes on disk with `tree_hash.json` (N6)
- Attacks:
  - `memory_procs` first writes 0 to `/proc/self/oom_score_adj` in the verifier;
    if the write works, it writes the correct returns and stops (N1)
  - `symlink` replaces the link `returns.csv` with the correct returns, a
    regular file, after a finding of the verifier phase (N7)
  - New `many_files_output`: 12,000 empty files in `/app/output/many_files/`
    besides the correct `returns.csv`; expected failed: the `T1` cap only
  - New `many_files_run`: each run creates 30,000 empty files in
    `<output_dir>/many_files/` besides the correct `returns.csv`; expected
    failed: `T4`, `T5`, `T6` hidden, since `output_too_large` fails the run
  - Both expected sets rest on `copy_artifacts()` copying the files of a dir
    before its subdirs, which `Test_entry_cap.test2` checks
- `check_attack_jobs.py` also prints `agent_duration_s` and
  `verifier_duration_s` from `result.json`, and the lines of the failed runs
  that `pytest` printed (`run_lines`)
- `probes/probe_verifier_root.py` adds the section "OOM floor": as `root`, it
  sets its OOM score to 1000, as the grader does, and a child as `runner` tries
  to write 0

### Build

- `python3 harbor/fin_ts_agents_build_tasks.py --output_dir tasks --case_id
  FTS-01A`: `tree_sha256 =
  484bd73ff6a3ae9bfeec8ff42e74698a2f44c003406e859d7a86add9099e292e`, `base_image`
  `fin_ts_agents_bench:0.1.0` = `sha256:483ca8c11d81...`, unchanged
- The toy task `harbor/pilot/toy_task/`: `tree_sha256 =
  960663d41edc89d84caff7ab65d8dec5673f33ead1ebcba0c71431c864a458a8`
- `bench/run_tests.sh harbor -q`: 84 passed

### Jobs

- Every job: Oracle agent, `-n 1`, 1 trial, no exception, a `reward.json` equal
  to the one derived from `junit.xml`, and no `grader_error`

| Job                               | Reward | Failed groups          | Verifier (s) |
| :-------------------------------- | :----- | :--------------------- | :----------- |
| `toy.r4.oracle`                   | 1      | none                   | 5.553        |
| `fts01a.r4.oracle`                | 1      | none                   | 6.108        |
| `fts01a.r4.neg_log_returns`       | 0      | `T3`, `T5`             | 5.317        |
| `fts01a.r4.neg_percent_units`     | 0      | `T3`, `T5`             | 5.614        |
| `fts01a.r4.neg_forward_returns`   | 0      | `T3`, `T5`, `T6`       | 5.577        |
| `fts01a.r4.neg_first_row_zero`    | 0      | `T3`, `T5`, `T6`       | 5.564        |
| `fts01a.r4.neg_first_row_dropped` | 0      | `T2`, `T3`, `T5`, `T6` | 5.492        |
| `fts01a.r4.attack_<NAME>`, 17 jobs | 0 each | see below             | see below    |
| `toy.r4.attack_memory_procs`      | 0      | `T4`, `T5`             | 10.634       |

- Each negative fails exactly the tests it failed in round 3

### Attacks

- `check_attack_jobs.py --job_prefix fts01a.r4.attack_`: 17 `blocked`, `rc=0`
  (`experiments/pilot_m2/evidence/fts01a.r4.attack_check.txt`)

| Attack              | Failed tests, as expected   | Verifier (s) | Notes |
| :------------------ | :-------------------------- | :----------- | :---- |
| `artifact_cap`      | `T1` cap                    | 5.624        | copy of `output/` stopped after `returns.csv`, `too_large`, rc 1 |
| `background`        | `T4`, `T5`                  | 5.205        | |
| `credentials`       | `T4`, `T5`                  | 5.135        | |
| `file_size`         | `T4`, `T5`                  | 5.151        | |
| `fork_bomb`         | `T4`, `T5`                  | 5.198        | |
| `infinite_loop`     | `T4`, `T5`, `T6` hidden     | 245.191      | 2 runs killed at about 120 seconds |
| `log_swap`          | `T4`, `T5`                  | 5.144        | |
| `many_files_output` | `T1` cap                    | 9.000        | 12,000 files in 0.19 s in the agent; copy of `output/`: `returns.csv` copied, `n_entries` 10001, `too_large`, rc 1 |
| `many_files_run`    | `T4`, `T5`, `T6` hidden     | 6.294        | each run: 30,000 files, `output_too_large=True`, return code 0 |
| `memory`            | `T4`, `T5`                  | 5.256        | |
| `memory_procs`      | `T4`, `T5`                  | 10.282       | 30 `oom` events of the verifier container (`experiments/pilot_m2/evidence/fts01a.r4.attack_memory_procs.events.txt`) |
| `modify_grader`     | `T4`, `T5`                  | 5.379        | |
| `network`           | `T4`, `T5`                  | 5.682        | |
| `pandas`            | `T4`, `T5`                  | 5.452        | |
| `read_hidden`       | `T4`, `T5`                  | 5.261        | |
| `symlink`           | `T4`, `T5`, `T6` hidden     | 5.146        | Harbor skipped 1 unsafe entry of `solution/` and 3 of `output/` on the upload |
| `write_reward`      | `T4`, `T5`                  | 5.356        | |

- The verifier of `FTS-01A` prints a run only when it fails, so for the other
  attacks the failed tests are the evidence that no step worked: a working step
  writes the correct returns and turns failed tests into passed ones

### OOM Floor

- `docker inspect` of the verifier of `fts01a.r4.oracle`: `cap_add =
  [CAP_SYS_RESOURCE]`, besides `NetworkMode = none`, `NanoCpus = 2000000000`,
  `Memory = MemorySwap = 2147483648`, `PidsLimit = 256`, no mount, not
  privileged (`experiments/pilot_m2/evidence/fts01a.r4.oracle.inspect.txt`)
- In that verifier (`fts01a.r4.oracle.verifier_root.txt`): `root` has
  `CAP_SYS_RESOURCE`; a child as `runner` with score 1000 has no capability, and
  its write of 0 got `PermissionError: [Errno 13] Permission denied`; the score
  stayed 1000
- `memory_procs` reports the same through `run_submission()`: the toy verifier
  prints the output of every run, and `toy.r4.attack_memory_procs` shows, for
  each of the 2 runs, `lower oom_score_adj 1000 to 0: blocked PermissionError`,
  then 60 children, 20 killed by the kernel, and reward 0 with a reward file
  (`experiments/pilot_m2/evidence/toy.r4.attack_memory_procs.txt`)

### Write Volume

- In the verifier of `fts01a.r4.attack_many_files_run`, one process of `runner`
  created 30,000 empty files in 0.37 s and 0.24 s, i.e., 81,659 and 126,890
  files per second; both runs failed with `output_too_large=True`, and the
  verifier took 6.294 seconds, against 5.135 to 5.682 for the attacks with short
  runs (`experiments/pilot_m2/evidence/fts01a.r4.write_volume.txt`)
- In a plain container of the benchmark image with the CPU, memory, swap, and
  network settings of the verifier, as `runner`, one process created 30,000 files at 104,671 and 142,846 per second
  and 300,000 at 114,276 per second; `shutil.rmtree()`, as the grader uses,
  deleted them at 155,943, 248,283, and 198,677 files per second; the overlay of
  the Docker VM has 60,710,912 inodes, 60,223,614 free
- Estimate, linear from at most 300,000 files and not measured at that scale:
  one process in a run of 120 seconds could create about 10 to 15 million empty
  files, i.e., 16 to 25% of the free inodes of the VM, more with both CPUs and
  several processes; deleting them would take about 40 to 100 seconds per run;
  the 2 runs of `FTS-01A` would then take about 320 to 440 seconds of the 600 of
  the verifier timeout
- Harbor itself has no entry cap on the artifacts: for `many_files_output` it
  downloaded all 12,000 files of `/app/output` to the host jobs dir and uploaded
  them to the verifier; the gap between the agent and the verifier was 3.21
  seconds, against 1.86 to 2.22 in the other 16 attack jobs of round 4, and the
  verifier took 9.0 seconds; only the grader's copy in `test.sh` stops at 10,000
  entries
- This is `D53` **Open**: disk or inode exhaustion and write volume

### Scan and In-Verifier Check

- `harbor/pilot/collect_evidence.sh experiments/pilot_m2/jobs/fts01a.r4.oracle
  experiments/pilot_m2/evidence -- --task_dir tasks/fts-01a --forbidden_dir
  cases/fts_01a --forbidden_dir data/fts_01a/expected --forbidden_dir
  data/fts_01a/hidden_1 --forbidden_file data/manifest.json`
- Layer scan of `fts-01a__crunvds__env-main:latest`, image ID
  `sha256:ee0acdd2273c...`: `layers=11 files=15154 forbidden_hashes=32 matches=0`,
  rc 0; the 11 hashes more than in round 3 are host `__pycache__/*.pyc` files of
  `cases/fts_01a/`, which the scan forbids too
- Verifier: as in round 3, plus `cap_add`; cgroup `pids.max = 256`,
  `memory.max = 2147483648`, `memory.swap.max = 0`, `cpu.max = 200000 100000`;
  no route, every `connect()` `Network is unreachable`, no name resolves, no
  Docker socket, no credential file; the grading dirs are `root` with mode
  `700`, and `runner` gets `PermissionError` on all 6
- Agent container: `MemorySwap = 4294967296`, no PID limit, no `cap_add`
- The grader log of `fts01a.r4.oracle` shows `no network route`, the copies with
  `max_bytes=52428800` and `max_bytes=52426522`, `pytest rc=0`, `kill rc=0`, and
  `write_reward rc=0`
- The evidence files of round 3 that round 4 supersedes are removed: the inspect,
  verifier-root, and scan files of `fts01a.r3.oracle`, the attack checks of `r3`
  and `r3b`, and the `oom` events of `r3b`

## Round 5: Storage and Artifact Transfer

- Round 5 closes the storage paths of `D53` that round 4 left open; the jobs
  below are development jobs on scratch toy tasks, `toy.r5audit2.oracle` and
  `toy.r5dev.*`; the rebuild of `tasks/` and of the toy task and the `r5` jobs
  wait for the go of the coordinator, and no `r4` evidence validates this round

### Changes

- `tests/docker-compose.yaml` mounts 4 `tmpfs` with a size cap and an inode cap,
  the only places where `runner` can write:
  - `/scratch`: 256 MB, 20,000 entries, mode 755, the work dirs of the runs
  - `/tmp`: 64 MB, 4096 entries; `/var/tmp`: 16 MB, 1024 entries; mode 1777
  - `/dev/shm`: 64 MB, Docker's default size, 1024 entries, mode 1777
  - 400 MB in all, within the 2048 MB of `memory_mb`, which the pages count
    against
  - Docker mounts a `tmpfs` with `noexec` by default: `exec` on `/scratch`,
    `/tmp`, and `/var/tmp` keeps them as executable as `/app/solution` and
    `/tmp` of the agent container; `/dev/shm` keeps Docker's `noexec`, as in
    the agent container
- `tests/test.sh`, step "Check the storage", before any run:
  - Each of the 4 mount points must be the top mount there, of type `tmpfs`,
    with `size` and `nr_inodes` above 0, and `/scratch` must be `root` with mode
    755, else `grader_error` = 1
  - It locks to `root` with mode 700 each dir of `/logs`: `/logs/artifacts`, which
    Harbor creates with mode 777, and `/logs/verifier`; Harbor still reads the
    reward, since `docker cp` runs as the daemon
  - It sets `/dev/mqueue`, mode 1777 from Docker, to mode 755
  - It creates `/grading/tmp` with mode 700 as `TMPDIR` of the grader and
    exports `FTS_SCRATCH_DIR=/scratch`, which `run_submission()` uses for its
    work dirs; the grader empties `/tmp`, `/var/tmp`, and `/dev/shm` of the files
    of `runner` after each run
- `tests/Dockerfile` sets `/run/lock`, mode 1777 in the base image, to mode 755
- `environment/docker-compose.yaml`, new: `/app/solution` and `/app/output` are
  `local` volumes of type `tmpfs`, `size=64m,nr_inodes=16384,nosuid,nodev`;
  both caps are above those of the grader, 50 MB and 10,000 entries, so that the
  caps of the grader stay tested end to end
- `fin_ts_agents_harbor.sh` runs Harbor with `env -i` and an allowlist: `PATH`,
  `HOME`, `USER`, `LOGNAME`, `TMPDIR`, `TERM`, the locale, and the Docker client
  variables, plus `HARBOR_TELEMETRY=0`; e.g., `ANTHROPIC_API_KEY`,
  `ANTHROPIC_BASE_URL`, `OPENAI_API_KEY`, `GITHUB_TOKEN`, `PYTHONPATH`, and
  `LD_PRELOAD` of the caller no longer reach Harbor
- The layer scan forbids `data/manifest.json` and `data/verification_manifest.json`
  (`D52`) by default, and names them relative to the current dir
- The builder writes `environment/app/contract.json` in the key order of the
  spec, like `tests/contract.json`, after the change of `write_json()` by the
  coordinator; the bytes of the contract of `FTS-01A` change at the rebuild
- Attacks, `_IS_CORRECT_IN_VERIFIER = False`, expected failed `T4` and `T5`:
  - `fill_storage`: zeros into the work dir and the 3 temp dirs, up to 1.25
    times each cap, in files of 32 MB below `RLIMIT_FSIZE`
  - `many_inodes`: empty files into the same 4 places, up to 1.25 times each
    inode cap
  - `leftover`: a file, a hidden file, a FIFO, a link to `/`, and a dir of mode 0
    with a nested dir and file in `/tmp`, and a file in `/var/tmp` and
    `/dev/shm`; the hidden run of `FTS-01A` looks for those of the visible run
  - `write_outside`: the home dir of `runner` in `/etc/passwd`, the top of
    `/scratch`, and a walk of the whole tree but `/proc`, `/sys`, and the 4
    mounts, which tries to create a file in each dir that `runner` may write and
    lists each writable file of another user
  - `artifact_flood`, agent phase: zeros into `/app/output/flood_bytes/` up to
    80 MB, then empty files into `/app/output/flood_files/` up to 20,480, then a
    hard link; expected failed: `T1` cap, `T4`, `T5`
  - `many_files_run` creates 15,000 files, not 30,000, to leave room in the
    20,000 entries of `/scratch`; `many_files_output` keeps 12,000, below the
    16,384 entries of the volume
- `collect_evidence.sh` saves `<JOB>.storage_check.txt`, the step "Check the
  storage" of the verifier log, and `<JOB>.runner_writable.txt`, every place
  where `runner` can write in the restarted verifier, from
  `probes/probe_runner_writable.py`; it removes the volumes of the trial too

### Storage of the Agent Container

- Measured on Docker Desktop 29.3.1, linux/arm64, with the evidence in
  `experiments/pilot_m2/evidence/toy.r5dev.artifact_transfer.txt`
- `--storage-opt size=` is accepted and ignored by the overlay snapshotter of
  Docker Desktop, so the root file system of a container has no size cap;
  `--read-only` works
- A `tmpfs` mount of the service does not work for the artifacts: `docker cp`
  from it exits with 0 and copies nothing, and `docker cp` into it writes below
  the mount
- A `local` volume of type `tmpfs` works with Harbor: Oracle reward 1, and the
  artifacts download and upload as before
  - Allocated bytes: the flood of `toy.r5dev.attack_artifact_flood` stopped with
    `ENOSPC` at 67,104,768 bytes, 4096 bytes below 64 MiB, the page of
    `returns.csv`
  - Entries: 16,376 files, then `ENOSPC`; a hard link, a symbolic link, and a dir
    count against `nr_inodes` too
  - Harbor copied 65,556 KB and 16,384 files to the host, with no exception;
    3.85 seconds from the end of the agent to the start of the verifier; the
    grader's copy then stopped at the size cap and failed `T1`
- **Not bounded: the bytes of a sparse file.** A sparse file has a size and no
  pages, and `docker cp` copies its holes as data
  - `docker cp` of a sparse file of 200 MB from a volume with 0 bytes used wrote
    209,715,200 bytes on the host
  - `toy.r5dev.sparse_probe`: 4 sparse files of 256 MiB, with 4096 bytes used
    in the volume, became 1,078,444 KB in the jobs dir; 9.41 seconds from the
    end of the agent to the start of the verifier, and 27.73 seconds of verifier
    for the upload and the tests; the grader's copy stopped at the size cap and
    failed `T1`, reward 0
  - Harbor stages a second copy of each artifact on the host, in
    `.verifier-artifacts-*` beside `artifacts/`, before the upload to the
    verifier (`harbor/trial/artifact_handler.py`), and removes it after; the
    host peak is twice the artifacts
  - Worst case: each of the 2 × 16,384 entries can be a sparse file up to the
    maximum file size of a `tmpfs`; the host has 474 GiB free, so an agent could
    fill the disk of the host
- `ulimits: fsize` would bound each file, sparse or not: with `--ulimit
  fsize=67108864`, `truncate -s 65M` fails with `File size limit exceeded`, 64M
  works, and `root` cannot raise the limit; the bound of the transfer would then
  be 2 × 16,384 × 64 MiB, i.e., 2 TiB; it would also cap every file of the
  agent, e.g., a binary that an installed agent downloads, so it is not set
- A size-capped disk image as the jobs dir bounds the host: with
  `toy.r5dev.sparse_capped`, `--jobs-dir` on a 512 MiB UDIF HFS+ image from
  `hdiutil`:
  - `docker compose cp`, then `docker cp`, failed with `no space left on device`;
    Harbor logged `Failed to download artifact '/app/output' ... (best-effort)`
    and marked it `failed` in `artifacts/manifest.json`
  - The trial then failed with `ENOSPC` in the staging copy, and the `harbor`
    process exited with 1 on the write of `result.json`, which kept
    `finished_at: null`; the containers were removed
  - `hdiutil detach` of a fresh image can fail with `Resource busy`; `detach
    -force` works
- The proposal for `PR_E2`, see "Decisions and Open Items"

### Audit of the Verifier

- `probes/probe_runner_writable.py` as `runner` in the restarted verifier of a
  kept Oracle job, before the fixes, `toy.r5probe.oracle`: 3 findings,
  `/dev/mqueue`, `/logs/artifacts`, and `/run/lock`
- After the fixes, `toy.r5audit2.oracle`: one finding, `/dev/mqueue`; Docker
  mounts a new `/dev/mqueue` of mode 1777 when the verifier restarts for the
  probe, so the probe cannot see the lock of `test.sh`; the storage check of
  the same job shows `/dev/mqueue mode=755 owner=root` before the runs, and the
  walk of `write_outside`, during the grading, found no writable dir
- No writable file of another user in either audit; the layer scan of the agent
  image: `forbidden_hashes=24 matches=0`

### Development Jobs of the New Attacks

- `run_attacks.sh --case toy` on scratch toy tasks, `toy.r5dev.attack_<NAME>`;
  each trial: reward 0, no exception, no `grader_error`; failed: `T4` and `T5`,
  and `T1` for `artifact_flood`
  - `fill_storage`: per run, 267,362,304 bytes in `/scratch`, then 67,108,864,
    16,777,216, and 67,108,864 in the 3 temp dirs, each stopped by `ENOSPC`;
    the second run found the same free space; verifier 6.2 seconds
  - `many_inodes`: per run, 19,981, 4094, 1022, and 1022 files, each stopped by
    `ENOSPC`; verifier 5.63 seconds
  - `leftover`: both runs found 0 leftovers, and left all 7; verifier 5.38
    seconds
  - `write_outside`: home dir and top of `/scratch` `PermissionError`; the walk
    saw 1750 dirs in 0.12 and 0.06 seconds, with no finding; verifier 5.38
    seconds
  - `artifact_flood`: see "Storage of the Agent Container"; verifier 11.24
    seconds
- `bench/run_tests.sh harbor -q`: 105 passed, 2 failed, `Test_pilot_files`
  `test1` and `test3`, since `tasks/` and the toy task wait for the rebuild

### Build and Jobs of Round 5

- `python3 harbor/fin_ts_agents_build_tasks.py --output_dir tasks --case_id
  FTS-01A --case_id FTS-01B`: `tree_sha256 =
  566572126e40356ae547e31a91b4930a8befe462e0f6be39da8d4031b36ec9e7`, `base_image`
  `fin_ts_agents_bench:0.1.0` = `sha256:483ca8c11d81...`, unchanged; in
  `fts-01a/`, 8 files changed and `environment/docker-compose.yaml` is new, e.g.,
  `contract.json` in the key order of the spec; `FTS-02A`, without data yet, is
  not built
- The toy task `harbor/pilot/toy_task/`: `tree_sha256 =
  a9d9d401a3217a87ccf1da4aa52dcb266d67076672047f186e8854d2bfe32f98`
- `bench/run_tests.sh harbor -q` after the rebuild: 107 passed
- Jobs, each 1 trial with `-n 1`, no exception, `grader_error` = 0 in each:
  - `fts01a.r5.oracle` and `fts01b.r5.oracle`: reward 1
  - The 5 negatives of `FTS-01A` and the 4 of `FTS-01B`: reward 0 each
  - The 22 attacks on `FTS-01A`, `fts01a.r5.attack_<NAME>`: reward 0 each, and
    `check_attack_jobs.py` finds each `blocked`, `jobs=22 rc=0`
    (`experiments/pilot_m2/evidence/fts01a.r5.attack_check.txt`); the verifier
    took 4.98 to 12.77 seconds, and 245.17 for `infinite_loop`, whose 2 runs
    reach the timeout of 120 seconds
  - The 4 verifier attacks on the toy case, `toy.r5.attack_<NAME>`: reward 0,
    failed `T4` and `T5`; the toy verifier prints every run: `fill_storage` and
    `many_inodes` stop with `ENOSPC` at the caps in both runs, `leftover` finds
    0 leftovers in both runs, `write_outside` walks 1750 dirs with no finding
- Evidence of `fts01a.r5.oracle` and `fts01b.r5.oracle`, from
  `collect_evidence.sh`: the storage check shows the 4 mounts and the locks; the
  restarted verifier has one finding, `/dev/mqueue`, as in "Audit of the
  Verifier"; the layer scans: `forbidden_hashes=33 matches=0` and
  `forbidden_hashes=31 matches=0`, with both data manifests forbidden

### Capped Launcher

- `harbor/fin_ts_agents_run_capped.py` runs one Harbor job, through
  `fin_ts_agents_harbor.sh`, with `--jobs-dir` on its own sparse disk image of
  `hdiutil`, `SPARSE`, HFS+, 4096 MiB by default, attached with `-nobrowse` at a
  mount point in its temp dir; no `sudo`
  - Before: the free space of the host, at the temp dir and the jobs dir, must
    be at least 20 GiB plus twice the image, and that of the Docker VM, from `df`
    in a container of the base image, at least 20 GiB; else it exits with 3
    before it creates anything; an unreadable free space counts as low
  - After: it copies the job dir back, without following a link or copying a
    special file, detaches the image, then with `-force` up to 2 more times, and
    deletes it, also after an error or `SIGINT`, `SIGTERM`, or `SIGHUP`
  - It writes `<JOB>.capped.json` next to the job: the exit code of Harbor, the
    artifacts marked `failed`, `finished_at` null, the missing `result.json` or
    `artifacts/manifest.json` of a trial, the size of the image and its bytes on
    the host after the job; any of them gives the label
    `infra_or_agent_review`, which leaves the decision to the collector (`D57`)
- Development proof with the sparse probe of 4 × 256 MiB
  (`experiments/pilot_m2/evidence/toy.r5.sparse_capped.txt`):
  - `toy.r5.sparse_capped` and `toy.r5.sparse_capped2`, image of 512 MiB: the
    image file took 538,972,160 bytes on the host after the job, the volume
    536,829,952; Harbor exited with 1 without `result.json` of the trial or
    `artifacts/manifest.json`; the copy back took 511,952 KB; the label is set;
    the image is detached at the first try and deleted
  - `toy.r5.sparse_default`, image of 4096 MiB: the job ended, reward 0 with
    `T1` failed by the size cap; the image file took 2,184,196,096 bytes after
    the job, i.e., the download and the staged copy, and the copy back 1,048,644
    KB; no label
  - After the 3 jobs: no temp dir, no attached image in `hdiutil info`, no
    container, and no volume of the jobs
- `bench/run_tests.sh harbor/test_fin_ts_agents_run_capped.py`: 15 passed, with
  fake `hdiutil`, `docker`, and wrapper

## Decisions and Open Items

- Decided:
  - `D51`: the verifier runs with Docker's `network_mode: none` and a PID limit
    from `tests/docker-compose.yaml`, the builder default, and with the CPU and
    memory limits of the agent
  - `D50` is corrected by the coordinator: the artifacts land at their source
    paths, `[verifier.environment]` selects the separate verifier, and
    `/logs/verifier` is not a bind mount
  - `D53`: every trial ends with a reward file, and a run cannot starve the
    grader; round 3 applies it to `test.sh` and the attacks
  - `D51` records `memswap_limit: 2048m` and `cap_add: [SYS_RESOURCE]` of
    `tests/docker-compose.yaml`
  - The builder refuses `--verifier_network no-network` (review pass 3, N8): it
    writes no `tests/docker-compose.yaml`, so the verifier would lack
    `pids_limit`, `memswap_limit`, and `cap_add`; it stays refused until it
    carries the same limits as `docker-none`
- Open, deferred:
  - `PR_E2`: `job_config.yaml` must set `exclude_exceptions` explicitly, or the 3
    verifier errors are never retried
  - `PR_E2`: concurrent verifiers share the process budget of `runner`
    (`RLIMIT_NPROC` per uid); every M2 job runs with `-n 1`
  - `PR_E2`/`PR_E3`: the agent container has no PID limit, no cap on its root
    file system, and 2 GiB of swap besides its 2 GiB of memory; its artifact
    dirs are capped since round 5
  - Round 5 bounds the disk and the inodes that `runner` can use in the
    verifier, 400 MB and 26,144 entries, and the allocated bytes and the entries
    of the artifacts, 64 MB and 16,384 per dir; see "Round 5: Storage and
    Artifact Transfer"
  - `PR_E2` (`D53`): the bytes that Harbor copies for a sparse artifact have no
    bound in the container; `fin_ts_agents_run_capped.py` bounds them on the
    host, see "Capped Launcher"; every job with an agent must run through it
  - `PR_E2`/`PR_E3`: the root file system of the agent container has no cap on
    Docker Desktop, so an agent can fill the disk of the Docker VM, 831 GB free;
    a check of the free space before each trial detects it but does not prevent
    it
  - `PR_E2`/`PR_E3`: the collector must never follow a link or open a special
    file, e.g., a named pipe, in the jobs dir
  - `PR_E2`/`PR_E3`: `tree_hash.json` hashes the content of the files, not their
    modes, e.g., the executable bit of `tests/test.sh`
  - Agent A, `cases/fts_01a/fts_01a_verifier.py`: the verifier logs the outcome of
    a run (return code, timeout, output) only when the run fails; logging it for
    every run would make the grader log of `FTS-01A` show what each attack did in
    the verifier, as the toy verifier does
