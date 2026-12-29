# Prober

- Coordinates the checker and gateway to send server-owned canary traffic
- Builds secret deterministic schedules, claims due slots in PostgreSQL, routes
  probes through the contracted seller, grades responses, and persists evidence
- Does not expose canary IDs or probe metadata in the provider request

## Structure of the Dir

| Dir     | Description                                      |
| :------ | :----------------------------------------------- |
| `test/` | Unit and PostgreSQL-backed integration tests     |

## Description of Files

| File                | Description                                      |
| :------------------ | :----------------------------------------------- |
| `prober_cli.py`     | Safe calibration and scheduled-worker commands  |
| `prober_runtime.py` | One non-blocking scheduled-probe execution pass |
| `prober_worker.py`  | Repeated passes with retry and graceful shutdown |

## Description of Architecture

- `prober/` is a thin coordination layer
- It imports scheduling, grading, models, and persistence from `checker/`
- It imports routing, providers, faults, and request logging from `gateway/`
- Provider requests contain ordinary user messages; canary metadata is added
  only when Noesis writes its internal request row

## Commands

- For an end-to-end walkthrough with expected output and clear boundaries
  between fake-provider, PostgreSQL, and live execution, see
  `../docs/run_model_qos_demo.how_to_guide.md`.

- Validate a calibration plan without spending money or writing to PostgreSQL:

  ```bash
  > research/Noesis/prober/prober_cli.py calibrate \
      --healthy groq=meta-llama/llama-3.3-70b-instruct \
      --healthy together=meta-llama/llama-3.3-70b-instruct \
      --weak deepinfra=meta-llama/llama-3.1-8b-instruct
  ```

- After reviewing the printed call count, add `--execute` to make paid calls.
  The command persists every observation, activates the bank only if at least
  150 canaries survive, and writes `docs/findings/calibration.md`.
- Run one combined probe/checker cycle with `probe --once`, or omit `--once` for
  a worker that polls once per second until `SIGINT` or `SIGTERM`.
- Run `research/Noesis/scripts/demo_contract_monitoring.py` to see the complete
  probe-to-verdict flow without credentials, network access, or PostgreSQL.
- Live modes require `OPENROUTER_API_KEY`, `NOESIS_DATABASE_URL`, and
  `NOESIS_CANARY_SCHEDULE_SECRET` in `.env` or the process environment.

## Failure Behavior

- A provider timeout or upstream error is persisted as seller evidence.
- A gateway/configuration error is recorded but is not blamed on the seller.
- An internal probe failure becomes `FAILED_INTERNAL`; later probes continue.
- After a crash, the gateway worker also marks probes left unfinished as
  `FAILED_INTERNAL`, with the error `Abandoned`. It does so 60 seconds after
  their call timeout, so the contract can close with the remaining evidence.
- Each cycle runs due probes before evaluating ready contract windows.
- `INSUFFICIENT` and checker-unhealthy verdicts persist but do not reach the
  market-facing sink.
- A sink failure does not roll back the finalized contract; it is reported as an
  operational error and later contracts continue.
- A database-level cycle failure is logged and retried by the worker.
- PostgreSQL's unique `(contract_id, probe_slot)` constraint prevents two
  workers from executing the same scheduled slot.

- Set `NOESIS_QOS_MAX_CONCURRENT_PROBES` or pass `probe --max-concurrent-probes 32`
  to bound the asynchronous provider calls (one scheduled batch per worker pass).
  In the gateway, a buyer call waits up to 5 seconds for its contract's queued
  probes to start.
  `probe --once` drains due slots in bounded waves before evaluating windows.
