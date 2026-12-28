# Devops

- Docker build, Docker Compose deployment, and container run scripts for the
  `noesis_platform` image
- Most files are symlinks to `helpers_root/devops/`; the Noesis-specific ones are
  listed below

## Run the order API, gateway, and PostgreSQL

Use Docker with Compose v2 or later. From the repository root, initialize the
helpers submodule and enter the Compose directory:

```bash
git submodule update --init helpers_root
cd research/Noesis/devops/compose
```

On first setup, create a private configuration file in this directory. Keep it
for subsequent starts so the database password and client credentials persist.

```bash
(set -C; umask 077; for key in POSTGRES_PASSWORD NOESIS_BUYER_1_KEY NOESIS_OPERATOR_KEY; do
  printf '%s=%s\n' "$key" "$(openssl rand -hex 32)"
done > .env)
docker compose -f docker-compose.noesis.yml up -d --build --wait
```

Open the market page at `http://localhost:8000` and sign in with
`NOESIS_BUYER_1_KEY` (to post bids) or `NOESIS_OPERATOR_KEY` (to post asks) from
`.env`. The auction runs every 10 seconds by default and displays persisted
rounds and PENDING contracts. Set `NOESIS_AUCTION_INTERVAL_SECONDS` in
`.env` before starting the service to change the interval.

- To serve a cleared contract, retrieve its id from the buyer's market page.
  Send a request to the gateway at port 8001, using the same buyer key and id:

  ```bash
  curl -fsS http://localhost:8001/v1/chat/completions \
    -H "Authorization: Bearer ${NOESIS_BUYER_1_KEY}" \
    -H "X-Noesis-Contract: ${CONTRACT_ID}" \
    -H "Content-Type: application/json" \
    -d '{"model":"meta-llama/llama-3.3-70b-instruct","messages":[{"role":"user","content":"What is 17 * 23?"}]}'
  ```

- Set `NOESIS_BUYER_1_KEY` from the private configuration and `CONTRACT_ID`
  from the market page before running the command. The first valid request
  activates the contract; each admitted request consumes one task.

## Student buyers

From a private operator shell with the Compose credentials loaded, issue one
key per student. Use an opaque participant ID and a new file for each key.

```bash
(set -C; umask 077
curl -fsS http://127.0.0.1:8001/admin/buyers \
  -H "Authorization: Bearer ${NOESIS_OPERATOR_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"account_id":"student_01"}' > student_01.json)
```

Keep the response outside the repository and transfer only the buyer key
privately. The database stores its hash. Reusing an account ID returns HTTP
409 and preserves the original key. The operator credential stays with the
operator.

Students sign in at the order page with their key, submit a bid, then select
the matching bid under **Contracts**. Install the Python `openai` package,
set `NOESIS_BUYER_KEY` privately and run the generated example. For a remote
pilot, set `NOESIS_GATEWAY_URL` to the trusted HTTPS gateway base ending in
`/v1` before starting Compose. The example disables automatic retries because
each admission uses one task. A failed provider response also uses a task.

With `NOESIS_QOS_MODE=off`, the last recorded outcome closes a fully consumed
auction contract. An outstanding request keeps it active. With monitoring
enabled, the checker controls closure and records its own verdict.

## Pilot limits

The gateway enforces request and spend limits shared by all its workers and
kept across restarts. Scripted runs have defaults. With
`NOESIS_GATEWAY_FACTORY=build_default_app` the gateway refuses to start until
the private `.env` sets all five:

| Variable | Limits |
| :-- | :-- |
| `NOESIS_SPEND_CAP_USD` | Total provider spend |
| `NOESIS_PILOT_MAX_REQUESTS` | Total requests, canaries included |
| `NOESIS_PILOT_BUYER_CAP_USD` | Spend per buyer |
| `NOESIS_PILOT_BUYER_MAX_REQUESTS` | Requests per buyer |
| `NOESIS_PILOT_CALL_CAP_USD` | Amount held for each call until its charge is known |

- The first start stores the limits. A later start with different values fails;
  use a fresh Compose project for a new pilot
- A call whose charge is never reported keeps its full hold. Compare it with the
  OpenRouter activity page; do not edit the ledger
- A call OpenRouter refuses before reaching a provider costs $0 and releases its
  hold. It still uses one request from the limits
- The per-call cap also limits which providers OpenRouter may use. If every call
  fails with no eligible provider, the cap is below their list price
- The calibration CLI does not use these limits

Sign in to the market page as the operator and open **Operations**, or read the
same data directly:

```bash
curl -fsS http://localhost:8001/admin/pilot \
  -H "Authorization: Bearer ${NOESIS_OPERATOR_KEY}"
```

## Automatic OpenRouter supply

The order service defaults to manual offers. For automatic supply, set
`NOESIS_GATEWAY_FACTORY=build_default_app` and `NOESIS_SUPPLY_MODE=openrouter`
in the private Compose environment. The gateway needs its own OpenRouter key.
The order service reads public quotes for the same model without that key.
Monitoring can stay off.

The worker fetches a catalog at startup and every 30 seconds by default.
`NOESIS_SUPPLY_REFRESH_SECONDS` changes this interval. Each configured, priced
endpoint gets a standing offer of up to 60 tasks. The lot size is a pilot
assumption. Prices use the existing 1,000 prompt and 256 completion token
allowances. A refresh preserves partial allocations and replaces changed
prices only for the remaining quantity. Exhausted lots can renew on the next
refresh. A missing endpoint withdraws its managed offer immediately. Failed
refreshes leave offers valid for at most three intervals after the last success.
Manual offers stay independent. Use the operator market page to inspect supply
before submitting a bid. The scripted simulator has its own supply configuration.

## Contract QoS

- The gateway can run the existing prober and checker on activated contracts
- The default mode is `NOESIS_QOS_MODE=off`
- For an offline scripted demonstration, use a fresh Compose project and set
  `NOESIS_QOS_MODE=demo` with the default fake gateway factory
  - Generate and retain `NOESIS_CANARY_SCHEDULE_SECRET` in the private `.env`
  - The service installs the explicitly scripted `demo-v1` canary bank
  - Submit a Groq ask and a bid for at least 20 tasks, then serve the contract
  - Default contract windows run up to 300 seconds; the checker writes the
    verdict once sufficient evidence is collected or the deadline is reached
- For live monitoring, set `NOESIS_QOS_MODE=live` with
  `NOESIS_GATEWAY_FACTORY=build_default_app` after reviewed paid calibration
  has activated at least 150 canaries from one completed run for the model
  - The default bank is `v1`; configure `NOESIS_QOS_BANK_VERSION` if needed
  - Live mode incurs provider costs for scheduled canaries
  - Do not enable live mode until the calibration and spend budget are approved
  - The image includes the candidate bank and calibration CLI. With monitoring
    off, run the calibration CLI in the gateway container against its shared
    database; use `--report /tmp/calibration.md` and copy the report out
  - See `docs/09-onboarding.md` Sec. 6 for the dry-run command. Paid execution
    requires separate approval and the CLI's explicit `--execute` flag
- Set `NOESIS_QOS_POLL_INTERVAL_SECONDS` to change the worker's default 1-second
  polling delay
- `NOESIS_QOS_MAX_CONCURRENT_PROBES` controls the concurrent provider calls
  and maximum slots per scheduled pass (default 32, range 1–32). The checker
  evaluates other ready contracts between batches.
- Do not run the standalone probe CLI concurrently with the embedded worker
- The market page displays measured reliability, canary accuracy, sample counts,
  bank version and final verdict. Scripted demo verdicts are explicitly labeled

Open the order API at `http://localhost:8000/docs` and the gateway at
`http://localhost:8001/docs`. Buyers submit bids and the operator submits asks
for seeded sellers. Both processes use the same database. The gateway initializes
its schema before the order API starts. The default demo gateway uses scripted
Groq and Together providers. For live requests, set `NOESIS_GATEWAY_FACTORY=build_default_app`
and `OPENROUTER_API_KEY` in the Compose environment and run the same up command.

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8001/health
docker compose -f docker-compose.noesis.yml ps
docker compose -f docker-compose.noesis.yml down
```

The named volume retains orders across stops and starts. On a single Linux
server, check out the same revision, generate credentials there, and run the
same commands. Both HTTP ports bind to loopback. To access them remotely, use
`ssh -L 8000:localhost:8000 -L 8001:localhost:8001 user@server`.
Set `NOESIS_API_PORT` and `NOESIS_GATEWAY_PORT` to choose other host ports.

## Structure of the Dir

| Dir             | Description                                                      |
| :-------------- | :--------------------------------------------------------------- |
| `compose/`      | Standalone three-service stack and legacy platform override |
| `docker_build/` | Dockerfiles and install scripts; `pyproject.toml` and `poetry.lock` are local |
| `docker_run/`   | Container entrypoint and run scripts                             |

## Description of Files

| File                                     | Description                                                   |
| :--------------------------------------- | :------------------------------------------------------------ |
| `compose/docker-compose.noesis.yml`      | Runs the order API, inference gateway, and PostgreSQL |
| `compose/docker-compose.noesis.legacy.yml` | Platform override used by the existing image-based launcher |
| `docker_build/pyproject.toml`            | Python dependencies of the image (`poetry`)                   |
| `docker_build/poetry.lock`               | Locked dependency versions                                    |
| `docker_run/run_docker_noesis.sh`        | Start `noesis_api` and its Postgres, tail logs, stop on `Ctrl-C` |

## Description of Executables

- Run the dockerized API with a given image version (default `1.0.0`):

  ```bash
  > devops/docker_run/run_docker_noesis.sh 1.0.0
  ```

## Automated buyer simulator (T4.1)

Run against a dedicated, fresh demo database with `NOESIS_QOS_MODE=demo`, a
private `NOESIS_CANARY_SCHEDULE_SECRET`, and the default fake gateway factory.
The optional simulator service does not start during the ordinary Compose up.

```bash
cd research/Noesis/devops/compose
docker compose -f docker-compose.noesis.yml up -d --build --wait
docker compose -f docker-compose.noesis.yml --profile simulator run --rm noesis_simulator
```

The example runs for up to ten minutes with a scripted Groq seller, recurring
bids, ordinary prompts, and a three-second slowdown injected at minute three
and cleared at minute six. The simulator prints counts of submitted orders,
discovered contracts, attempted calls, successful responses and failures. Contract
verdicts and reputation are stored by the existing gateway and auction services.
The attempt budget is for buyer requests only; scheduled canaries are separate.

For custom runs, copy `buyer_simulator.demo.yaml`, set buyer profiles to existing
seeded accounts, and provide their key environment variables. The default seed
has one buyer; additional accounts can be configured in a custom seed file
when starting the gateway. Use the client module from a Python environment
with the OpenAI SDK installed:

```bash
python -m research.Noesis.noesis_platform.buyer_simulator \
    --config research/Noesis/devops/compose/buyer_simulator.demo.yaml
```

The simulator serves contracts from its own bids and manages configured standing
asks only when a seller has none. It clears its scheduled faults when it exits
normally or on a handled exception. After an ungraceful process kill, verify
and clear any remaining faults through the operator API before restarting.
For live-provider runs, use reviewed calibration, actual provider terms, a
separately approved request/spend budget, and a dedicated staging instance.
