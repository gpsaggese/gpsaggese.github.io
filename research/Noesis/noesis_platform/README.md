# Noesis Platform

- `NoesisPlatform`: a thin `fastapi` HTTP surface over the market and the legacy
  proxy, with an optional Postgres backend
- `main.py` builds the module-level `app` that `uvicorn` serves
- Imports `market/`, `gateway/passthrough_proxy.py`, and `gateway/gateway_routing.py`
- Only `gateway/gateway_app.py` imports it back, to mount `market_page.py`,
  `market_view.py`, and `order_api.py`
- Architecture: `docs/02-design.architecture.md`

## Structure of the Dir

| Dir     | Description                            |
| :------ | :------------------------------------- |
| `market_page/` | HTML, CSS, and JavaScript of the market web page |
| `test/` | Unit tests, one `test_*.py` per module |

## Description of Files

| File               | Description                                                              | Cluster  |
| :----------------- | :----------------------------------------------------------------------- | :------- |
| `main.py`          | `uvicorn` entry point; picks the memory or Postgres backend              | Entry    |
| `market_page.py`   | Serves the web page in `market_page/` at `/` of the order API            | HTTP     |
| `market_view.py`   | `GET /market`: the bids, asks, rounds, and contracts the caller may see; mounted by `gateway/gateway_app.py` | HTTP     |
| `order_api.py`     | `POST /bids` and `POST /asks` on the gateway database; mounted by `gateway/gateway_app.py` | HTTP     |
| `platform_api.py`  | `create_app()`: HTTP endpoints delegating rounds to the market runner     | HTTP     |
| `postgres_store.py` | Postgres implementations of `OrderBookStore`, `ContractStore`, `RequestLogStore` | Database |
| `supply_feed.py`   | Reads `common/seed.yaml`, fetches the OpenRouter endpoint catalog, and queues asks via `market/supply_adapter.py` | Supply   |

## Description of Executables

| Command | Description |
| :------ | :---------- |
| `uvicorn research.Noesis.noesis_platform.main:app --host 0.0.0.0 --port 8000` | Serve the API in-process, no Docker |
| `devops/docker_run/run_docker_noesis.sh [VERSION]` | Run the API plus a Postgres sidecar via Docker Compose |

- Environment: `NOESIS_DB_BACKEND` (`memory` default, or `postgres`),
  `NOESIS_API_KEYS="key1:acct_1,key2:acct_2"` for `X-API-Key` auth,
  `NOESIS_FREE_CREDIT` (free credit per account, default `1.0`), and the
  `POSTGRES_*` connection variables

## Description of Architecture

- `main.py` selects the backend once, at import time; every other module is unaware
  of it
- `postgres_store.py` is imported only inside the `postgres` branch of `main.py`, so
  the default path needs no `psycopg2`

- `platform_api.py` calls `market.round_runner.run_round()` and converts plain
  market summaries into the existing HTTP response models
- `PostgresContractStore` implements `market.round_runner.ContractStore` and
  returns `RoundSummary` dataclasses; it does not import `platform_api.py`
