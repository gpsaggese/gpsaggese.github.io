"""
Shared helpers for the Noesis MVP tests that need Postgres.

Tests connect to `NOESIS_TEST_DATABASE_URL` (default: the local test DB on
port 5433) and skip cleanly when it isn't reachable, so they never fail on a
machine or CI runner without a database. See `docs/09-onboarding.md` for starting
the test DB.

Import as:

import research.Noesis.common.test.noesis_test_utils as rnctnteut
"""

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import tempfile
from typing import Any, Awaitable, Callable, List, Mapping, Sequence

import psycopg
import psycopg_pool

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_db as rnonodb
import research.Noesis.common.noesis_seed as rnonosee
import research.Noesis.common.noesis_settings as rnonoset

_LOG = logging.getLogger(__name__)

TEST_DB_URL = os.environ.get(
    "NOESIS_TEST_DATABASE_URL",
    "postgresql://noesis:noesis@localhost:5433/noesis_test",
)

BUYER_KEY = "test-buyer-key"
OPERATOR_KEY = "test-operator-key"
SEED_ENV = {"NOESIS_BUYER_1_KEY": BUYER_KEY, "NOESIS_OPERATOR_KEY": OPERATOR_KEY}


# #############################################################################
# Database
# #############################################################################


def private_bank_fixture(
    test: hunitest.TestCase, records: Sequence[Mapping[str, object]]
) -> str:
    """Build a temporary checksummed bank using only synthetic test data."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    data = "".join(json.dumps(row) + "\n" for row in records).encode()
    with open(os.path.join(directory.name, "bank.jsonl"), "wb") as stream:
        stream.write(data)
    with open(
        os.path.join(directory.name, "SHA256SUMS"), "w", encoding="ascii"
    ) as stream:
        stream.write(hashlib.sha256(data).hexdigest() + "  bank.jsonl\n")
    return directory.name


def get_test_settings(**overrides: Any) -> rnonoset.Settings:
    """
    Return default settings pointing at the test DB, ignoring any `.env`.
    """
    settings = rnonoset.load_settings(
        environ={"NOESIS_DATABASE_URL": TEST_DB_URL},
        dotenv_path="/nonexistent/.env",
    )
    settings = dataclasses.replace(settings, **overrides)
    return settings


def run_with_clean_db(
    self_: hunitest.TestCase,
    body: Callable[[psycopg_pool.AsyncConnectionPool], Awaitable[Any]],
) -> Any:
    """
    Connect, apply migrations, empty every MVP table, and run `body(pool)`.

    Skips the calling test if the test DB isn't reachable.

    :param self_: the calling test case (used to skip)
    :param body: async function receiving the open pool
    :return: whatever `body` returns
    """

    async def _go() -> Any:
        # A missing test DB is an environment condition, not a test failure.
        try:
            pool = await rnonodb.connect(TEST_DB_URL, max_size=2)
        except (psycopg.OperationalError, psycopg_pool.PoolTimeout) as e:
            self_.skipTest(f"Test Postgres not reachable ({e})")
        try:
            await rnonodb.apply_migrations(pool)
            async with pool.connection() as conn:
                await conn.execute(
                    "TRUNCATE pilot_events, pilot_policy, accounts, sellers, rounds, canaries,"
                    " canary_calibration_runs, monitoring_runs CASCADE"
                )
            return await body(pool)
        finally:
            await pool.close()

    return asyncio.run(_go())


async def fetch_all(
    pool: psycopg_pool.AsyncConnectionPool, query: str, *params: Any
) -> List[tuple]:
    """
    Run `query` and return all rows.
    """

    async with pool.connection() as conn:
        cursor = await conn.execute(query, params or None)
        rows = await cursor.fetchall()
    return rows


async def add_account(
    pool: psycopg_pool.AsyncConnectionPool,
    account_id: str,
    kind: str,
    api_key: str,
) -> None:
    """
    Insert an account whose key is `api_key`.
    """

    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO accounts (account_id, kind, api_key_hash) "
            "VALUES (%s, %s, %s)",
            (account_id, kind, rnonosee.hash_api_key(api_key)),
        )


async def add_seller(
    pool: psycopg_pool.AsyncConnectionPool,
    seller_id: str,
    provider_slug: str,
    provider_name: str,
) -> None:
    """
    Insert a seller (and its account).
    """
    await add_account(
        pool, f"seller_{seller_id}", "seller", f"unused-{seller_id}"
    )
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO sellers"
            " (seller_id, account_id, provider_slug, provider_name, model_id) "
            "VALUES (%s, %s, %s, %s, 'test-model')",
            (seller_id, f"seller_{seller_id}", provider_slug, provider_name),
        )


async def add_contract(
    pool: psycopg_pool.AsyncConnectionPool,
    buyer_id: str,
    seller_id: str,
    *,
    state: str = "ACTIVE",
    l_max: float = 2.0,
) -> int:
    """
    Create the round, bid, and ask a contract needs, then the contract.

    :return: the new `contract_id`
    """

    async with pool.connection() as conn, conn.transaction():
        cursor = await conn.execute(
            "INSERT INTO rounds (tier) VALUES ('standard') RETURNING round_id"
        )
        (round_id,) = await cursor.fetchone()
        cursor = await conn.execute(
            "INSERT INTO bids (account_id, n_tasks, c_level_min, l_max, r_min,"
            " p_max) VALUES (%s, 50, 'standard', %s, 0.9, 0.05) "
            "RETURNING order_id",
            (buyer_id, l_max),
        )
        (bid_id,) = await cursor.fetchone()
        cursor = await conn.execute(
            "INSERT INTO asks (seller_id, n_tasks, c_level, l_typical, r_typical,"
            " p_min) VALUES (%s, 50, 'standard', 1.0, 0.95, 0.01) "
            "RETURNING order_id",
            (seller_id,),
        )
        (ask_id,) = await cursor.fetchone()
        cursor = await conn.execute(
            "INSERT INTO contracts (round_id, bid_order_id, ask_order_id,"
            " buyer_account_id, seller_id, n_tasks, c_level, l_max, r_min,"
            " price, state) VALUES (%s, %s, %s, %s, %s, 50, 'standard', %s,"
            " 0.9, 0.03, %s) RETURNING contract_id",
            (round_id, bid_id, ask_id, buyer_id, seller_id, l_max, state),
        )
        (contract_id,) = await cursor.fetchone()
    return contract_id
