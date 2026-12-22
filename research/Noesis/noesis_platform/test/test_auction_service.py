"""
Test transactional clearing and the automatic auction scheduler.
"""

import asyncio
import contextlib
import unittest.mock as umock

import psycopg

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.test.gateway_test_utils as rnteteut
import research.Noesis.noesis_platform.auction_service as rnnpauser

# #############################################################################
# Test_clear_round
# #############################################################################


class Test_clear_round(hunitest.TestCase):
    """
    Test identified orders and residual quantities on PostgreSQL.
    """

    def test1(self) -> None:
        """
        Test exact bid terms and ask carry-over across successive rounds.
        """

        async def check(pool) -> None:
            # Prepare inputs through the real API.
            async with rnteteut.running_gateway({}) as gw:
                buyer = {"Authorization": f"Bearer {rnctnteut.BUYER_KEY}"}
                operator = {"Authorization": f"Bearer {rnctnteut.OPERATOR_KEY}"}
                ask = {
                    "seller_id": "groq",
                    "n_tasks": 10,
                    "c_level": "standard",
                    "l_typical": 1,
                    "r_typical": 0.95,
                    "p_min": 2,
                }
                bid = {
                    "n_tasks": 3,
                    "c_level_min": "standard",
                    "l_max": 2,
                    "r_min": 0.9,
                    "p_max": 4,
                }
                response = await gw.http.post(
                    "/asks", json=ask, headers=operator
                )
                self.assertEqual(response.status_code, 201)
                ask_id = response.json()["order_id"]
                for terms in (bid, dict(bid, l_max=3, r_min=0.92)):
                    response = await gw.http.post(
                        "/bids", json=terms, headers=buyer
                    )
                    self.assertEqual(response.status_code, 201)
                # Run test.
                first = await rnnpauser.clear_round(pool)
                view = await gw.http.get("/market", headers=operator)
                self.assertEqual(view.json()["asks"][0]["remaining_n_tasks"], 4)
                response = await gw.http.post(
                    "/bids", json=dict(bid, n_tasks=8), headers=buyer
                )
                self.assertEqual(response.status_code, 201)
                second = await rnnpauser.clear_round(pool)
                third = await rnnpauser.clear_round(pool)
                # Check outputs.
                self.assertEqual((len(first), len(second), third), (1, 1, []))
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT n_tasks, l_max, r_min, price, state FROM contracts"
                    " WHERE ask_order_id=%s ORDER BY contract_id",
                    ask_id,
                )
                self.assertEqual(
                    rows,
                    [
                        (3, 2.0, 0.9, 3.0, "PENDING"),
                        (3, 3.0, 0.92, 3.0, "PENDING"),
                        (4, 2.0, 0.9, 3.0, "PENDING"),
                    ],
                )
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT standing FROM asks WHERE order_id=%s", ask_id
                )
                self.assertEqual(rows, [(False,)])
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT matched_n_tasks, unfilled_bid_n_tasks,"
                    " unfilled_ask_n_tasks FROM rounds WHERE round_id=%s",
                    second[0],
                )
                self.assertEqual(rows, [(4, 4, 0)])

        rnctnteut.run_with_clean_db(self, check)

    def test2(self) -> None:
        """
        Test a non-crossing book and serialization of concurrent clear calls.
        """

        async def check(pool) -> None:
            async with rnteteut.running_gateway({}):
                # Prepare inputs.
                async with pool.connection() as conn:
                    await conn.execute(
                        "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                        " VALUES ('buyer_1',5,'standard',2,0.9,1)"
                    )
                    await conn.execute(
                        "INSERT INTO asks (seller_id,n_tasks,c_level,l_typical,r_typical,p_min)"
                        " VALUES ('groq',5,'standard',1,0.95,2)"
                    )
                # Run test: no price crossing, then two competing ticks.
                rounds = await rnnpauser.clear_round(pool)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT clearing_price, matched_n_tasks FROM rounds"
                    " WHERE round_id=%s",
                    rounds[0],
                )
                self.assertEqual(rows, [(None, 0)])
                async with pool.connection() as conn:
                    await conn.execute(
                        "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                        " VALUES ('buyer_1',5,'standard',2,0.9,3)"
                    )
                outcomes = await asyncio.gather(
                    rnnpauser.clear_round(pool),
                    rnnpauser.clear_round(pool),
                    return_exceptions=True,
                )
                for outcome in outcomes:
                    if isinstance(outcome, BaseException):
                        self.assertIsInstance(
                            outcome, psycopg.errors.SerializationFailure
                        )
                # Check outputs: only one real allocation.
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT n_tasks FROM contracts WHERE state='PENDING'",
                )
                self.assertEqual(rows, [(5,)])

        rnctnteut.run_with_clean_db(self, check)

    def test3(self) -> None:
        """
        Verify that failure after persisting a tier rolls the round back.
        """

        async def check(pool) -> None:
            async with rnteteut.running_gateway({}):
                # Prepare inputs.
                async with pool.connection() as conn:
                    await conn.execute(
                        "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                        " VALUES ('buyer_1',5,'standard',2,0.9,3)"
                    )
                    await conn.execute(
                        "INSERT INTO asks (seller_id,n_tasks,c_level,l_typical,r_typical,p_min)"
                        " VALUES ('groq',5,'standard',1,0.95,2)"
                    )
                store_tier = rnnpauser._store_tier

                async def fail_after_write(*args):
                    await store_tier(*args)
                    raise psycopg.OperationalError(
                        "injected transaction failure"
                    )

                # Run test.
                with (
                    umock.patch.object(
                        rnnpauser, "_store_tier", fail_after_write
                    ),
                    self.assertRaises(psycopg.OperationalError),
                ):
                    await rnnpauser.clear_round(pool)
                # Check outputs.
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT count(*) FROM contracts WHERE state='PENDING'"
                )
                self.assertEqual(rows, [(0,)])
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT count(*) FROM bids WHERE round_id IS NULL"
                )
                self.assertEqual(rows, [(1,)])
                rounds = await rnnpauser.clear_round(pool)
                self.assertEqual(len(rounds), 1)

        rnctnteut.run_with_clean_db(self, check)


# #############################################################################
# Test_run_scheduler
# #############################################################################


class Test_run_scheduler(hunitest.TestCase):
    """
    Test the scheduler's configured cadence and cancellation.
    """

    def test1(self) -> None:
        """
        Check that two ticks use the configured delay.
        """

        async def check() -> None:
            # Prepare inputs.
            delay = umock.AsyncMock(
                side_effect=[None, None, asyncio.CancelledError]
            )
            clear = umock.AsyncMock()
            with (
                umock.patch.object(rnnpauser.asyncio, "sleep", delay),
                umock.patch.object(rnnpauser, "clear_round", clear),
                contextlib.suppress(asyncio.CancelledError),
            ):
                # Run test.
                await rnnpauser.run_scheduler(None, 0.25)
            # Check outputs.
            self.assertEqual(delay.await_args_list, [umock.call(0.25)] * 3)
            self.assertEqual(clear.await_count, 2)

        asyncio.run(check())
