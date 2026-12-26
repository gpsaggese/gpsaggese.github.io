"""
Exercise order submission through the gateway against PostgreSQL.
"""

import datetime
import os
import unittest.mock as umock

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.common.test.noesis_test_utils as db
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.gateway.test.gateway_test_utils as gateway
import research.Noesis.noesis_platform.auction_service as rnnpauser

_BID = {
    "n_tasks": 7,
    "c_level_min": "standard",
    "l_max": 2,
    "r_min": 0.9,
    "p_max": 4,
}
_ASK = {
    "n_tasks": 9,
    "seller_id": "groq",
    "c_level": "standard",
    "l_typical": 1,
    "r_typical": 0.95,
    "p_min": 2,
}
_BUYER = {"Authorization": f"Bearer {db.BUYER_KEY}"}
_OPERATOR = {"Authorization": f"Bearer {db.OPERATOR_KEY}"}


# #############################################################################
# TestOrderApi
# #############################################################################


class TestOrderApi(hunitest.TestCase):
    """
    Test durable order submission through the gateway and order API.
    """

    def test1(self) -> None:
        """
        Verify that receipts identify persisted orders after a gateway restart.
        """

        async def check(pool):
            async with gateway.running_gateway({}) as gw:
                # Submit two bids and an ask through the same gateway.
                receipts = []
                for path, body, headers in (
                    ("/bids", _BID, _BUYER),
                    ("/bids", _BID, _BUYER),
                    ("/asks", _ASK, _OPERATOR),
                ):
                    response = await gw.http.post(
                        path, json=body, headers=headers
                    )
                    self.assertEqual(response.status_code, 201, response.text)
                    receipts.append(response.json())
                self.assertNotEqual(
                    receipts[0]["order_id"], receipts[1]["order_id"]
                )
            # Read the same orders through a new app instance.
            async with gateway.running_gateway({}) as restarted:
                for index, receipt in enumerate(receipts):
                    if index < 2:
                        query = "SELECT account_id, n_tasks, submitted_at FROM bids WHERE order_id=%s"
                        expected = ("buyer_1", 7)
                    else:
                        query = "SELECT seller_id, n_tasks, submitted_at FROM asks WHERE order_id=%s"
                        expected = ("groq", 9)
                    timestamp = datetime.datetime.fromisoformat(
                        receipt["submitted_at"]
                    )
                    rows = await db.fetch_all(
                        restarted.pool, query, receipt["order_id"]
                    )
                    self.assertEqual(rows, [(*expected, timestamp)])

        db.run_with_clean_db(self, check)

    def test2(self) -> None:
        """
        Verify that rejected submissions leave both books intact.
        """

        async def check(pool):
            async with gateway.running_gateway({}) as gw:
                counts = "SELECT (SELECT count(*) FROM bids), (SELECT count(*) FROM asks)"
                # Capture both order counts before testing invalid submissions.
                before = await db.fetch_all(pool, counts)
                for path, body, headers, status in (
                    ("/bids", _BID, {}, 401),
                    ("/bids", _BID, {"Authorization": "Bearer invalid"}, 401),
                    ("/bids", _BID, _OPERATOR, 403),
                    ("/asks", _ASK, _BUYER, 403),
                    (
                        "/bids",
                        dict(_BID, account_id="someone_else"),
                        _BUYER,
                        400,
                    ),
                    ("/bids", dict(_BID, n_tasks=0), _BUYER, 400),
                    ("/bids", dict(_BID, c_level_min=" "), _BUYER, 400),
                    ("/bids", dict(_BID, c_level_min="a\0b"), _BUYER, 400),
                    ("/asks", dict(_ASK, seller_id="\0"), _OPERATOR, 400),
                    ("/asks", dict(_ASK, seller_id="missing"), _OPERATOR, 404),
                ):
                    response = await gw.http.post(
                        path, json=body, headers=headers
                    )
                    self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(await db.fetch_all(pool, counts), before)

        db.run_with_clean_db(self, check)

    def test3(self) -> None:
        """
        Verify that the Compose order API shares the gateway database.
        """

        async def check(pool):
            environ = {
                "NOESIS_DATABASE_URL": db.TEST_DB_URL,
                "NOESIS_BUYER_1_KEY": db.BUYER_KEY,
                "NOESIS_OPERATOR_KEY": db.OPERATOR_KEY,
            }
            with umock.patch.dict(os.environ, environ):
                demo = rnogaapp.build_demo_gateway()
                orders = rnogaapp.build_order_app()
                # Same order as in Compose: the gateway seeds, then orders start.
                async with (
                    demo.router.lifespan_context(demo),
                    orders.router.lifespan_context(orders),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=orders),
                        base_url="http://test",
                    ) as http,
                ):
                    health = await http.get("/health")
                    bid = await http.post("/bids", json=_BID, headers=_BUYER)
                    models = await http.get("/v1/models", headers=_BUYER)
            self.assertEqual(health.json(), {"status": "ok", "db": "ok"})
            self.assertEqual(bid.status_code, 201, bid.text)
            self.assertEqual(models.status_code, 404)
            rows = await db.fetch_all(pool, "SELECT order_id FROM bids")
            self.assertEqual(rows, [(bid.json()["order_id"],)])

        db.run_with_clean_db(self, check)

    def test4(self) -> None:
        """
        Verify that demo orders move to the backup seller once Groq is blocked.
        """

        async def check(pool):
            environ = {
                "NOESIS_DATABASE_URL": db.TEST_DB_URL,
                "NOESIS_BUYER_1_KEY": db.BUYER_KEY,
                "NOESIS_OPERATOR_KEY": db.OPERATOR_KEY,
            }
            with umock.patch.dict(os.environ, environ):
                demo = rnogaapp.build_demo_gateway()
                async with (
                    demo.router.lifespan_context(demo),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=demo),
                        base_url="http://test",
                    ) as http,
                ):
                    # Groq is cheaper, so it wins while it is eligible.
                    for ask in (
                        dict(_ASK, n_tasks=100),
                        dict(_ASK, n_tasks=100, seller_id="together", p_min=3),
                    ):
                        response = await http.post(
                            "/asks", json=ask, headers=_OPERATOR
                        )
                        self.assertEqual(response.status_code, 201)
                    served = []
                    for _ in range(2):
                        response = await http.post(
                            "/bids", json=_BID, headers=_BUYER
                        )
                        self.assertEqual(response.status_code, 201)
                        round_ids = await rnnpauser.clear_round(pool)
                        rows = await db.fetch_all(
                            pool,
                            "SELECT contract_id, seller_id FROM contracts"
                            " WHERE round_id = %s",
                            round_ids[0],
                        )
                        ((contract_id, seller_id),) = rows
                        response = await http.post(
                            "/v1/chat/completions",
                            json={
                                "model": rnonoset.DEFAULT_MODEL_ID,
                                "messages": [{"role": "user", "content": "Hi"}],
                            },
                            headers={
                                **_BUYER,
                                "X-Noesis-Contract": str(contract_id),
                            },
                        )
                        served.append((seller_id, response.status_code))
                        async with pool.connection() as conn:
                            await conn.execute(
                                "UPDATE sellers SET state = 'blocked',"
                                " blocked_until_round = 1000"
                                " WHERE seller_id = 'groq'"
                            )
            self.assertEqual(served, [("groq", 200), ("together", 200)])

        db.run_with_clean_db(self, check)
