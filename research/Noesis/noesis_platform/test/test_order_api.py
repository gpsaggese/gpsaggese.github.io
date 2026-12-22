"""Exercise order submission through the gateway against PostgreSQL."""

import datetime

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as db
import research.Noesis.gateway.test.gateway_test_utils as gateway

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


class TestOrderApi(hunitest.TestCase):
    def test1(self) -> None:
        """Receipts identify the persisted order after a gateway restart."""

        async def check(pool):
            async with gateway.running_gateway({}) as gw:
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
        """Rejected keys, owners, quantities and sellers leave both books intact."""

        async def check(pool):
            async with gateway.running_gateway({}) as gw:
                counts = "SELECT (SELECT count(*) FROM bids), (SELECT count(*) FROM asks)"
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
                    ("/asks", dict(_ASK, seller_id="missing"), _OPERATOR, 404),
                ):
                    response = await gw.http.post(
                        path, json=body, headers=headers
                    )
                    self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(await db.fetch_all(pool, counts), before)

        db.run_with_clean_db(self, check)
