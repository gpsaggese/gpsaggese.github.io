"""
Test reading the market through the gateway against PostgreSQL.
"""

import logging
from typing import Any, Dict

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.test.gateway_test_utils as rnteteut

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_get_market
# #############################################################################


class Test_get_market(hunitest.TestCase):
    """
    Test what each kind of caller reads from `GET /market`.
    """

    async def helper(self, http: httpx.AsyncClient, api_key: str) -> Any:
        """
        Return the market view of the caller holding `api_key`.
        """
        response = await http.get(
            "/market", headers={"Authorization": f"Bearer {api_key}"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return response.json()

    def test1(self) -> None:
        """
        Test that a buyer reads its own orders and contracts and nothing else.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway({}) as gw:
                # Prepare inputs.
                await rnctnteut.add_account(
                    pool, "buyer_2", "buyer", "key-buyer-2"
                )
                other_contract_id = await rnctnteut.add_contract(
                    pool, "buyer_2", "groq"
                )
                # Run test.
                view = await self.helper(gw.http, rnctnteut.BUYER_KEY)
                other_view = await self.helper(gw.http, "key-buyer-2")
                # Check outputs.
                self.assertEqual(
                    view["account"], {"account_id": "buyer_1", "kind": "buyer"}
                )
                self.assertEqual(
                    [c["contract_id"] for c in view["contracts"]],
                    [gw.contract_id],
                )
                self.assertEqual(
                    {b["account_id"] for b in view["bids"]}, {"buyer_1"}
                )
                self.assertEqual(
                    [c["contract_id"] for c in other_view["contracts"]],
                    [other_contract_id],
                )
                # Hidden from buyers, as opposed to empty.
                self.assertIsNone(view["asks"])
                self.assertIsNone(view["seller_ids"])

        rnctnteut.run_with_clean_db(self, check)

    def test2(self) -> None:
        """
        Test that the operator reads every order, newest first.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway({}) as gw:
                # Prepare inputs.
                bid = {
                    "n_tasks": 7,
                    "c_level_min": "standard",
                    "l_max": 2,
                    "r_min": 0.9,
                    "p_max": 4,
                }
                response = await gw.http.post(
                    "/bids",
                    json=bid,
                    headers={"Authorization": f"Bearer {rnctnteut.BUYER_KEY}"},
                )
                order_id = response.json()["order_id"]
                # Run test.
                view = await self.helper(gw.http, rnctnteut.OPERATOR_KEY)
                # Check outputs.
                newest = view["bids"][0]
                self.assertEqual(newest.pop("order_id"), order_id)
                newest.pop("submitted_at")
                expected: Dict[str, Any] = {
                    **bid,
                    "account_id": "buyer_1",
                    "round_id": None,
                }
                self.assertEqual(newest, expected)
                self.assertEqual(len(view["asks"]), 1)
                self.assertIn("groq", view["seller_ids"])
                self.assertEqual(
                    view["rounds"][0]["round_id"],
                    view["contracts"][0]["round_id"],
                )

        rnctnteut.run_with_clean_db(self, check)

    def test3(self) -> None:
        """
        Test that a missing key, an unknown key, and a seller key are rejected.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway({}) as gw:
                # Prepare inputs.
                await rnctnteut.add_account(
                    pool, "seller_x", "seller", "key-seller-x"
                )
                cases = [
                    ({}, 401),
                    ({"Authorization": "Bearer invalid"}, 401),
                    ({"Authorization": "Bearer key-seller-x"}, 403),
                ]
                for headers, http_status in cases:
                    # Run test.
                    response = await gw.http.get("/market", headers=headers)
                    # Check outputs.
                    self.assertEqual(response.status_code, http_status)

        rnctnteut.run_with_clean_db(self, check)
