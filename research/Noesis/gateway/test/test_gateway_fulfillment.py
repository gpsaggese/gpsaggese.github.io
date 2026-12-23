"""
Test fulfillment of auction-created contracts through the gateway.

Import as:

import research.Noesis.gateway.test.test_gateway_fulfillment as rnttgaful
"""

import asyncio
import datetime
from typing import Any, Dict, Optional, Tuple

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.gateway_routing as rnogarou
import research.Noesis.gateway.test.gateway_test_utils as rnteteut
import research.Noesis.noesis_platform.auction_service as rnnpauser

_BUYER = {"Authorization": f"Bearer {rnctnteut.BUYER_KEY}"}
_OPERATOR = {"Authorization": f"Bearer {rnctnteut.OPERATOR_KEY}"}
_BODY = {
    "model": rnonoset.DEFAULT_MODEL_ID,
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
}


# #############################################################################
# Helpers
# #############################################################################


async def _clear_contract(gw: rnteteut.Gateway, n_tasks: int) -> int:
    """
    Post a bid and an ask and return their auction-created contract id.
    """
    bid = {
        "n_tasks": n_tasks,
        "c_level_min": "standard",
        "l_max": 2,
        "r_min": 0.9,
        "p_max": 4,
    }
    ask = {
        "n_tasks": n_tasks,
        "seller_id": "groq",
        "c_level": "standard",
        "l_typical": 1,
        "r_typical": 0.95,
        "p_min": 2,
    }
    # Submit through the same API used by the market page.
    for path, body, headers in (
        ("/bids", bid, _BUYER),
        ("/asks", ask, _OPERATOR),
    ):
        response = await gw.http.post(path, json=body, headers=headers)
        response.raise_for_status()
    round_ids = await rnnpauser.clear_round(gw.pool)
    rows = await rnctnteut.fetch_all(
        gw.pool,
        "SELECT contract_id FROM contracts WHERE round_id=%s",
        round_ids[0],
    )
    (contract_id,) = rows[0]
    return contract_id


async def _state(
    gw: rnteteut.Gateway, contract_id: int
) -> Tuple[str, int, Optional[datetime.datetime]]:
    """
    Read the contract's state, admission count and window start.
    """
    rows = await rnctnteut.fetch_all(
        gw.pool,
        "SELECT state, buyer_tasks_started, window_start FROM contracts"
        " WHERE contract_id=%s",
        contract_id,
    )
    return rows[0]


def _headers(contract_id: int) -> Dict[str, str]:
    """
    Return the buyer authorization and contract headers.
    """
    return {**_BUYER, "X-Noesis-Contract": str(contract_id)}


# #############################################################################
# Test_gateway_fulfillment
# #############################################################################


class Test_gateway_fulfillment(hunitest.TestCase):
    """
    Test the runtime path from clearing to contract-bound request evidence.
    """

    def test1(self) -> None:
        """
        Activate the contracted provider after a valid buyer request only.
        """

        async def check(pool: Any) -> None:
            behaviors = {
                "groq": rnogafapr.FakeBehavior("Groq", answer=lambda _: "391")
            }
            async with rnteteut.running_gateway(behaviors) as gw:
                # Prepare inputs.
                contract = await _clear_contract(gw, 2)
                headers = _headers(contract)
                self.assertEqual(
                    await _state(gw, contract), ("PENDING", 0, None)
                )
                await rnctnteut.add_account(
                    pool, "buyer_2", "buyer", "key-buyer-2"
                )
                # Run test: reject another buyer and invalid request before admission.
                denied = await gw.http.post(
                    "/v1/chat/completions",
                    json=_BODY,
                    headers={**headers, "Authorization": "Bearer key-buyer-2"},
                )
                invalid = await gw.http.post(
                    "/v1/chat/completions",
                    json=dict(_BODY, stream=True),
                    headers=headers,
                )
                self.assertEqual(
                    (denied.status_code, invalid.status_code), (404, 400)
                )
                self.assertEqual(
                    await _state(gw, contract), ("PENDING", 0, None)
                )
                self.assertEqual(gw.fake.calls, [])
                response = await gw.http.post(
                    "/v1/chat/completions", json=_BODY, headers=headers
                )
                # Check outputs.
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json()["choices"][0]["message"]["content"], "391"
                )
                self.assertEqual(gw.fake.calls[0][0], "groq")
                state, used, start = await _state(gw, contract)
                self.assertEqual((state, used), ("ACTIVE", 1))
                self.assertIsNotNone(start)
                route = await rnogarou.resolve_internal_route(gw.pool, contract)
                self.assertEqual(route.seller_id, "groq")
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT status, actual_provider, latency_ms, cost_usd,"
                    " attribution_mismatch FROM requests WHERE contract_id=%s",
                    contract,
                )
                self.assertEqual(rows, [("ok", "Groq", 300.0, 0.00001, False)])
                view = await gw.http.get("/market", headers=_BUYER)
                row = next(
                    row
                    for row in view.json()["contracts"]
                    if row["contract_id"] == contract
                )
                self.assertEqual(row["buyer_tasks_started"], 1)

        rnctnteut.run_with_clean_db(self, check)

    def test2(self) -> None:
        """
        Prevent concurrent buyers from exceeding the allocated task count.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway(
                {"groq": rnogafapr.FakeBehavior("Groq")}
            ) as gw:
                # Prepare inputs.
                contract = await _clear_contract(gw, 2)
                headers = _headers(contract)
                # Run test.
                responses = await asyncio.gather(
                    *[
                        gw.http.post(
                            "/v1/chat/completions", json=_BODY, headers=headers
                        )
                        for _ in range(6)
                    ]
                )
                # Check outputs.
                self.assertEqual(
                    sorted(r.status_code for r in responses),
                    [200, 200, 409, 409, 409, 409],
                )
                for response in responses:
                    if response.status_code == 409:
                        self.assertEqual(
                            response.json()["error"]["code"],
                            "contract_capacity_exhausted",
                        )
                self.assertEqual(len(gw.fake.calls), 2)
                state, used, _ = await _state(gw, contract)
                self.assertEqual((state, used), ("ACTIVE", 2))
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*) FROM requests WHERE contract_id=%s",
                    contract,
                )
                self.assertEqual(rows, [(2,)])

        rnctnteut.run_with_clean_db(self, check)

    def test3(self) -> None:
        """
        Count failed provider attempts and preserve their measured evidence.
        """

        async def check(pool: Any) -> None:
            behaviors = {"groq": rnogafapr.FakeBehavior("Groq", fail_rate=1.0)}
            async with rnteteut.running_gateway(behaviors) as gw:
                # Prepare inputs.
                contract = await _clear_contract(gw, 1)
                headers = _headers(contract)
                # Run test.
                failed = await gw.http.post(
                    "/v1/chat/completions", json=_BODY, headers=headers
                )
                exhausted = await gw.http.post(
                    "/v1/chat/completions", json=_BODY, headers=headers
                )
                # Check outputs.
                self.assertEqual(
                    (failed.status_code, exhausted.status_code), (502, 409)
                )
                self.assertEqual(len(gw.fake.calls), 1)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT status, seller_id, latency_ms FROM requests WHERE contract_id=%s",
                    contract,
                )
                self.assertEqual(rows, [("upstream_error", "groq", 300.0)])
                state, used, _ = await _state(gw, contract)
                self.assertEqual((state, used), ("ACTIVE", 1))

        rnctnteut.run_with_clean_db(self, check)
