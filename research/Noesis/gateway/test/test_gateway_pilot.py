"""
Exercise pilot limits, audit records and privacy against real PostgreSQL.

Import as:

import research.Noesis.gateway.test.test_gateway_pilot as rnttgapil
"""

import asyncio
import dataclasses
from decimal import Decimal
from typing import Any
from unittest import mock

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_db as rnonodb
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.gateway_pilot as rnogapil
import research.Noesis.gateway.gateway_routing as rnogarou
import research.Noesis.gateway.test.gateway_test_utils as rnteteut
import research.Noesis.gateway.test.test_gateway_fulfillment as rnttgaful

_PATH = "/v1/chat/completions"
_OPERATOR = {"Authorization": f"Bearer {rnctnteut.OPERATOR_KEY}"}
_SCRIPT = {"groq": rnogafapr.FakeBehavior("Groq")}


class Test_gateway_pilot(hunitest.TestCase):
    """
    The ledger must survive restarts and reject work before dispatch.
    """

    def test1(self) -> None:
        """
        Two buyers race for one global reservation, even across connections.
        """

        async def check(pool: Any) -> None:
            limits = {
                "NOESIS_PILOT_BUYER_CAP_USD": "0.001",
                "NOESIS_PILOT_CALL_CAP_USD": "0.001",
            }
            async with rnteteut.running_gateway(_SCRIPT, pilot_env=limits) as gw:
                # Match the global cap to one call using the configured test policy.
                await rnctnteut.add_account(
                    pool, "buyer_2", "buyer", "key-buyer-2"
                )
                second = {"Authorization": "Bearer key-buyer-2"}
                a = await rnttgaful._clear_contract(gw, 2)
                b = await rnttgaful._clear_contract(gw, 2, buyer=second)
                async with pool.connection() as conn:
                    await conn.execute(
                        "UPDATE pilot_policy SET global_usd = 0.001"
                    )
                started = asyncio.Event()
                release = asyncio.Event()
                call = gw.fake.call

                async def delayed(*args: Any) -> Any:
                    started.set()
                    await release.wait()
                    return await call(*args)

                with mock.patch.object(gw.fake, "call", side_effect=delayed):
                    task = asyncio.create_task(
                        gw.http.post(
                            _PATH,
                            headers=rnttgaful._headers(a),
                            json=rnttgaful._BODY,
                        )
                    )
                    try:
                        await asyncio.wait_for(started.wait(), timeout=5)
                        denied = await gw.http.post(
                            _PATH,
                            headers={**second, "X-Noesis-Contract": str(b)},
                            json=rnttgaful._BODY,
                        )
                        self.assertEqual(denied.status_code, 429)
                        self.assertEqual(
                            denied.json()["error"]["code"],
                            "pilot_limit_exceeded",
                        )
                        self.assertEqual(
                            await rnttgaful._state(gw, b), ("PENDING", 0, None)
                        )
                        report = (
                            await gw.http.get("/admin/pilot", headers=_OPERATOR)
                        ).json()
                        self.assertEqual(report["usage"][0]["held_usd"], "0.001")
                    finally:
                        release.set()
                        response = await task
                    self.assertEqual(response.status_code, 200)
                self.assertEqual(len(gw.fake.calls), 1)
                report = (
                    await gw.http.get("/admin/pilot", headers=_OPERATOR)
                ).json()
                self.assertEqual(report["usage"][0]["held_usd"], "0")
                self.assertEqual(
                    Decimal(report["usage"][0]["actual_usd"]), Decimal("0.00001")
                )

        rnctnteut.run_with_clean_db(self, check)

    def test2(self) -> None:
        """
        A failed call retains its hold and a restart preserves the buyer limit.
        """

        async def check(pool: Any) -> None:
            limits = {"NOESIS_PILOT_BUYER_CAP_USD": "0.001"}
            async with rnteteut.running_gateway(
                {"groq": rnogafapr.FakeBehavior("Groq", latency_s=100)},
                pilot_env=limits,
            ) as gw:
                contract = await rnttgaful._clear_contract(gw, 2)
                headers = rnttgaful._headers(contract)
                result = await gw.http.post(
                    _PATH, headers=headers, json=rnttgaful._BODY
                )
                self.assertEqual(result.status_code, 504)
            async with (
                gw.app.router.lifespan_context(gw.app),
                httpx.AsyncClient(
                    transport=gw.transport, base_url="http://test"
                ) as client,
            ):
                denied = await client.post(
                    _PATH, headers=headers, json=rnttgaful._BODY
                )
                self.assertEqual(denied.status_code, 429)
                self.assertEqual(
                    denied.json()["error"]["code"], "buyer_limit_exceeded"
                )
                report = (
                    await client.get("/admin/pilot", headers=_OPERATOR)
                ).json()
                self.assertEqual(report["usage"][0]["held_usd"], "0.001")
                self.assertEqual(len(gw.fake.calls), 1)
                self.assertEqual(
                    sum(e["event"] == "gateway" for e in report["events"]), 2
                )
                self.assertIn("timeout", [e["status"] for e in report["events"]])
                self.assertEqual((await rnttgaful._state(gw, contract))[1], 1)

        rnctnteut.run_with_clean_db(self, check)

    def test3(self) -> None:
        """
        Canaries use global capacity only.

        Failed admissions consume neither limit.
        """

        async def check(pool: Any) -> None:
            limits = {
                "NOESIS_PILOT_MAX_REQUESTS": "2",
                "NOESIS_PILOT_BUYER_MAX_REQUESTS": "1",
            }
            async with rnteteut.running_gateway(_SCRIPT, pilot_env=limits) as gw:
                contract = await rnttgaful._clear_contract(gw, 3)
                headers = rnttgaful._headers(contract)
                route = await rnogarou.resolve_route(
                    pool, "buyer_1", contract, allow_pending=True
                )
                await rnogapil.reserve(pool, route, probe_id=1)
                first = await gw.http.post(
                    _PATH, headers=headers, json=rnttgaful._BODY
                )
                self.assertEqual(first.status_code, 200)
                with self.assertRaises(rnogarou.RoutingError) as denied:
                    await rnogapil.reserve(pool, route, probe_id=2)
                self.assertEqual(denied.exception.code, "pilot_limit_exceeded")
                self.assertEqual((await rnttgaful._state(gw, contract))[1], 1)
                report = await rnogapil.report(pool)
                self.assertEqual(report["usage"][0]["requests"], 2)
                self.assertEqual(report["usage"][0]["held_usd"], "0.001")

        rnctnteut.run_with_clean_db(self, check)

    def test4(self) -> None:
        """
        Protect content and credentials, correlate the trade and stop on overrun.
        """

        async def check(pool: Any) -> None:
            script = {
                "groq": rnogafapr.FakeBehavior(
                    "Groq", impersonate="Together", cost_usd=0.002
                )
            }
            async with rnteteut.running_gateway(script) as gw:
                contract = await rnttgaful._clear_contract(gw, 2)
                headers = rnttgaful._headers(contract)
                body = {
                    **rnttgaful._BODY,
                    "messages": [{"role": "user", "content": "private prompt"}],
                }
                response = await gw.http.post(_PATH, headers=headers, json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    (
                        await gw.http.post(_PATH, headers=headers, json=body)
                    ).status_code,
                    429,
                )
                self.assertEqual(
                    (
                        await gw.http.get("/admin/pilot", headers=headers)
                    ).status_code,
                    403,
                )
                report = await gw.http.get("/admin/pilot", headers=_OPERATOR)
                self.assertEqual(report.headers["Cache-Control"], "no-store")
                for secret in (
                    rnctnteut.BUYER_KEY,
                    rnctnteut.OPERATOR_KEY,
                    "private prompt",
                ):
                    self.assertNotIn(secret, report.text)
                usage = report.json()["usage"][0]
                self.assertTrue(usage["overrun"])
                self.assertEqual(usage["mismatches"], 1)
                events = report.json()["events"]
                request = next(e for e in events if e["event"] == "request")
                self.assertEqual(
                    request["request_id"],
                    int(response.headers["X-Noesis-Request-Id"]),
                )
                for field in (
                    "bid_order_id",
                    "ask_order_id",
                    "round_id",
                    "contract_id",
                ):
                    self.assertIsNotNone(request[field])
                self.assertTrue(
                    {
                        "bid",
                        "ask",
                        "round",
                        "contract",
                        "request",
                        "rejected",
                    }
                    <= {e["event"] for e in events}
                )
                self.assertEqual(len(gw.fake.calls), 1)

        rnctnteut.run_with_clean_db(self, check)

    def test5(self) -> None:
        """
        A paid server cannot start with implicit or inconsistent limits.
        """

        async def check(pool: Any) -> None:
            with self.assertRaises(ValueError):
                await rnogapil.configure(pool, {}, 1, paid=True)
            with self.assertRaises(ValueError):
                await rnogapil.configure(
                    pool, {"NOESIS_PILOT_CALL_CAP_USD": "NaN"}, 1, paid=False
                )
            await rnogapil.configure(pool, {}, 1, paid=False)
            with self.assertRaises(ValueError):
                await rnogapil.configure(pool, {}, 2, paid=False)

        rnctnteut.run_with_clean_db(self, check)

    def test6(self) -> None:
        """
        Simultaneous workers cannot exceed the buyer or the global limit.
        """

        async def check(pool: Any) -> None:
            limits = {
                "NOESIS_PILOT_MAX_REQUESTS": "5",
                "NOESIS_PILOT_BUYER_MAX_REQUESTS": "3",
            }
            async with rnteteut.running_gateway(_SCRIPT, pilot_env=limits) as gw:
                await rnctnteut.add_account(
                    pool, "buyer_2", "buyer", "key-buyer-2"
                )
                second = {"Authorization": "Bearer key-buyer-2"}
                routes = [
                    await rnogarou.resolve_route(
                        pool,
                        name,
                        await rnttgaful._clear_contract(gw, 8, buyer=headers),
                        allow_pending=True,
                    )
                    for name, headers in (
                        ("buyer_1", rnttgaful._BUYER),
                        ("buyer_2", second),
                    )
                ]
                # Separate pools stand in for separate worker processes.
                workers = [
                    await rnonodb.connect(rnctnteut.TEST_DB_URL, max_size=8)
                    for _ in range(2)
                ]
                try:
                    outcomes = await asyncio.gather(
                        *(
                            rnogapil.reserve(workers[i % 2], route)
                            for route in routes
                            for i in range(8)
                        ),
                        return_exceptions=True,
                    )
                finally:
                    for worker in workers:
                        await worker.close()
                admitted = [o for o in outcomes if isinstance(o, int)]
                denied = [o for o in outcomes if not isinstance(o, int)]
                self.assertEqual(len(set(admitted)), 5)
                self.assertTrue(
                    {o.code for o in denied}
                    <= {"pilot_limit_exceeded", "buyer_limit_exceeded"}
                )
                # Contract capacity matches the ledger, buyer by buyer.
                usage = (await rnogapil.report(pool))["usage"]
                self.assertEqual(usage[0]["requests"], 5)
                started = [
                    (await rnttgaful._state(gw, route.contract_id))[1]
                    for route in routes
                ]
                self.assertEqual(sum(started), 5)
                self.assertLessEqual(max(started), 3)

        rnctnteut.run_with_clean_db(self, check)

    def test7(self) -> None:
        """
        A successful answer without a reported charge keeps its hold.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway(_SCRIPT) as gw:
                contract = await rnttgaful._clear_contract(gw, 1)
                call = gw.fake.call

                async def unpriced(*args: Any) -> Any:
                    return dataclasses.replace(
                        await call(*args), cost_usd=0.0, cost_reported=False
                    )

                with mock.patch.object(gw.fake, "call", side_effect=unpriced):
                    response = await gw.http.post(
                        _PATH,
                        headers=rnttgaful._headers(contract),
                        json=rnttgaful._BODY,
                    )
                self.assertEqual(response.status_code, 200)
                usage = (await rnogapil.report(pool))["usage"][0]
                self.assertEqual(usage["held_usd"], "0.001")
                self.assertEqual(usage["actual_usd"], "0")

        rnctnteut.run_with_clean_db(self, check)

    def test8(self) -> None:
        """
        Polling and idle auctions cannot bury the trade trace.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway(_SCRIPT) as gw:
                contract = await rnttgaful._clear_contract(gw, 3)
                for _ in range(2):
                    await gw.http.post(
                        _PATH,
                        headers=rnttgaful._headers(contract),
                        json=rnttgaful._BODY,
                    )
                for _ in range(60):
                    await gw.http.get("/health")
                    await rnogapil.record_event(pool, "round", "unmatched")
                report = (
                    await gw.http.get("/admin/pilot", headers=_OPERATOR)
                ).json()
                self.assertEqual(
                    [h["service"] for h in report["health"]], ["gateway"]
                )
                counts = {
                    (c["event"], c["status"]): c["count"]
                    for c in report["counts"]
                }
                self.assertEqual(counts["health", "gateway"], 1)
                self.assertGreaterEqual(counts["round", "unmatched"], 60)
                # Two admissions, one transition to ACTIVE.
                states = [
                    e["status"]
                    for e in report["events"]
                    if e["event"] == "contract" and e["contract_id"] == contract
                ]
                self.assertEqual(states, ["ACTIVE", "PENDING"])
                self.assertTrue(
                    {"bid", "ask", "round", "contract", "request"}
                    <= {e["event"] for e in report["events"]}
                )

        rnctnteut.run_with_clean_db(self, check)

    def test9(self) -> None:
        """
        Test the dashboard totals, provider delivery and one contract's trace.
        """
        script = {
            "groq": rnogafapr.FakeBehavior(
                "Groq", answer=lambda _: "SECRET-COMPLETION"
            ),
            "deepinfra/turbo": rnogafapr.FakeBehavior("SomeoneElse"),
        }

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway(script) as gw:
                # Prepare inputs: a cleared contract with one answer, and a
                # contract whose answer came from another provider.
                contract = await rnttgaful._clear_contract(gw, 2)
                wrong = await rnctnteut.add_contract(
                    pool, "buyer_1", "deepinfra"
                )
                for contract_id in (contract, wrong):
                    await gw.http.post(
                        _PATH,
                        headers=rnttgaful._headers(contract_id),
                        json={
                            **rnttgaful._BODY,
                            "messages": [
                                {"role": "user", "content": "SECRET-PROMPT"}
                            ],
                        },
                    )
                # Run test.
                response = await gw.http.get(
                    f"/admin/pilot?contract_id={contract}", headers=_OPERATOR
                )
                empty = await gw.http.get("/admin/pilot", headers=_OPERATOR)
            # Check outputs.
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertNotIn("SECRET", response.text)
            self.assertNotIn(rnctnteut.BUYER_KEY, response.text)
            view = response.json()
            self.assertGreaterEqual(view["market"]["demand_n_tasks"], 2)
            self.assertEqual(view["market"]["last_matched_n_tasks"], 2)
            self.assertEqual(view["market"]["supply_n_tasks"], 0)
            providers = {p["seller_id"]: p for p in view["providers"]}
            self.assertEqual(providers["groq"]["succeeded"], 1)
            self.assertEqual(providers["groq"]["mismatched_attribution"], 0)
            self.assertEqual(providers["deepinfra"]["mismatched_attribution"], 1)
            self.assertEqual(providers["coreweave"]["calls"], 0)
            self.assertIsNone(providers["coreweave"]["median_latency_ms"])
            # The trace runs from the orders to the answer of this contract.
            self.assertEqual(
                [(e["event"], e["status"]) for e in view["trace"]],
                [
                    ("bid", "submitted"),
                    ("ask", "submitted"),
                    ("round", "cleared"),
                    ("contract", "PENDING"),
                    ("contract", "ACTIVE"),
                    ("request", "ok"),
                ],
            )
            answer = view["trace"][5]
            self.assertEqual(answer["contract_id"], contract)
            self.assertEqual(answer["actual_provider"], "Groq")
            self.assertIsNotNone(answer["actual_usd"])
            self.assertEqual(empty.json()["trace"], [])

        rnctnteut.run_with_clean_db(self, check)

    def test10(self) -> None:
        """
        Test that the order API serves the report to the operator alone.
        """

        async def check(pool: Any) -> None:
            async with rnteteut.running_gateway(_SCRIPT):
                # The gateway has prepared the schema and the policy.
                app = rnogaapp.create_app(
                    rnctnteut.get_test_settings(),
                    None,
                    environ=rnctnteut.SEED_ENV,
                )
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://test",
                    ) as http,
                ):
                    for headers, expected in (
                        (_OPERATOR, 200),
                        (rnttgaful._BUYER, 403),
                        ({}, 401),
                    ):
                        # Run test.
                        response = await http.get(
                            "/admin/pilot", headers=headers
                        )
                        # Check outputs.
                        self.assertEqual(response.status_code, expected)
                        if expected != 200:
                            self.assertEqual(list(response.json()), ["error"])

        rnctnteut.run_with_clean_db(self, check)

    def test11(self) -> None:
        """
        Refused calls release their hold but still count as requests.
        """

        async def check(pool: Any) -> None:
            limits = {
                "NOESIS_PILOT_BUYER_MAX_REQUESTS": "4",
                "NOESIS_PILOT_BUYER_CAP_USD": "0.002",
                "NOESIS_PILOT_CALL_CAP_USD": "0.001",
            }
            # No script for the seller's tag: refused like OpenRouter's 404.
            async with rnteteut.running_gateway({}, pilot_env=limits) as gw:
                contract = await rnttgaful._clear_contract(gw, 5)
                headers = rnttgaful._headers(contract)

                async def post() -> httpx.Response:
                    return await gw.http.post(
                        _PATH, headers=headers, json=rnttgaful._BODY
                    )

                # One more refusal than the dollar limit has room for.
                for _ in range(3):
                    self.assertEqual((await post()).status_code, 503)
                usage = (await rnogapil.report(pool))["usage"][0]
                self.assertEqual(Decimal(usage["held_usd"]), 0)
                self.assertEqual(Decimal(usage["actual_usd"]), 0)
                self.assertEqual(usage["unknown_charges"], 0)
                self.assertEqual(usage["requests"], 3)
                # The buyer is served as soon as the seller is reachable.
                gw.fake.behaviors.update(_SCRIPT)
                self.assertEqual((await post()).status_code, 200)
                # The request limit still bounds a client that keeps retrying.
                denied = await post()
                self.assertEqual(denied.status_code, 429)
                self.assertEqual(
                    denied.json()["error"]["code"], "buyer_limit_exceeded"
                )

        rnctnteut.run_with_clean_db(self, check)
