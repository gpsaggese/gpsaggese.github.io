"""
Exercise buyer progress, model swaps and restarts with scripted providers.
"""

import asyncio
import collections
import datetime
import time
from typing import Any
from unittest import mock

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.checker.checker_calibration_runtime as rnochcaru
import research.Noesis.checker.checker_canaries as rnochcan
import research.Noesis.checker.checker_models as rnochmod
import research.Noesis.checker.checker_probe_schedule as rnochprsc
import research.Noesis.checker.checker_sink as rnochsink
import research.Noesis.checker.checker_store as rnochsto
import research.Noesis.checker.checker_v2 as rnochv2
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.test.gateway_test_utils as rnteteut
import research.Noesis.gateway.test.test_gateway_fulfillment as rnttgaful
import research.Noesis.prober.prober_runtime as rnoprrun
import research.Noesis.prober.prober_worker as rnoprwor
import research.Noesis.prober.qos_service as rnoprqose
import research.Noesis.scripts.generate_canary_bank_v2 as rnsgen


class Test_probe_progress(hunitest.TestCase):
    """
    Use real admission, claims, accounting and verdicts without network I/O.
    """

    def _run(
        self, swap_at: int, *, restart: bool = False, burst: bool = False
    ) -> None:
        async def check(pool: Any) -> None:
            bank = tuple(
                rnochcan.parse_canary(row)
                for row in rnsgen.build_bank(150, seed=81234)
            )
            answers = {c.prompt: "ANSWER: " + c.answer for c in bank}

            def healthy(messages):
                return answers.get(messages[0]["content"], "391")

            def weak(messages):
                return (
                    "ANSWER: wrong"
                    if messages[0]["content"] in answers
                    else "391"
                )

            scripts = {
                target.provider_slug: rnogafapr.FakeBehavior(
                    "Groq",
                    answer=weak if target.model_id == rnochv2.WEAK else healthy,
                )
                for target in rnochv2.TARGETS
            }
            calibration = rnogafapr.FakeProvider(scripts)
            run_id, _ = await rnochcaru.run_calibration(
                pool,
                calibration,
                bank,
                rnochv2.TARGETS,
                rnochmod.CalibrationPolicy(max_tokens=256),
            )
            await rnochsto.activate_calibrated_bank(pool, run_id, "v2", 150)
            release = asyncio.Event()
            entered = asyncio.Event()

            class DelayedProvider(rnogafapr.FakeProvider):
                async def call(self, slug, request):
                    if (
                        swap_at == 0
                        and request.messages[0]["content"] in answers
                    ):
                        entered.set()
                        await asyncio.wait_for(release.wait(), timeout=5)
                    return await super().call(slug, request)

            provider = DelayedProvider(scripts)
            settings = rnctnteut.get_test_settings(spend_cap_usd=0.03)
            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "live",
                "NOESIS_QOS_BANK_VERSION": "v2",
                "NOESIS_QOS_BANK_DIR": rnctnteut.private_bank_fixture(
                    self, rnsgen.build_bank(150, seed=81234)
                ),
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
                "NOESIS_PILOT_MAX_REQUESTS": "40",
                "NOESIS_PILOT_BUYER_MAX_REQUESTS": "30",
                "NOESIS_PILOT_CALL_CAP_USD": "0.00075",
                "NOESIS_QOS_MAX_CONCURRENT_PROBES": "2",
            }
            config = rnoprqose.load_qos_config(
                settings,
                mock.Mock(spec=rnoprqose.rnogaope.OpenRouterProvider),
                env,
            )
            app = rnogaapp.create_app(settings, provider, environ=env)
            transport = httpx.ASGITransport(app=app)
            contract_id = 0
            # Disable periodic polling to prove that admissions alone suffice.
            with (
                mock.patch.object(
                    rnoprqose, "load_qos_config", return_value=config
                ),
                mock.patch.object(
                    rnoprqose, "run_qos_service", new=mock.AsyncMock()
                ),
                # Hung probes must release the buyer at the limit.
                mock.patch.object(
                    rnoprrun,
                    "_MAX_START_WAIT_S",
                    0.02 if swap_at == 0 else rnoprrun._MAX_START_WAIT_S,
                ),
            ):
                for start, end in [(0, 15), (15, 30)] if restart else [(0, 30)]:
                    async with (
                        app.router.lifespan_context(app),
                        httpx.AsyncClient(
                            transport=transport, base_url="http://test"
                        ) as http,
                    ):
                        if start == 0:
                            gw = rnteteut.Gateway(
                                app, http, transport, provider, 0
                            )
                            contract_id = await rnttgaful._clear_contract(gw, 30)
                        headers = rnttgaful._headers(contract_id)

                        async def send(headers):
                            response = await http.post(
                                "/v1/chat/completions",
                                headers=headers,
                                json=rnttgaful._BODY,
                            )
                            self.assertEqual(response.status_code, 200)
                            self.assertEqual(
                                response.json()["choices"][0]["message"][
                                    "content"
                                ],
                                "391",
                            )

                        if burst:
                            await asyncio.gather(
                                *(send(headers) for _ in range(30))
                            )
                        else:
                            for index in range(start, end):
                                if index == swap_at:
                                    response = await http.put(
                                        "/admin/faults/groq",
                                        headers=rnttgaful._OPERATOR,
                                        json={
                                            "model_override": rnochv2.WEAK,
                                            "slug_override": "deepinfra/fp8",
                                        },
                                    )
                                    response.raise_for_status()
                                await send(headers)
                        if end == 15:
                            await app.state.probe_dispatcher.drain()
                            self.assertEqual(
                                sum(
                                    call.messages[0]["content"] in answers
                                    for _, call in provider.calls
                                ),
                                5,
                            )
                            continue
                        # Restore the healthy model before the next worker pass.
                        await http.delete(
                            "/admin/faults/groq", headers=rnttgaful._OPERATOR
                        )
                        if swap_at == 0:
                            self.assertTrue(entered.is_set())
                            # Even a deadline pass cannot finalize an in-flight probe.
                            await rnoprwor.run_probe_cycle(
                                pool,
                                provider,
                                app.state.faults,
                                config.policy,
                                config.schedule_secret,
                                datetime.datetime.now(datetime.UTC)
                                + datetime.timedelta(seconds=301),
                                sink=rnochsink.RecordingVerdictSink(),
                                dispatcher=app.state.probe_dispatcher,
                            )
                            self.assertEqual(
                                await rnctnteut.fetch_all(
                                    pool,
                                    "SELECT count(*) FROM contract_verdicts",
                                ),
                                [(0,)],
                            )
                            self.assertEqual(
                                await rnctnteut.fetch_all(
                                    pool,
                                    "SELECT state, count(*) FROM canary_probes GROUP BY state ORDER BY state",
                                ),
                                [("RUNNING", 2), ("SCHEDULED", 8)],
                            )
                            release.set()
                        await app.state.probe_dispatcher.drain()
                        contract = await rnochsto.get_contract(pool, contract_id)
                        schedule = rnochprsc.build_probe_schedule(
                            contract, bank, config.schedule_secret
                        )
                        slots = await rnctnteut.fetch_all(
                            pool,
                            "SELECT probe_slot,canary_id,state FROM canary_probes"
                            " WHERE contract_id=%s ORDER BY probe_slot",
                            contract_id,
                        )
                        self.assertEqual(
                            slots,
                            [
                                (s.probe_slot, s.canary_id, "COMPLETED")
                                for s in schedule
                            ],
                        )
                        self.assertEqual(len(provider.calls), 40)
                        rows = await rnctnteut.fetch_all(
                            pool,
                            "SELECT count(*) FILTER (WHERE is_canary AND fault_injected),"
                            " count(*) FILTER (WHERE NOT is_canary AND fault_injected),"
                            " count(*) FILTER (WHERE is_canary AND grader_version = 'm2-v2-final-answer')"
                            " FROM requests WHERE contract_id=%s",
                            contract_id,
                        )
                        self.assertEqual(
                            rows, [(10 - swap_at // 3, 30 - swap_at, 10)]
                        )
                        # Dispatch order can vary. Check the durable reservation
                        # order instead, including for a 30-request burst.
                        points = await rnctnteut.fetch_all(
                            pool,
                            "SELECT admitted FROM (SELECT probe_id, event_id,"
                            " count(*) FILTER (WHERE buyer_id IS NOT NULL)"
                            " OVER (ORDER BY event_id) AS admitted FROM pilot_events"
                            " WHERE event='request' AND contract_id=%s) events"
                            " WHERE probe_id IS NOT NULL ORDER BY event_id",
                            contract_id,
                        )
                        self.assertEqual(
                            points, [(s.due_after_tasks,) for s in schedule]
                        )
                        result = await rnoprwor.run_probe_cycle(
                            pool,
                            provider,
                            app.state.faults,
                            config.policy,
                            config.schedule_secret,
                            datetime.datetime.now(datetime.UTC),
                            sink=rnochsink.RecordingVerdictSink(),
                        )
                        self.assertEqual(result.probes.executions, ())
                        self.assertEqual(len(provider.calls), 40)
                        verdict = await rnctnteut.fetch_all(
                            pool,
                            "SELECT verdict,n,n_canary,q,r_lat,reason FROM contract_verdicts"
                            " WHERE contract_id=%s",
                            contract_id,
                        )
                        expected = "PASSED" if swap_at == 30 else "FAILED"
                        reason = (
                            "COMPLIANT"
                            if swap_at == 30
                            else "QUALITY_BELOW_PROMISE"
                        )
                        self.assertEqual(
                            verdict,
                            [(expected, 30, 10, swap_at / 30, 1.0, reason)],
                        )
                        counts = await rnctnteut.fetch_all(
                            pool,
                            "SELECT count(*),count(*) FILTER (WHERE actual_usd IS NULL),"
                            " sum(actual_usd) <= 0.03 FROM pilot_events WHERE event='request'",
                        )
                        self.assertEqual(counts, [(40, 0, True)])
                        wait = await rnctnteut.fetch_all(
                            pool,
                            "SELECT count(gateway_wait_ms),"
                            " percentile_cont(0.5) WITHIN GROUP (ORDER BY gateway_wait_ms),"
                            " percentile_cont(0.95) WITHIN GROUP (ORDER BY gateway_wait_ms),"
                            " max(gateway_wait_ms) FROM requests WHERE NOT is_canary",
                        )
                        self.assertEqual(wait[0][0], 30)
                        print(
                            f"Buyer waits burst={burst} swap={swap_at}: {wait[0]}"
                        )

        rnctnteut.run_with_clean_db(self, check)

    def test_slow_probe(self) -> None:
        """
        A hung probe holds a buyer of a queued contract only up to the limit.
        """

        async def check(pool: Any) -> None:
            entered = asyncio.Event()
            finished = asyncio.Event()

            class SlowProvider(rnogafapr.FakeProvider):
                async def call(self, slug, request):
                    if not entered.is_set() and request.messages[0][
                        "content"
                    ].startswith("Reply with ok"):
                        entered.set()
                        await asyncio.sleep(5)
                        finished.set()
                    return await super().call(slug, request)

            provider = SlowProvider({"groq": rnogafapr.FakeBehavior("Groq")})
            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
                "NOESIS_QOS_MAX_CONCURRENT_PROBES": "1",
                "NOESIS_QOS_POLL_INTERVAL_SECONDS": "0.02",
            }
            app = rnogaapp.create_app(
                rnctnteut.get_test_settings(), provider, environ=env
            )
            transport = httpx.ASGITransport(app=app)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as http,
            ):
                self.enterContext(
                    mock.patch.object(rnoprrun, "_MAX_START_WAIT_S", 0.1)
                )
                gw = rnteteut.Gateway(app, http, transport, provider, 0)
                first = await rnttgaful._clear_contract(gw, 30)
                second = await rnttgaful._clear_contract(gw, 30)

                async def send(cid):
                    response = await http.post(
                        "/v1/chat/completions",
                        headers=rnttgaful._headers(cid),
                        json=rnttgaful._BODY,
                    )
                    response.raise_for_status()

                start = time.perf_counter()
                async with asyncio.timeout(2):
                    for _ in range(3):
                        await send(first)
                    await entered.wait()
                    for _ in range(3):
                        await send(second)
                elapsed = time.perf_counter() - start
                self.assertFalse(finished.is_set())
                self.assertLess(elapsed, 2)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*),max(gateway_wait_ms),min(latency_ms),max(latency_ms)"
                    " FROM requests WHERE NOT is_canary",
                )
                count, wait, minimum, maximum = rows[0]
                self.assertEqual((count, minimum, maximum), (6, 300.0, 300.0))
                trace = await http.get(
                    f"/admin/pilot?contract_id={first}",
                    headers=rnttgaful._OPERATOR,
                )
                trace.raise_for_status()
                waits = [
                    row["gateway_wait_ms"]
                    for row in trace.json()["trace"]
                    if row["event"] == "request" and row["buyer_id"] is not None
                ]
                self.assertEqual(len(waits), 3)
                self.assertTrue(all(value >= 0 for value in waits))
                self.assertLess(wait, 1000)
                # Only the contract with the queued probe waits.
                self.assertGreaterEqual(wait, 100)
                self.assertLess(max(waits), 100)
                dispatcher = app.state.probe_dispatcher
                self.assertTrue(await dispatcher.wait_until_started(first))
                self.assertFalse(await dispatcher.wait_until_started(second))
                print(
                    f"Slow probe: six buyers in {elapsed:.3f}s, maximum gateway wait {wait:.3f} ms"
                )
                self.assertEqual(
                    await rnctnteut.fetch_all(
                        pool,
                        "SELECT count(*) FROM canary_probes WHERE state='SCHEDULED'",
                    ),
                    [(1,)],
                )
            self.assertTrue(finished.is_set())
            self.assertEqual(
                await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*) FROM canary_probes WHERE state='COMPLETED'",
                ),
                [(2,)],
            )

        rnctnteut.run_with_clean_db(self, check)

    def test_background_failure(self) -> None:
        """
        One interrupted probe keeps its hold and never runs a second time.
        """

        async def check(pool: Any) -> None:
            provider = rnogafapr.FakeProvider(
                {"groq": rnogafapr.FakeBehavior("Groq")}
            )
            call = provider.call

            async def fail_probe(slug, request):
                if request.messages[0]["content"].startswith("Reply with ok"):
                    raise RuntimeError("scripted provider failure")
                return await call(slug, request)

            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
            }
            app = rnogaapp.create_app(
                rnctnteut.get_test_settings(), provider, environ=env
            )
            transport = httpx.ASGITransport(app=app)
            with mock.patch.object(
                provider, "call", side_effect=fail_probe
            ) as fake:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as http,
                ):
                    gw = rnteteut.Gateway(app, http, transport, provider, 0)
                    cid = await rnttgaful._clear_contract(gw, 30)
                    for _ in range(3):
                        response = await http.post(
                            "/v1/chat/completions",
                            headers=rnttgaful._headers(cid),
                            json=rnttgaful._BODY,
                        )
                        response.raise_for_status()
                self.assertEqual(fake.await_count, 4)
                self.assertEqual(
                    await rnctnteut.fetch_all(
                        pool, "SELECT state,error FROM canary_probes"
                    ),
                    [("FAILED_INTERNAL", "RuntimeError")],
                )
                self.assertEqual(
                    await rnctnteut.fetch_all(
                        pool,
                        "SELECT count(*) FROM pilot_events WHERE event='request' AND actual_usd IS NULL",
                    ),
                    [(1,)],
                )
                async with app.router.lifespan_context(app):
                    await asyncio.sleep(0.05)
                self.assertEqual(fake.await_count, 4)

        rnctnteut.run_with_clean_db(self, check)

    def test_stalled_buyer(self) -> None:
        """
        The worker fills remaining slots by time, without reusing an early claim.
        """

        async def check(pool: Any) -> None:
            provider = rnogafapr.FakeProvider(
                {"groq": rnogafapr.FakeBehavior("Groq")}
            )
            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
                "NOESIS_QOS_MAX_CONCURRENT_PROBES": "2",
            }
            settings = rnctnteut.get_test_settings()
            config = rnoprqose.load_qos_config(settings, provider, env)
            app = rnogaapp.create_app(settings, provider, environ=env)
            transport = httpx.ASGITransport(app=app)
            with mock.patch.object(
                rnoprqose, "run_qos_service", new=mock.AsyncMock()
            ):
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as http,
                ):
                    gw = rnteteut.Gateway(app, http, transport, provider, 0)
                    cid = await rnttgaful._clear_contract(gw, 30)
                    response = await http.post(
                        "/v1/chat/completions",
                        headers=rnttgaful._headers(cid),
                        json=rnttgaful._BODY,
                    )
                    response.raise_for_status()
                    await app.state.probe_dispatcher.drain()
                    contract = await rnochsto.get_contract(pool, cid)
                    bank = await rnochsto.load_active_canaries(
                        pool, config.policy.bank_version
                    )
                    schedule = rnochprsc.build_probe_schedule(
                        contract, bank, config.schedule_secret
                    )
                    for item in schedule:
                        await rnoprwor.run_probe_cycle(
                            pool,
                            provider,
                            app.state.faults,
                            config.policy,
                            config.schedule_secret,
                            item.due_at,
                            sink=rnochsink.RecordingVerdictSink(),
                            max_probes=2,
                        )
                        self.assertEqual(
                            len(provider.calls), 1 + item.probe_slot
                        )
                    self.assertEqual(
                        await rnochsto.list_claimed_probe_slots(pool, cid),
                        tuple(range(1, 11)),
                    )

        rnctnteut.run_with_clean_db(self, check)

    def test_burst_waits_for_probes(self) -> None:
        """
        Probes of every contract start before its burst finishes, even with
        fewer permits than due probes.
        """

        async def check(pool: Any) -> None:
            finished = collections.Counter()

            class TrackingProvider(rnogafapr.FakeProvider):
                async def call(self, slug, request):
                    if request.messages[0]["content"].startswith(
                        "Reply with ok"
                    ):
                        await asyncio.sleep(0.05)
                    return await super().call(slug, request)

            provider = TrackingProvider({"groq": rnogafapr.FakeBehavior("Groq")})
            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
                "NOESIS_QOS_MAX_CONCURRENT_PROBES": "2",
            }
            app = rnogaapp.create_app(
                rnctnteut.get_test_settings(), provider, environ=env
            )
            transport = httpx.ASGITransport(app=app)
            # Record how many buyer calls had finished when each probe started.
            started = []
            mark_running = rnochsto.mark_probe_running

            async def record_start(pool_, probe_id):
                rows = await rnctnteut.fetch_all(
                    pool_,
                    "SELECT contract_id FROM canary_probes WHERE probe_id=%s",
                    probe_id,
                )
                started.append((rows[0][0], finished[rows[0][0]]))
                return await mark_running(pool_, probe_id)

            with mock.patch.object(
                rnochsto, "mark_probe_running", side_effect=record_start
            ):
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as http,
                ):
                    gw = rnteteut.Gateway(app, http, transport, provider, 0)
                    contracts = [
                        await rnttgaful._clear_contract(gw, 30) for _ in range(2)
                    ]

                    async def send(cid):
                        response = await http.post(
                            "/v1/chat/completions",
                            headers=rnttgaful._headers(cid),
                            json=rnttgaful._BODY,
                        )
                        self.assertEqual(response.status_code, 200)
                        finished[cid] += 1

                    await asyncio.gather(
                        *(send(cid) for cid in contracts for _ in range(30))
                    )
            self.assertEqual(
                collections.Counter(cid for cid, _ in started),
                {cid: 10 for cid in contracts},
            )
            self.assertLess(max(done for _, done in started), 30)
            self.assertEqual(app.state.probe_dispatcher._queued, {})

        rnctnteut.run_with_clean_db(self, check)

    def test_crash_closes_contract(self) -> None:
        """
        A contract closes after a crash, but not while its own probe runs.
        """

        async def check(pool: Any) -> None:
            provider = rnogafapr.FakeProvider(
                {"groq": rnogafapr.FakeBehavior("Groq")}
            )
            entered, release = asyncio.Event(), asyncio.Event()
            call = provider.call

            async def hang(slug, request):
                if request.messages[0]["content"].startswith("Reply with ok"):
                    entered.set()
                    await release.wait()
                return await call(slug, request)

            env = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "test-schedule",
            }
            settings = rnctnteut.get_test_settings()
            config = rnoprqose.load_qos_config(settings, provider, env)
            app = rnogaapp.create_app(settings, provider, environ=env)
            transport = httpx.ASGITransport(app=app)

            async def cycle(dispatcher):
                # Six minutes later: past the window, the timeout and the grace.
                now = datetime.datetime.now(datetime.UTC)
                await rnoprwor.run_probe_cycle(
                    pool,
                    provider,
                    app.state.faults,
                    config.policy,
                    config.schedule_secret,
                    now + datetime.timedelta(minutes=6),
                    sink=rnochsink.RecordingVerdictSink(),
                    dispatcher=dispatcher,
                )
                await asyncio.sleep(0.05)

            async def state():
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT state FROM contracts"
                )
                return rows[0][0]

            with (
                mock.patch.object(
                    rnoprqose, "run_qos_service", new=mock.AsyncMock()
                ),
                mock.patch.object(provider, "call", side_effect=hang),
            ):
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as http,
                ):
                    gw = rnteteut.Gateway(app, http, transport, provider, 0)
                    cid = await rnttgaful._clear_contract(gw, 30)
                    for _ in range(3):
                        response = await http.post(
                            "/v1/chat/completions",
                            headers=rnttgaful._headers(cid),
                            json=rnttgaful._BODY,
                        )
                        response.raise_for_status()
                    await asyncio.wait_for(entered.wait(), timeout=5)
                    # The process that owns the probe must keep waiting for it.
                    await cycle(app.state.probe_dispatcher)
                    owned = await state()
                    # Release it before asserting, so a failure cannot hang.
                    release.set()
                    self.assertEqual(owned, "ACTIVE")
                    # A new process owns nothing, as after a crash.
                    restarted = config.create_dispatcher()
                    await app.state.probe_dispatcher.drain()
                    async with pool.connection() as conn:
                        await conn.execute(
                            "UPDATE canary_probes SET state = 'RUNNING',"
                            " request_id = NULL, completed_at = NULL"
                            " WHERE probe_slot = 1"
                        )
                    await cycle(restarted)
                    self.assertNotEqual(await state(), "ACTIVE")
                    self.assertEqual(
                        await rnctnteut.fetch_all(
                            pool,
                            "SELECT probe_slot, error FROM canary_probes"
                            " WHERE state = 'FAILED_INTERNAL'",
                        ),
                        [(1, "Abandoned")],
                    )
                    self.assertEqual(restarted._live, set())
                    self.assertEqual(app.state.probe_dispatcher._live, set())

        rnctnteut.run_with_clean_db(self, check)

    def test_fast_buyer(self) -> None:
        self._run(30, burst=True)

    def test_restart(self) -> None:
        self._run(30, restart=True)

    def test_swap_after_15(self) -> None:
        self._run(15)

    def test_weak_then_healthy(self) -> None:
        self._run(0)
