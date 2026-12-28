"""
Verify deployed contract monitoring over the shared PostgreSQL database.
"""

import asyncio
from typing import Any

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.gateway_openrouter as rnogaope
import research.Noesis.noesis_platform.auction_service as rnnpauser
import research.Noesis.prober.qos_service as rnoprqose

# #############################################################################
# Test_load_qos_config
# #############################################################################


class Test_load_qos_config(hunitest.TestCase):
    """
    Check that paid probing is opt-in and requires calibration.
    """

    def test1(self) -> None:
        """
        Verify disabled mode and invalid mode/provider/secret combinations.
        """
        settings = rnctnteut.get_test_settings()
        fake = rnogafapr.FakeProvider({})
        self.assertIsNone(rnoprqose.load_qos_config(settings, fake, {}))
        for environ in (
            {"NOESIS_QOS_MODE": "demo"},
            {
                "NOESIS_QOS_MODE": "live",
                "NOESIS_CANARY_SCHEDULE_SECRET": "fixture",
            },
            {
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "fixture",
                "NOESIS_QOS_POLL_INTERVAL_SECONDS": "nan",
            },
        ):
            with self.assertRaises(ValueError):
                rnoprqose.load_qos_config(settings, fake, environ)

    def test_concurrency(self) -> None:
        """
        Check the runtime bound before allowing provider work.
        """
        settings = rnctnteut.get_test_settings()
        fake = rnogafapr.FakeProvider({})
        environ = {
            "NOESIS_QOS_MODE": "demo",
            "NOESIS_CANARY_SCHEDULE_SECRET": "fixture",
        }
        config = rnoprqose.load_qos_config(settings, fake, environ)
        self.assertEqual(config.policy.max_concurrency, 32)
        config = rnoprqose.load_qos_config(
            settings, fake, {**environ, "NOESIS_QOS_MAX_CONCURRENT_PROBES": "4"}
        )
        self.assertEqual(config.policy.max_concurrency, 4)
        for value in ("0", "33", "2.5"):
            with self.assertRaises(ValueError):
                rnoprqose.load_qos_config(
                    settings,
                    fake,
                    {**environ, "NOESIS_QOS_MAX_CONCURRENT_PROBES": value},
                )

    def test2(self) -> None:
        """
        Reject uncalibrated live banks and accept one completed fixture run.
        """

        async def check(pool: Any) -> None:
            settings = rnctnteut.get_test_settings()
            provider = rnogaope.OpenRouterProvider("fixture-key")
            try:
                config = rnoprqose.load_qos_config(
                    settings,
                    provider,
                    {
                        "NOESIS_QOS_MODE": "live",
                        "NOESIS_CANARY_SCHEDULE_SECRET": "fixture",
                    },
                )
                with self.assertRaisesRegex(ValueError, "completed calibration"):
                    await rnoprqose.prepare_bank(pool, config)
                # Prepare a synthetic completed calibration only in the test DB.
                async with pool.connection() as conn:
                    cursor = await conn.execute(
                        "INSERT INTO canary_calibration_runs (bank_version,healthy_model,"
                        " weak_model,repetitions,state) VALUES ('v1',%s,'weak',1,'COMPLETED')"
                        " RETURNING run_id",
                        (settings.model_id,),
                    )
                    (run_id,) = await cursor.fetchone()
                    await conn.execute(
                        "INSERT INTO canaries (canary_id,bank_version,family,prompt,"
                        " answer,normalizer,status,calibrated,metadata)"
                        " SELECT 'fixture-'||i,'v1','fixture','Reply ok '||i,'ok',"
                        " 'alnum_lower','ACTIVE',TRUE,jsonb_build_object('last_calibration_run_id',%s::bigint)"
                        " FROM generate_series(1,150) i",
                        (run_id,),
                    )
                # No provider requests are made by the startup gate.
                await rnoprqose.prepare_bank(pool, config)
            finally:
                await provider.aclose()

        rnctnteut.run_with_clean_db(self, check)


# #############################################################################
# Test_qos_service
# #############################################################################


class Test_qos_service(hunitest.TestCase):
    """
    Exercise the gateway lifespan, actual auction and checker worker together.
    """

    def _check_verdict(self, n_tasks: int, answer: str, expected: str) -> None:
        """
        Serve a contract and wait for the scheduled checker verdict.
        """

        async def check(pool: Any) -> None:
            settings = rnctnteut.get_test_settings()
            provider = rnogafapr.FakeProvider(
                {
                    "groq": rnogafapr.FakeBehavior(
                        "Groq", answer=lambda _: answer
                    ),
                }
            )
            environ = {
                **rnctnteut.SEED_ENV,
                "NOESIS_QOS_MODE": "demo",
                "NOESIS_CANARY_SCHEDULE_SECRET": "fixture-schedule",
                "NOESIS_QOS_POLL_INTERVAL_SECONDS": "0.05",
            }
            app = rnogaapp.create_app(settings, provider, environ=environ)
            buyer = {"Authorization": f"Bearer {rnctnteut.BUYER_KEY}"}
            operator = {"Authorization": f"Bearer {rnctnteut.OPERATOR_KEY}"}
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                ) as http,
            ):
                # Prepare inputs through the public market endpoints.
                ask = {
                    "n_tasks": n_tasks,
                    "seller_id": "groq",
                    "c_level": "standard",
                    "l_typical": 1,
                    "r_typical": 0.95,
                    "p_min": 2,
                }
                bid = {
                    "n_tasks": n_tasks,
                    "c_level_min": "standard",
                    "l_max": 2,
                    "r_min": 0.9,
                    "p_max": 4,
                }
                (
                    await http.post("/asks", json=ask, headers=operator)
                ).raise_for_status()
                (
                    await http.post("/bids", json=bid, headers=buyer)
                ).raise_for_status()
                rounds = await rnnpauser.clear_round(pool)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT contract_id FROM contracts WHERE round_id=%s",
                    rounds[0],
                )
                (contract_id,) = rows[0]
                # Compress only this fixture's window, retaining policy thresholds.
                async with pool.connection() as conn:
                    await conn.execute(
                        "UPDATE contracts SET window_max_seconds=2 WHERE contract_id=%s",
                        (contract_id,),
                    )
                headers = {**buyer, "X-Noesis-Contract": str(contract_id)}
                body = {
                    "model": rnonoset.DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "test inference"}],
                }
                # Run test.
                responses = await asyncio.gather(
                    *[
                        http.post(
                            "/v1/chat/completions", json=body, headers=headers
                        )
                        for _ in range(n_tasks)
                    ]
                )
                self.assertEqual(
                    [r.status_code for r in responses], [200] * n_tasks
                )
                async with asyncio.timeout(8):
                    while True:
                        view = (await http.get("/market", headers=buyer)).json()
                        contract = view["contracts"][0]
                        if contract["qos_verdict"] is not None:
                            break
                        await asyncio.sleep(0.05)
                # Check outputs: verdict, sample counts, and buyer capacity.
                self.assertEqual(contract["qos_verdict"], expected)
                self.assertEqual(contract["state"], expected)
                self.assertEqual(contract["qos_bank_version"], "demo-v1")
                self.assertEqual(contract["qos_n_requests"], n_tasks)
                self.assertEqual(contract["qos_n_canaries"], 10)
                self.assertEqual(contract["buyer_tasks_started"], n_tasks)
                self.assertEqual(contract["qos_latency_rate"], 1.0)
                self.assertEqual(
                    contract["qos_quality_rate"], float(answer == "ok")
                )
                self.assertNotIn("canary_id", contract)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*) FROM contract_verdicts WHERE contract_id=%s",
                    contract_id,
                )
                self.assertEqual(rows, [(1,)])
                # The next auction consumes the actual checker verdict.
                await rnnpauser.clear_round(pool)
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT reputation, state FROM sellers WHERE seller_id='groq'",
                )
                expected_score = {
                    "PASSED": 0.86,
                    "FAILED": 0.56,
                    "INSUFFICIENT": 0.8,
                }
                self.assertAlmostEqual(rows[0][0], expected_score[expected])
                self.assertEqual(rows[0][1], "eligible")
                events = await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*) FROM reputation_events WHERE contract_id=%s",
                    contract_id,
                )
                self.assertEqual(events, [(int(expected != "INSUFFICIENT"),)])

        rnctnteut.run_with_clean_db(self, check)

    def test1(self) -> None:
        """
        Healthy full-size contracts pass.
        """
        self._check_verdict(20, "ok", "PASSED")

    def test2(self) -> None:
        """
        Incorrect scripted canary answers fail the quality promise.
        """
        self._check_verdict(20, "wrong", "FAILED")

    def test3(self) -> None:
        """
        A small healthy contract still has insufficient buyer evidence.
        """
        self._check_verdict(1, "ok", "INSUFFICIENT")
