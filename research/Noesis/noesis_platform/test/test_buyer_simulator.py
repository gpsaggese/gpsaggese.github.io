"""
Test the automated buyer workload against the real service boundaries.
"""

import contextlib

import httpx
import pydantic

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.noesis_platform.buyer_simulator as rnnbusim


class Test_simulator_config(hunitest.TestCase):
    """
    Reject invalid schedules and demand distributions before contacting APIs.
    """

    def test1(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            rnnbusim.BuyerProfile(
                account_id="buyer", key_env="BUYER", min_tasks=40, max_tasks=20
            )
        with self.assertRaises(pydantic.ValidationError):
            rnnbusim.SimulatorConfig(
                buyers=[{"account_id": "buyer", "key_env": "BUYER"}],
                prompts=["hello"],
                duration_seconds=4,
                faults=[
                    {
                        "seller_id": "groq",
                        "start_seconds": 3,
                        "duration_seconds": 2,
                        "extra_latency_s": 1,
                    }
                ],
            )


class Test_buyer_simulator(hunitest.TestCase):
    """
    Submit bids, discover matches, and serve them through the actual gateway.
    """

    def test1(self) -> None:
        async def check(pool) -> None:
            settings = rnctnteut.get_test_settings(auction_interval_seconds=0.05)
            provider = rnogafapr.FakeProvider(
                {"groq": rnogafapr.FakeBehavior("Groq")}
            )
            gateway = rnogaapp.create_app(
                settings, provider, environ=rnctnteut.SEED_ENV
            )
            api = rnogaapp.create_app(settings, None, environ=rnctnteut.SEED_ENV)
            async with contextlib.AsyncExitStack() as stack:
                await stack.enter_async_context(
                    gateway.router.lifespan_context(gateway)
                )
                await stack.enter_async_context(api.router.lifespan_context(api))
                await rnctnteut.add_account(
                    pool, "buyer_2", "buyer", "fixture-buyer-two"
                )
                unrelated = await rnctnteut.add_contract(
                    pool, "buyer_1", "groq", state="PENDING"
                )
                async with pool.connection() as conn:
                    await conn.execute("UPDATE asks SET standing=FALSE")
                    await conn.execute(
                        "UPDATE bids b SET round_id=c.round_id FROM contracts c"
                        " WHERE b.order_id=c.bid_order_id AND c.contract_id=%s",
                        (unrelated,),
                    )
                config = rnnbusim.SimulatorConfig(
                    duration_seconds=4,
                    bid_interval_seconds=2,
                    poll_interval_seconds=0.02,
                    request_interval_seconds=0.005,
                    max_buyer_calls=40,
                    max_concurrency=2,
                    buyers=[
                        {
                            "account_id": "buyer_1",
                            "key_env": "NOESIS_BUYER_1_KEY",
                            "min_tasks": 20,
                            "max_tasks": 20,
                        },
                        {
                            "account_id": "buyer_2",
                            "key_env": "FIXTURE_BUYER_2_KEY",
                            "min_tasks": 20,
                            "max_tasks": 20,
                        },
                    ],
                    asks=[
                        {
                            "seller_id": "groq",
                            "n_tasks": 100,
                            "c_level": "standard",
                            "l_typical": 1,
                            "r_typical": 0.95,
                            "p_min": 0.001,
                        }
                    ],
                    prompts=["Give an example of a prime number."],
                    faults=[
                        {
                            "seller_id": "groq",
                            "start_seconds": 0,
                            "duration_seconds": 3,
                            "extra_latency_s": 0.01,
                        }
                    ],
                )
                summary = await rnnbusim.run_simulator(
                    config,
                    "http://api",
                    "http://gateway",
                    {
                        **rnctnteut.SEED_ENV,
                        "FIXTURE_BUYER_2_KEY": "fixture-buyer-two",
                    },
                    api_transport=httpx.ASGITransport(app=api),
                    gateway_transport=httpx.ASGITransport(app=gateway),
                )
                self.assertEqual(
                    (summary.bids, summary.asks, summary.contracts), (2, 1, 2)
                )
                self.assertEqual(
                    (summary.attempted, summary.succeeded, summary.failed),
                    (40, 40, 0),
                )
                self.assertEqual(summary.faults, 1)
                self.assertEqual(gateway.state.faults.all(), {})
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT buyer_account_id, buyer_tasks_started, state FROM contracts WHERE contract_id <> %s ORDER BY buyer_account_id",
                    unrelated,
                )
                self.assertEqual(
                    rows, [("buyer_1", 20, "CLOSED"), ("buyer_2", 20, "CLOSED")]
                )
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT buyer_tasks_started FROM contracts WHERE contract_id=%s",
                    unrelated,
                )
                self.assertEqual(rows, [(0,)])
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT count(*), count(*) FILTER (WHERE fault_injected) FROM requests",
                )
                self.assertEqual(rows, [(40, 40)])

        rnctnteut.run_with_clean_db(self, check)
