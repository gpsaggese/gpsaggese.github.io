"""
Exercise automatic offers with scripted OpenRouter responses and PostgreSQL.
"""

import asyncio
import contextlib
import unittest.mock as umock

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.noesis_seed as rnonosee
import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp
import research.Noesis.noesis_platform.auction_service as rnnpauser
import research.Noesis.noesis_platform.supply_feed as rnplsufe


def _catalog(price="0.00000059", status=0):
    """
    Return a single configured quote and an unrelated endpoint.
    """
    return {
        "data": {
            "id": rnplsufe.DEFAULT_MODEL_ID,
            "endpoints": [
                {
                    "tag": "groq",
                    "status": status,
                    "pricing": {"prompt": price, "completion": "0.00000079"},
                },
                {
                    "tag": "unknown",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
            ],
        }
    }


class Test_openrouter_supply(hunitest.TestCase):
    """
    Verify the scheduled service and the durable reconciliation boundary.
    """

    def test1(self):
        """
        Start with an empty book and match a bid without posting an ask.
        """

        async def check(pool):
            settings = rnctnteut.get_test_settings(auction_interval_seconds=0.05)
            await rnonosee.load_seed(pool, settings, rnctnteut.SEED_ENV)
            environ = {
                **rnctnteut.SEED_ENV,
                "NOESIS_GATEWAY_FACTORY": "build_default_app",
                "NOESIS_SUPPLY_MODE": "openrouter",
                "NOESIS_SUPPLY_REFRESH_SECONDS": "0.1",
            }
            app = rnogaapp.create_app(settings, None, environ=environ)
            calls = []

            def respond(request):
                calls.append(request)
                return httpx.Response(200, json=_catalog())

            scripted = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            async with contextlib.AsyncExitStack() as stack:
                api = await stack.enter_async_context(
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://test",
                    )
                )
                with umock.patch.object(
                    httpx, "AsyncClient", return_value=scripted
                ):
                    await stack.enter_async_context(
                        app.router.lifespan_context(app)
                    )
                    headers = {"Authorization": f"Bearer {rnctnteut.BUYER_KEY}"}
                    # Wait for the initial quote before placing demand.
                    async with asyncio.timeout(5):
                        while not await rnctnteut.fetch_all(
                            pool, "SELECT order_id FROM asks"
                        ):
                            await asyncio.sleep(0.01)
                        response = await api.post(
                            "/bids",
                            headers=headers,
                            json={
                                "n_tasks": 20,
                                "c_level_min": "standard",
                                "l_max": 2,
                                "r_min": 0.9,
                                "p_max": 0.002,
                            },
                        )
                        response.raise_for_status()
                        while True:
                            view = (
                                await api.get("/market", headers=headers)
                            ).json()
                            if view["contracts"] and len(calls) >= 2:
                                break
                            await asyncio.sleep(0.01)
                    contract = view["contracts"][0]
                    self.assertEqual(
                        (contract["seller_id"], contract["n_tasks"]),
                        ("groq", 20),
                    )
                    self.assertEqual(
                        contract["bid_order_id"], response.json()["order_id"]
                    )
                    self.assertAlmostEqual(
                        contract["price"], (0.002 + 0.00079224) / 2
                    )
                    self.assertEqual(
                        calls[0].url.path,
                        f"/api/v1/models/{settings.model_id}/endpoints",
                    )
                    self.assertNotIn("Authorization", calls[0].headers)
                    rows = await rnctnteut.fetch_all(
                        pool, "SELECT n_tasks,p_min FROM asks WHERE standing"
                    )
                    self.assertEqual(rows, [(60, 0.00079224)])
            self.assertTrue(scripted.is_closed)

        rnctnteut.run_with_clean_db(self, check)

    def test2(self):
        """
        Preserve allocated capacity and manual asks across changes and outages.
        """

        async def check(pool):
            settings = rnctnteut.get_test_settings()
            await rnonosee.load_seed(pool, settings, rnctnteut.SEED_ENV)
            sellers = rnplsufe.load_seller_supply(settings.seed_path)
            response = httpx.Response(200, json=_catalog())

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _: response)
            ) as http:

                async def refresh():
                    await rnnpauser.refresh_supply(
                        pool, http, settings.model_id, sellers, 90
                    )

                await asyncio.gather(refresh(), refresh())
                async with pool.connection() as conn:
                    await conn.execute(
                        "INSERT INTO asks (seller_id,n_tasks,c_level,l_typical,r_typical,p_min)"
                        " VALUES ('groq',8,'manual',1,1,1)"
                    )
                    await conn.execute(
                        "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                        " VALUES ('buyer_1',20,'standard',2,0.9,0.002)"
                    )
                await rnnpauser.clear_round(pool)
                await refresh()
                response = httpx.Response(200, json=_catalog("0.000001"))
                await refresh()
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT n_tasks,standing,p_min FROM asks WHERE supply_expires_at IS NOT NULL ORDER BY order_id",
                )
                self.assertEqual(
                    rows, [(60, False, 0.00079224), (40, True, 0.00120224)]
                )
                response = httpx.Response(
                    200,
                    json={"data": {"id": settings.model_id, "endpoints": []}},
                )
                await refresh()
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT c_level FROM asks WHERE standing"
                )
                self.assertEqual(rows, [("manual",)])
                response = httpx.Response(200, json=_catalog())
                await refresh()
                response = httpx.Response(200, json=_catalog(status=1))
                await refresh()
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT c_level FROM asks WHERE standing"
                )
                self.assertEqual(rows, [("manual",)])
                response = httpx.Response(200, json=_catalog())
                await refresh()
                response = httpx.Response(
                    200, json={"data": {"id": "other", "endpoints": []}}
                )
                with self.assertRaises(ValueError):
                    await refresh()
                response = httpx.Response(503)
                with self.assertRaises(httpx.HTTPStatusError):
                    await refresh()
                async with pool.connection() as conn:
                    await conn.execute(
                        "UPDATE asks SET supply_expires_at=now()-interval '1 second'"
                        " WHERE supply_expires_at IS NOT NULL AND standing"
                    )
                    await conn.execute(
                        "INSERT INTO bids (account_id,n_tasks,c_level_min,l_max,r_min,p_max)"
                        " VALUES ('buyer_1',10,'standard',2,0.9,0.002)"
                    )
                await rnnpauser.clear_round(pool)
                rows = await rnctnteut.fetch_all(
                    pool, "SELECT n_tasks FROM contracts"
                )
                self.assertEqual(rows, [(20,)])
                response = httpx.Response(200, json=_catalog())
                await refresh()
                rows = await rnctnteut.fetch_all(
                    pool,
                    "SELECT c_level FROM asks WHERE standing ORDER BY c_level",
                )
                self.assertEqual(rows, [("manual",), ("standard",)])

        rnctnteut.run_with_clean_db(self, check)
