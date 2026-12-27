"""
Build the Noesis gateway server.

Run the real server (OpenRouter-backed) from the repo root with:

> uvicorn research.Noesis.gateway.gateway_app:build_default_app --factory --port 8000

For setup and the overall design see `research/Noesis/docs/09-onboarding.md` and
`research/Noesis/docs/02.1-design.gateway.md`.

Import as:

import research.Noesis.gateway.gateway_app as rnogaapp
"""

import asyncio
import contextlib
import functools
import logging
import math
import os
from collections.abc import AsyncIterator, Mapping
from typing import Optional

import fastapi
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import helpers.hdbg as hdbg

import research.Noesis.common.noesis_db as rnonodb
import research.Noesis.common.noesis_seed as rnonosee
import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.gateway.gateway_api as rnogaapi
import research.Noesis.gateway.gateway_faults as rnogafau
import research.Noesis.gateway.gateway_openrouter as rnogaope
import research.Noesis.gateway.gateway_pilot as rnogapil
import research.Noesis.gateway.gateway_providers as rnogapro
import research.Noesis.gateway.gateway_routing as rnogarou
import research.Noesis.noesis_platform.auction_service as rnnpauser
import research.Noesis.noesis_platform.market_page as rnnpmapa
import research.Noesis.noesis_platform.market_view as rnnpmavi
import research.Noesis.noesis_platform.order_api as rnorder
import research.Noesis.prober.qos_service as rnoprqose

_LOG = logging.getLogger(__name__)


def create_app(
    settings: rnonoset.Settings,
    provider: Optional[rnogapro.Provider],
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> fastapi.FastAPI:
    """
    Build the gateway app.

    On startup: connect to Postgres, apply migrations, load seed data.
    On shutdown: close the pool and the provider.

    :param settings: gateway configuration
    :param provider: real (`OpenRouterProvider`) or fake provider; `None`
        for the standalone order API
    :param environ: where seed API-key env vars are read
        - Default: `research/Noesis/.env` overlaid with `os.environ`
    :return: the app, ready for `uvicorn`
    """
    if environ is None:
        dotenv_path = os.path.join(rnonoset.NOESIS_DIR, ".env")
        environ = {**rnonoset.read_dotenv(dotenv_path), **os.environ}

    @contextlib.asynccontextmanager
    async def lifespan(app: fastapi.FastAPI) -> AsyncIterator[None]:
        pool = await rnonodb.connect(settings.database_url)
        scheduler = None
        supply_task = None
        qos_task = None
        dispatcher = None
        qos_stop = asyncio.Event()
        try:
            if provider is not None:
                applied = await rnonodb.apply_migrations(pool)
                seeded = await rnonosee.load_seed(pool, settings, environ)
                _LOG.info("Startup: migrations=%s seed=%s", applied, seeded)
                paid = isinstance(provider, rnogaope.OpenRouterProvider)
                call_cap = await rnogapil.configure(
                    pool, environ, settings.spend_cap_usd, paid=paid
                )
                if paid:
                    provider.set_pilot_cap(call_cap)
                # Validate the selected bank before admitting live traffic.
                qos_config = rnoprqose.load_qos_config(
                    settings, provider, environ
                )
                app.state.close_on_fulfillment = qos_config is None
                app.state.admit_buyer = functools.partial(rnogapil.reserve, pool)
                if qos_config is not None:
                    await rnoprqose.prepare_bank(pool, qos_config)
                    dispatcher = qos_config.create_dispatcher()
                    app.state.admit_buyer = functools.partial(
                        rnoprqose.admit_with_probes,
                        pool,
                        provider,
                        app.state.faults,
                        qos_config,
                        dispatcher,
                        asyncio.Lock(),
                    )
                    qos_task = asyncio.create_task(
                        rnoprqose.run_qos_service(
                            pool,
                            provider,
                            app.state.faults,
                            qos_config,
                            qos_stop,
                            dispatcher,
                        )
                    )
            app.state.probe_dispatcher = dispatcher
            app.state.pool = pool
            app.state.provider = provider
            app.state.settings = settings
            app.state.gateway_url = environ.get(
                "NOESIS_GATEWAY_URL", "http://127.0.0.1:8001/v1"
            )
            app.state.qos_enabled = (
                environ.get("NOESIS_QOS_MODE", "off") != "off"
            )
            # Only the order service owns the auction clock.
            if provider is None:
                mode = environ.get("NOESIS_SUPPLY_MODE", "off")
                if mode == "openrouter":
                    if (
                        environ.get("NOESIS_GATEWAY_FACTORY")
                        != "build_default_app"
                    ):
                        raise ValueError(
                            "OpenRouter supply requires build_default_app"
                        )
                    interval = float(
                        environ.get("NOESIS_SUPPLY_REFRESH_SECONDS", "30")
                    )
                    if not math.isfinite(interval) or interval <= 0:
                        raise ValueError(
                            "Supply refresh interval must be finite and positive"
                        )
                    supply_task = asyncio.create_task(
                        rnnpauser.run_supply(
                            pool, settings.model_id, settings.seed_path, interval
                        )
                    )
                elif mode == "off":
                    # Do not advertise live offers when switching to a demo.
                    async with pool.connection() as conn:
                        await conn.execute(
                            "UPDATE asks SET standing = FALSE"
                            " WHERE standing AND supply_expires_at IS NOT NULL"
                        )
                else:
                    raise ValueError(
                        "NOESIS_SUPPLY_MODE must be off or openrouter"
                    )
                scheduler = asyncio.create_task(
                    rnnpauser.run_scheduler(
                        pool, settings.auction_interval_seconds
                    )
                )
            service = "gateway" if provider is not None else "order_api"
            await rnogapil.record_event(pool, service, "started")
            yield
        finally:
            # Allow the current probe/checker cycle to finish before closing I/O.
            if qos_task is not None:
                qos_stop.set()
                await qos_task
            if dispatcher is not None:
                await dispatcher.drain()
            # Finish cancelling background tasks before closing their pool.
            for task in (scheduler, supply_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            # Release the DB and HTTP connections even if startup failed.
            await pool.close()
            aclose = getattr(provider, "aclose", None)
            if aclose is not None:
                await aclose()

    title = "Noesis gateway" if provider is not None else "Noesis order API"
    app = fastapi.FastAPI(title=title, lifespan=lifespan)
    # Demo fault switches (in memory; off until an operator sets one).
    app.state.faults = rnogafau.FaultRegistry()

    @app.exception_handler(rnogarou.RoutingError)
    async def _routing_error(
        request: fastapi.Request, exc: rnogarou.RoutingError
    ) -> JSONResponse:
        # One place turns auth/contract/admin errors into OpenAI-style errors,
        # like `platform_api.create_app()` does for `AssertionError`.
        if exc.code not in ("pilot_limit_exceeded", "buyer_limit_exceeded"):
            await rnogapil.record_event(
                request.app.state.pool,
                "rejected",
                exc.code,
                buyer_id=getattr(request.state, "buyer_id", None),
                contract_id=getattr(request.state, "contract_id", None),
            )
        return rnogaapi.error_response(exc.http_status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(
        request: fastapi.Request, exc: RequestValidationError
    ) -> JSONResponse:
        # OpenAI-style 400 instead of FastAPI's default 422.
        await rnogapil.record_event(
            request.app.state.pool, "rejected", "invalid_request"
        )
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return rnogaapi.error_response(
            400,
            "invalid_request",
            f"{where}: {first.get('msg', 'invalid request')}",
        )

    app.include_router(rnogaapi.build_health_router())
    app.include_router(rnogaapi.build_pilot_router())
    if provider is not None:
        app.include_router(rnogaapi.build_router())
    else:
        app.include_router(rnnpmapa.build_router())
    app.include_router(rnorder.build_router())
    app.include_router(rnnpmavi.build_router())
    return app


def build_order_app() -> fastapi.FastAPI:
    """
    Serve order submission after the gateway initializes the shared schema.

    :return: the standalone order API
    """
    return create_app(rnonoset.load_settings(), None)


def build_demo_gateway() -> fastapi.FastAPI:
    """
    Run the local Compose demo with scripted Groq and Together endpoints.

    Two sellers let the auction move orders when one of them is blocked.

    :return: the gateway app using a fake provider
    """
    from research.Noesis.gateway.gateway_fake_provider import (
        FakeBehavior,
        FakeProvider,
    )

    return create_app(
        rnonoset.load_settings(
            environ={
                k: v
                for k, v in os.environ.items()
                if k != "NOESIS_SPEND_CAP_USD" or v
            }
        ),
        FakeProvider(
            {
                "groq": FakeBehavior("Groq"),
                "together": FakeBehavior("Together"),
            }
        ),
    )


def build_default_app() -> fastapi.FastAPI:
    """
    Build the real server: settings from `.env`, OpenRouter as the provider.

    :return: the app
    """
    logging.basicConfig(level=logging.INFO)
    settings = rnonoset.load_settings()
    hdbg.dassert_ne(
        settings.openrouter_api_key,
        "",
        "OPENROUTER_API_KEY is required to run the gateway; see env.example",
    )
    provider = rnogaope.OpenRouterProvider(settings.openrouter_api_key)
    app = create_app(settings, provider)
    return app
