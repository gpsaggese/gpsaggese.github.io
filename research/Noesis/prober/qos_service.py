"""
Configure the contract-monitoring worker for the gateway service.

Import as:

import research.Noesis.prober.qos_service as rnoprqose
"""

import asyncio
import dataclasses
import logging
import math
from typing import Mapping, Optional

import psycopg_pool

import research.Noesis.checker.checker_canaries as rnochcan
import research.Noesis.checker.checker_models as rnochmod
import research.Noesis.checker.checker_store as rnochsto
import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.gateway.gateway_fake_provider as rnogafapr
import research.Noesis.gateway.gateway_faults as rnogafau
import research.Noesis.gateway.gateway_openrouter as rnogaope
import research.Noesis.gateway.gateway_providers as rnogapro
import research.Noesis.prober.prober_worker as rnoprwor

_LOG = logging.getLogger(__name__)
_DEMO_BANK = "demo-v1"
_LIVE_MINIMUM = 150


# #############################################################################
# Runtime configuration
# #############################################################################


@dataclasses.dataclass(frozen=True)
class QoSConfig:
    """
    Store the explicit monitoring mode and worker configuration.
    """

    mode: str
    policy: rnochmod.ProbePolicy
    schedule_secret: str = dataclasses.field(repr=False)
    poll_interval_s: float


class LoggingVerdictSink:
    """
    Log actionable report identifiers without retaining reports in memory.
    """

    async def publish(self, report: rnochmod.VerdictReport) -> None:
        """
        Report the verdict already persisted by the checker.
        """
        _LOG.info(
            "Contract '%s' seller '%s' verdict '%s'",
            report.contract_id,
            report.seller_id,
            report.verdict.value,
        )


def load_qos_config(
    settings: rnonoset.Settings,
    provider: rnogapro.Provider,
    environ: Mapping[str, str],
) -> Optional[QoSConfig]:
    """
    Validate the opt-in monitoring mode and provider before starting the worker.

    :return: runtime configuration, or None when monitoring is off
    """
    mode = environ.get("NOESIS_QOS_MODE", "off")
    if mode == "off":
        return None
    if mode == "demo":
        if not isinstance(provider, rnogafapr.FakeProvider):
            raise ValueError("QoS demo mode requires a fake provider")
        bank = _DEMO_BANK
    elif mode == "live":
        if not isinstance(provider, rnogaope.OpenRouterProvider):
            raise ValueError("QoS live mode requires the OpenRouter provider")
        bank = environ.get("NOESIS_QOS_BANK_VERSION", "v1")
        if bank == _DEMO_BANK:
            raise ValueError("QoS live mode cannot use the scripted demo bank")
    else:
        raise ValueError("NOESIS_QOS_MODE must be off, demo, or live")
    # Reject missing secrets and invalid timing rather than silently probing.
    secret = environ.get("NOESIS_CANARY_SCHEDULE_SECRET", "")
    if not secret:
        raise ValueError("NOESIS_CANARY_SCHEDULE_SECRET is required for QoS")
    interval = float(environ.get("NOESIS_QOS_POLL_INTERVAL_SECONDS", "1"))
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(
            "NOESIS_QOS_POLL_INTERVAL_SECONDS must be finite and positive"
        )
    policy = rnochmod.ProbePolicy(
        bank_version=bank,
        model_id=settings.model_id,
        max_tokens=min(64, settings.max_tokens_cap),
        timeout_multiplier=settings.timeout_multiplier,
        max_concurrency=int(
            environ.get("NOESIS_QOS_MAX_CONCURRENT_PROBES", "8")
        ),
    )
    return QoSConfig(mode, policy, secret, interval)


# #############################################################################
# Bank preparation
# #############################################################################


async def prepare_bank(
    pool: psycopg_pool.AsyncConnectionPool, config: QoSConfig
) -> None:
    """
    Check the activated live bank or install isolated scripted demo canaries.

    :param pool: shared gateway database pool
    :param config: validated worker configuration
    """
    bank = config.policy.bank_version
    async with pool.connection() as conn:
        if config.mode == "demo":
            # These fixtures are intentionally uncalibrated and versioned
            # separately. Only the scripted provider can use this mode.
            await conn.execute(
                "INSERT INTO canaries (canary_id, bank_version, family,"
                " prompt, answer, normalizer, status, calibrated)"
                " SELECT 'demo-probe-' || i, %s, 'demo',"
                " 'Reply with ok. Scripted fixture ' || i,"
                " 'ok', 'alnum_lower', 'ACTIVE', FALSE"
                " FROM generate_series(1, 10) i ON CONFLICT DO NOTHING",
                (bank,),
            )
        else:
            # Tie every active canary to the completed calibration run for
            # this bank and the advertised healthy model.
            cursor = await conn.execute(
                "SELECT COUNT(*), COUNT(r.run_id), COUNT(DISTINCT r.run_id)"
                " FROM canaries c LEFT JOIN canary_calibration_runs r"
                " ON r.run_id::text = c.metadata->>'last_calibration_run_id'"
                " AND r.bank_version = c.bank_version"
                " AND r.state = 'COMPLETED' AND r.healthy_model = %s"
                " AND c.calibrated"
                " WHERE c.bank_version = %s AND c.status = 'ACTIVE'",
                (config.policy.model_id, bank),
            )
            total, calibrated, runs = await cursor.fetchone()
            if total < _LIVE_MINIMUM or total != calibrated or runs != 1:
                raise ValueError(
                    "QoS live mode requires one completed calibration with at"
                    " least 150 active canaries for the configured model"
                )
    canaries = await rnochsto.load_active_canaries(pool, bank)
    errors = rnochcan.validate_bank(canaries)
    if errors or len(canaries) < 10:
        raise ValueError("QoS bank is invalid or has fewer than 10 canaries")
    _LOG.info(
        "QoS mode '%s' bank '%s' canaries=%s", config.mode, bank, len(canaries)
    )


# #############################################################################
# Service worker
# #############################################################################


async def run_qos_service(
    pool: psycopg_pool.AsyncConnectionPool,
    provider: rnogapro.Provider,
    faults: rnogafau.FaultRegistry,
    config: QoSConfig,
    stop_event: asyncio.Event,
) -> None:
    """
    Run the existing probe and checker worker using gateway resources.
    """
    await rnoprwor.run_probe_worker(
        pool,
        provider,
        faults,
        config.policy,
        config.schedule_secret,
        stop_event,
        sink=LoggingVerdictSink(),
        poll_interval_s=config.poll_interval_s,
    )
