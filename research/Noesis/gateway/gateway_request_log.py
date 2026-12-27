"""
One `requests` row per provider call, success or failure.

The checker grades contracts only from these rows, so every call must be
logged, including timeouts and errors. Extends `PR_S1`'s request log with the
contract field required by `PR_S4`.

Import as:

import research.Noesis.gateway.gateway_request_log as rnogarelo
"""

import json
import logging
from decimal import Decimal
from typing import Optional

import psycopg_pool

import helpers.hprint as hprint

import research.Noesis.gateway.gateway_pilot as rnogapil
import research.Noesis.gateway.gateway_providers as rnogapro
import research.Noesis.gateway.gateway_routing as rnogarou

_LOG = logging.getLogger(__name__)


def is_attribution_mismatch(
    route: rnogarou.Route, result: rnogapro.ProviderResult
) -> bool:
    """
    Return whether we can't confirm the pinned provider produced this answer.

    - Answered, but by a different provider        -> mismatch
    - Answered, but OpenRouter didn't say by whom  -> mismatch (unverifiable)
    - No answer (failure)                          -> not a mismatch

    Mismatched rows are excluded from the seller's score.

    :param route: who should have answered
    :param result: what came back
    :return: whether attribution is unconfirmed
    """
    mismatch = (
        result.status == rnogapro.OK and result.served_by != route.provider_name
    )
    return mismatch


async def log_request(
    pool: psycopg_pool.AsyncConnectionPool,
    route: rnogarou.Route,
    call: rnogapro.ProviderCall,
    result: rnogapro.ProviderResult,
    *,
    is_canary: bool = False,
    canary_id: Optional[str] = None,
    canary_correct: Optional[bool] = None,
    grader_version: Optional[str] = None,
    fault_injected: bool = False,
    close_on_fulfillment: bool = False,
    event_id: Optional[int] = None,
    gateway_wait_ms: Optional[float] = None,
) -> int:
    """
    Insert one `requests` row.

    :param pool: open connection pool
    :param route: contract/seller the call was made under
    :param call: what was sent
    :param result: what came back
    :param is_canary: set by the prober (milestone 2) together with
        `canary_id` and `canary_correct`
    :param grader_version: deterministic grader version for a canary
    :param fault_injected: set when a demo fault altered this call
    :param close_on_fulfillment: close fully recorded auction contracts without QoS
    :param event_id: pilot reservation to settle with the outcome
    :param gateway_wait_ms: buyer handler entry to provider dispatch, excluding inference
    :return: the new `request_id`
    """
    _LOG.debug(hprint.to_str("route is_canary fault_injected"))
    close_when_complete = close_on_fulfillment and not is_canary
    async with pool.connection() as conn, conn.transaction():
        if close_when_complete:
            # Serialize final outcomes before counting them. The provider call
            # has already returned, so no network I/O holds this lock.
            await conn.execute(
                "SELECT contract_id FROM contracts WHERE contract_id = %s FOR UPDATE",
                (route.contract_id,),
            )
        cursor = await conn.execute(
            "INSERT INTO requests ("
            " contract_id, seller_id, pinned_provider, actual_provider,"
            " attribution_mismatch, model_requested, model_served,"
            " is_canary, canary_id, canary_correct, grader_version,"
            " prompt, completion, prompt_tokens, completion_tokens,"
            " latency_ms, status, cost_usd, fault_injected, gateway_wait_ms"
            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s,"
            "          %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "RETURNING request_id",
            (
                route.contract_id,
                route.seller_id,
                route.provider_name,
                result.served_by,
                is_attribution_mismatch(route, result),
                call.model,
                result.model_served,
                is_canary,
                canary_id,
                canary_correct,
                grader_version,
                json.dumps(call.messages)
                if is_canary or event_id is None
                else "[]",
                result.text if is_canary or event_id is None else None,
                result.prompt_tokens,
                result.completion_tokens,
                result.latency_s * 1000.0,
                result.status,
                result.cost_usd,
                fault_injected,
                gateway_wait_ms,
            ),
        )
        (request_id,) = await cursor.fetchone()
        if event_id is not None:
            actual = (
                Decimal(str(result.cost_usd)) if result.cost_reported else None
            )
            if actual is not None and (not actual.is_finite() or actual < 0):
                actual = None
            await rnogapil.settle(
                conn,
                event_id,
                request_id,
                result.status,
                actual,
                is_attribution_mismatch(route, result),
            )
        if close_when_complete:
            await conn.execute(
                "UPDATE contracts c SET state = 'CLOSED', window_end = now()"
                " WHERE c.contract_id = %s AND c.state = 'ACTIVE'"
                " AND c.buyer_tasks_started = c.n_tasks"
                " AND c.n_tasks = (SELECT count(*) FROM requests"
                " WHERE contract_id = c.contract_id AND NOT is_canary)"
                " AND EXISTS (SELECT 1 FROM rounds r WHERE r.round_id = c.round_id"
                " AND r.auction_tick IS NOT NULL)",
                (route.contract_id,),
            )
    _LOG.debug("return=%s", request_id)
    return request_id
