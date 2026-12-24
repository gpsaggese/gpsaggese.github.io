"""
Durable pilot admission and operational accounting for the shared gateway.

Import as:

import research.Noesis.gateway.gateway_pilot as rnogapil
"""

from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Mapping, Optional

import psycopg
import psycopg_pool
from psycopg.rows import dict_row

import research.Noesis.gateway.gateway_routing as rnogarou


def _amount(value: str) -> Decimal:
    """
    Validate configuration before accepting any traffic.
    """
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid pilot dollar limit") from exc
    if not amount.is_finite() or amount <= 0:
        raise ValueError("Pilot dollar limits must be finite and positive")
    return amount


async def configure(
    pool: psycopg_pool.AsyncConnectionPool,
    environ: Mapping[str, str],
    spend_cap_usd: float,
    *,
    paid: bool,
) -> Decimal:
    """
    Require explicit approval for paid service and pin limits across restarts.
    """
    required = (
        "NOESIS_SPEND_CAP_USD",
        "NOESIS_PILOT_MAX_REQUESTS",
        "NOESIS_PILOT_BUYER_MAX_REQUESTS",
        "NOESIS_PILOT_BUYER_CAP_USD",
        "NOESIS_PILOT_CALL_CAP_USD",
    )
    if paid and any(not environ.get(name) for name in required):
        raise ValueError(
            "Paid pilots require explicit global, buyer and call limits"
        )
    global_usd = _amount(str(spend_cap_usd))
    if paid and _amount(environ["NOESIS_SPEND_CAP_USD"]) != global_usd:
        raise ValueError("Configured spend cap does not match pilot approval")
    buyer_usd = _amount(
        environ.get("NOESIS_PILOT_BUYER_CAP_USD") or str(min(global_usd, 1))
    )
    call_usd = _amount(
        environ.get("NOESIS_PILOT_CALL_CAP_USD")
        or str(min(buyer_usd, Decimal("0.001")))
    )
    global_requests = int(environ.get("NOESIS_PILOT_MAX_REQUESTS") or "10000")
    buyer_requests = int(
        environ.get("NOESIS_PILOT_BUYER_MAX_REQUESTS")
        or str(min(global_requests, 1000))
    )
    if not (
        0 < buyer_requests <= global_requests
        and call_usd <= buyer_usd <= global_usd
    ):
        raise ValueError("Inconsistent pilot limits")
    policy = (
        global_requests,
        buyer_requests,
        global_usd,
        buyer_usd,
        call_usd,
        paid,
    )
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(
            "INSERT INTO pilot_policy (global_requests, buyer_requests, global_usd,"
            " buyer_usd, call_usd, paid) VALUES (%s, %s, %s, %s, %s, %s)"
            " ON CONFLICT DO NOTHING",
            policy,
        )
        cursor = await conn.execute(
            "SELECT global_requests, buyer_requests, global_usd, buyer_usd,"
            " call_usd, paid FROM pilot_policy"
        )
        if await cursor.fetchone() != policy:
            raise ValueError("Pilot policy differs from the persisted limits")
    return call_usd


async def record_event(
    pool: psycopg_pool.AsyncConnectionPool,
    event: str,
    status: str,
    *,
    buyer_id: Optional[str] = None,
    contract_id: Optional[int] = None,
) -> None:
    """
    Record only trusted identifiers and codes, never raw request data.
    """

    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO pilot_events (event, status, buyer_id, contract_id)"
            " VALUES (%s, %s, %s, %s)",
            (event, status, buyer_id, contract_id),
        )


async def record_health(
    pool: psycopg_pool.AsyncConnectionPool, service: str
) -> None:
    """
    Refresh the service's single health row, proving the database is writable.
    """

    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO pilot_events (event, status, completed_at)"
            " VALUES ('health', %s, clock_timestamp())"
            " ON CONFLICT (status) WHERE event = 'health'"
            " DO UPDATE SET completed_at = EXCLUDED.completed_at",
            (service,),
        )


async def reserve(
    pool: psycopg_pool.AsyncConnectionPool,
    route: rnogarou.Route,
    *,
    probe_id: Optional[int] = None,
) -> int:
    """
    Serialize admission across workers, releasing the lock before network I/O.
    """
    buyer = route.buyer_id if probe_id is None else None
    async with pool.connection() as conn, conn.transaction():
        cursor = await conn.execute(
            "SELECT global_requests, buyer_requests, global_usd, buyer_usd,"
            " call_usd FROM pilot_policy FOR UPDATE"
        )
        policy = await cursor.fetchone()
        if policy is None:
            raise rnogarou.RoutingError(
                503, "pilot_unconfigured", "Pilot policy missing"
            )
        global_count, buyer_count, global_usd, buyer_usd, call_usd = policy
        # Read in a separate statement after locking, so a waiting worker sees
        # the previous admission's committed reservation.
        cursor = await conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE buyer_id = %s),"
            " coalesce(sum(coalesce(actual_usd, reserved_usd)), 0),"
            " coalesce(sum(coalesce(actual_usd, reserved_usd)) FILTER (WHERE buyer_id = %s), 0),"
            " coalesce(bool_or(actual_usd > reserved_usd), false)"
            " FROM pilot_events WHERE event = 'request'",
            (buyer, buyer),
        )
        (
            total,
            personal,
            committed,
            personal_usd,
            overrun,
        ) = await cursor.fetchone()
        if overrun or total >= global_count or committed + call_usd > global_usd:
            reason = "pilot_limit_exceeded"
        elif buyer is not None and (
            personal >= buyer_count or personal_usd + call_usd > buyer_usd
        ):
            reason = "buyer_limit_exceeded"
        else:
            if buyer is not None:
                await rnogarou.admit_buyer_task(conn, buyer, route.contract_id)
            cursor = await conn.execute(
                "INSERT INTO pilot_events (event, status, buyer_id, bid_order_id,"
                " ask_order_id, round_id, contract_id, probe_id, reserved_usd)"
                " SELECT 'request', 'reserved', %s, bid_order_id, ask_order_id,"
                " round_id, contract_id, %s, %s FROM contracts WHERE contract_id = %s"
                " RETURNING event_id",
                (buyer, probe_id, call_usd, route.contract_id),
            )
            (event_id,) = await cursor.fetchone()
            return event_id
        await conn.execute(
            "INSERT INTO pilot_events (event, status, buyer_id, contract_id, probe_id)"
            " VALUES ('rejected', %s, %s, %s, %s)",
            (reason, buyer, route.contract_id, probe_id),
        )
    raise rnogarou.RoutingError(
        429, reason, "Pilot request or spend limit reached"
    )


async def settle(
    conn: psycopg.AsyncConnection,
    event_id: int,
    request_id: int,
    status: str,
    actual_usd: Optional[Decimal],
    mismatch: bool,
) -> None:
    """
    Reconcile once in the transaction that records the provider result.
    """
    cursor = await conn.execute(
        "UPDATE pilot_events SET completed_at = clock_timestamp(), request_id = %s,"
        " status = %s, actual_usd = %s, attribution_mismatch = %s"
        " WHERE event_id = %s AND event = 'request' AND request_id IS NULL",
        (request_id, status, actual_usd, mismatch, event_id),
    )
    if cursor.rowcount != 1:
        raise RuntimeError("Missing or already settled pilot reservation")


async def report(pool: psycopg_pool.AsyncConnectionPool) -> Dict[str, Any]:
    """
    Read one consistent snapshot.

    Return exact decimal dollars as strings.
    """

    async with pool.connection() as conn, conn.transaction():
        await conn.execute(
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
        )
        async with conn.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(
                "SELECT global_requests, buyer_requests, global_usd::text,"
                " buyer_usd::text, call_usd::text, paid FROM pilot_policy"
            )
            limits = await cursor.fetchone()
            await cursor.execute(
                "SELECT buyer_id, count(*) AS requests,"
                " coalesce(sum(actual_usd), 0)::text AS actual_usd,"
                " coalesce(sum(reserved_usd) FILTER (WHERE actual_usd IS NULL), 0)::text AS held_usd,"
                " count(*) FILTER (WHERE attribution_mismatch) AS mismatches,"
                " coalesce(bool_or(actual_usd > reserved_usd), false) AS overrun,"
                " grouping(buyer_id) AS is_total"
                " FROM pilot_events WHERE event = 'request'"
                " GROUP BY GROUPING SETS ((), (buyer_id)) ORDER BY is_total DESC, buyer_id"
            )
            usage = await cursor.fetchall()
            await cursor.execute(
                "SELECT event, status, count(*) AS count FROM pilot_events"
                " GROUP BY event, status ORDER BY event, status"
            )
            counts = await cursor.fetchall()
            await cursor.execute(
                "SELECT status AS service, completed_at AS last_ok_at"
                " FROM pilot_events WHERE event = 'health' ORDER BY status"
            )
            health = await cursor.fetchall()
            # Standing supply produces an unmatched round every auction tick.
            # Count those rounds without letting them bury the trade trace.
            await cursor.execute(
                "SELECT event_id, created_at, completed_at, event, status, buyer_id,"
                " bid_order_id, ask_order_id, round_id, contract_id, request_id, probe_id,"
                " reserved_usd::text, actual_usd::text, attribution_mismatch"
                " FROM pilot_events WHERE event <> 'health'"
                " AND NOT (event = 'round' AND status = 'unmatched')"
                " ORDER BY event_id DESC LIMIT 50"
            )
            events = await cursor.fetchall()
    return {
        "limits": limits,
        "usage": usage,
        "counts": counts,
        "health": health,
        "events": events,
    }
