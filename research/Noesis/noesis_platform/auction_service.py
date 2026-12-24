"""
Schedule and persist auction rounds on the shared PostgreSQL order book.

Import as:

import research.Noesis.noesis_platform.auction_service as rnnpauser
"""

import asyncio
import logging
from typing import Dict, List, Set, Tuple

import httpx
import psycopg
import psycopg_pool

import research.Noesis.market.batch_call_auction as rnbacaau
import research.Noesis.market.compatible_auction as rnmcoau
import research.Noesis.market.reputation_feedback as rnmrefe
import research.Noesis.market.supply_adapter as rnmasuad
import research.Noesis.noesis_platform.supply_feed as rnplsufe

_LOG = logging.getLogger(__name__)

# Serialize all clearing transactions in this database.
_AUCTION_LOCK = 6245810


# #############################################################################
# Database clearing
# #############################################################################


async def clear_round(pool: psycopg_pool.AsyncConnectionPool) -> List[int]:
    """
    Atomically clear the pending orders and store the resulting contracts.

    :param pool: shared PostgreSQL connection pool
    :return: persisted round ids, one per tier with pending orders
    """
    round_ids: List[int] = []
    async with pool.connection() as conn, conn.transaction():
        # One snapshot prevents orders submitted mid-round entering it.
        await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cursor = await conn.execute(
            "SELECT pg_try_advisory_xact_lock(%s)", (_AUCTION_LOCK,)
        )
        if not (await cursor.fetchone())[0]:
            return round_ids
        # A stopped or failing feed cannot leave stale supply tradeable.
        await conn.execute(
            "UPDATE asks SET standing = FALSE"
            " WHERE standing AND supply_expires_at <= now()"
        )
        tick = await rnmrefe.advance_reputation(conn)
        cursor = await conn.execute(
            "SELECT seller_id FROM sellers WHERE state = 'probation'"
        )
        probation = {row[0] for row in await cursor.fetchall()}
        used_probation: Set[str] = set()
        # Load the exact order identities and original buyer terms.
        cursor = await conn.execute(
            "SELECT order_id, account_id, n_tasks, c_level_min, l_max,"
            " r_min, p_max FROM bids WHERE round_id IS NULL ORDER BY order_id"
        )
        bids = {
            row[0]: rnbacaau.Bid(*row[1:]) for row in await cursor.fetchall()
        }
        # Subtract prior allocations while retaining the original ask row.
        cursor = await conn.execute(
            "SELECT a.order_id, a.seller_id,"
            " a.n_tasks - COALESCE(SUM(c.n_tasks), 0),"
            " a.c_level, a.l_typical, a.r_typical, a.p_min"
            " FROM asks a JOIN sellers s ON s.seller_id = a.seller_id"
            " LEFT JOIN contracts c ON c.ask_order_id = a.order_id"
            " WHERE a.standing AND s.state <> 'blocked'"
            " GROUP BY a.order_id ORDER BY a.order_id"
        )
        asks = {
            row[0]: rnbacaau.Ask(*row[1:])
            for row in await cursor.fetchall()
            if row[2] > 0
        }
        # Persist one result per tier in the same transaction.
        tiers = sorted(
            {bid.c_level_min for bid in bids.values()}
            | {ask.c_level for ask in asks.values()}
        )
        for tier in tiers:
            tier_bids = {
                key: bid for key, bid in bids.items() if bid.c_level_min == tier
            }
            tier_asks = {
                key: ask
                for key, ask in asks.items()
                if ask.c_level == tier and ask.seller_id not in used_probation
            }
            round_id, filled_probation = await _store_tier(
                conn, tier, tier_bids, tier_asks, tick, probation
            )
            used_probation.update(filled_probation)
            round_ids.append(round_id)
    _LOG.debug("return=%s", round_ids)
    return round_ids


async def _store_tier(
    conn: psycopg.AsyncConnection,
    tier: str,
    bids: Dict[int, rnbacaau.Bid],
    asks: Dict[int, rnbacaau.Ask],
    tick: int,
    probation: Set[str],
) -> Tuple[int, Set[str]]:
    """
    Persist the clearing of one tier within the caller's transaction.

    :return: new round id and matched probation sellers
    """
    clearing = rnmcoau.clear_tier(bids, asks, probation)
    matched = sum(fill.n_tasks for fill in clearing.fills)
    cursor = await conn.execute(
        "INSERT INTO rounds (tier, auction_tick, cleared_at, clearing_price,"
        " matched_n_tasks, unfilled_bid_n_tasks, unfilled_ask_n_tasks)"
        " VALUES (%s, %s, now(), %s, %s, %s, %s) RETURNING round_id",
        (
            tier,
            tick,
            clearing.price,
            matched,
            sum(bid.n_tasks for bid in bids.values()) - matched,
            sum(ask.n_tasks for ask in asks.values()) - matched,
        ),
    )
    (round_id,) = await cursor.fetchone()
    # Expire all bids processed in the round, regardless of allocation.
    await conn.execute(
        "UPDATE bids SET round_id = %s WHERE order_id = ANY(%s)",
        (round_id, list(bids)),
    )
    remaining = {key: ask.n_tasks for key, ask in asks.items()}
    # Keep source order ids and the exact buyer terms in each contract.
    for fill in clearing.fills:
        bid = bids[fill.bid_id]
        ask = asks[fill.ask_id]
        await conn.execute(
            "INSERT INTO contracts (round_id, bid_order_id, ask_order_id,"
            " buyer_account_id, seller_id, n_tasks, c_level, l_max, r_min,"
            " price) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                round_id,
                fill.bid_id,
                fill.ask_id,
                bid.buyer_id,
                ask.seller_id,
                fill.n_tasks,
                tier,
                bid.l_max,
                bid.r_min,
                clearing.price,
            ),
        )
        remaining[fill.ask_id] -= fill.n_tasks
    # Exhausted offers leave the book; partial offers keep their identity.
    exhausted = [key for key, quantity in remaining.items() if quantity == 0]
    await conn.execute(
        "UPDATE asks SET standing = FALSE WHERE order_id = ANY(%s)",
        (exhausted,),
    )
    return round_id, {
        asks[fill.ask_id].seller_id for fill in clearing.fills
    } & probation


# #############################################################################
# OpenRouter supply
# #############################################################################


async def refresh_supply(
    pool: psycopg_pool.AsyncConnectionPool,
    http: httpx.AsyncClient,
    model_id: str,
    sellers: List[rnmasuad.SellerSupply],
    ttl_seconds: float,
) -> None:
    """
    Reconcile one public catalog snapshot with the shared order book.

    Fetch before taking the clearing lock. An invalid response leaves the
    existing expiry untouched, while a valid empty catalog withdraws supply.
    """
    catalog = await rnplsufe.fetch_public_catalog(http, model_id)
    quotes = rnmasuad.parse_endpoint_quotes(catalog)
    offers = rnmasuad.build_asks(
        quotes,
        sellers,
        n_tasks=rnplsufe.DEFAULT_N_TASKS,
        c_level=rnplsufe.DEFAULT_C_LEVEL,
    )
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_AUCTION_LOCK,))
        cursor = await conn.execute(
            "SELECT seller_id, provider_slug FROM sellers WHERE model_id = %s",
            (model_id,),
        )
        routes = dict(await cursor.fetchall())
        configured = {
            seller.seller_id: seller.provider_slug for seller in sellers
        }
        desired = {
            ask.seller_id: ask
            for ask in offers
            if routes.get(ask.seller_id) == configured[ask.seller_id]
        }
        cursor = await conn.execute(
            "SELECT a.seller_id, a.order_id, a.c_level, a.l_typical, a.r_typical,"
            " a.p_min, a.n_tasks - COALESCE(SUM(c.n_tasks), 0)"
            " FROM asks a LEFT JOIN contracts c ON c.ask_order_id = a.order_id"
            " WHERE a.standing AND a.supply_expires_at IS NOT NULL"
            " GROUP BY a.order_id"
        )
        for (
            seller_id,
            order_id,
            tier,
            latency,
            reliability,
            price,
            remaining,
        ) in await cursor.fetchall():
            ask = desired.get(seller_id)
            if ask and (tier, latency, reliability, price) == (
                ask.c_level,
                ask.l_typical,
                ask.r_typical,
                ask.p_min,
            ):
                await conn.execute(
                    "UPDATE asks SET supply_expires_at = now() + make_interval(secs => %s)"
                    " WHERE order_id = %s",
                    (ttl_seconds, order_id),
                )
                del desired[seller_id]
                continue
            await conn.execute(
                "UPDATE asks SET standing = FALSE WHERE order_id = %s",
                (order_id,),
            )
            if ask:
                # An old contract keeps its original ask and price. Only the
                # unallocated part of this lot moves to the replacement.
                ask.n_tasks = remaining
        for ask in desired.values():
            if ask.n_tasks <= 0:
                continue
            await conn.execute(
                "INSERT INTO asks (seller_id, n_tasks, c_level, l_typical,"
                " r_typical, p_min, supply_expires_at)"
                " VALUES (%s, %s, %s, %s, %s, %s, now() + make_interval(secs => %s))",
                (
                    ask.seller_id,
                    ask.n_tasks,
                    ask.c_level,
                    ask.l_typical,
                    ask.r_typical,
                    ask.p_min,
                    ttl_seconds,
                ),
            )


async def run_supply(
    pool: psycopg_pool.AsyncConnectionPool,
    model_id: str,
    seed_path: str,
    interval_seconds: float,
) -> None:
    """
    Refresh independently of the auction clock and retry on the next interval.
    """
    sellers = rnplsufe.load_seller_supply(seed_path)
    async with httpx.AsyncClient(timeout=5.0) as http:
        while True:
            try:
                await refresh_supply(
                    pool, http, model_id, sellers, 3 * interval_seconds
                )
            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                AttributeError,
                AssertionError,
                psycopg.Error,
                psycopg_pool.PoolTimeout,
            ):
                _LOG.exception(
                    "Supply refresh failed; retrying at the next interval"
                )
            await asyncio.sleep(interval_seconds)


# #############################################################################
# Scheduler
# #############################################################################


async def run_scheduler(
    pool: psycopg_pool.AsyncConnectionPool, interval_seconds: float
) -> None:
    """
    Clear the order book periodically until the caller cancels the task.

    :param pool: shared PostgreSQL connection pool
    :param interval_seconds: delay between round attempts
    """
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await clear_round(pool)
        except (psycopg.Error, psycopg_pool.PoolTimeout):
            # Transient database errors roll back the entire round.
            _LOG.exception("Auction round failed; retrying at the next tick")
