"""
Schedule and persist auction rounds on the shared PostgreSQL order book.

Import as:

import research.Noesis.noesis_platform.auction_service as rnnpauser
"""

import asyncio
import logging
from typing import Dict, List

import psycopg
import psycopg_pool

import research.Noesis.market.batch_call_auction as rnbacaau
import research.Noesis.market.compatible_auction as rnmcoau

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
                key: ask for key, ask in asks.items() if ask.c_level == tier
            }
            round_id = await _store_tier(conn, tier, tier_bids, tier_asks)
            round_ids.append(round_id)
    _LOG.debug("return=%s", round_ids)
    return round_ids


async def _store_tier(
    conn: psycopg.AsyncConnection,
    tier: str,
    bids: Dict[int, rnbacaau.Bid],
    asks: Dict[int, rnbacaau.Ask],
) -> int:
    """
    Persist the clearing of one tier within the caller's transaction.

    :return: new round id
    """
    clearing = rnmcoau.clear_tier(bids, asks)
    matched = sum(fill.n_tasks for fill in clearing.fills)
    cursor = await conn.execute(
        "INSERT INTO rounds (tier, cleared_at, clearing_price,"
        " matched_n_tasks, unfilled_bid_n_tasks, unfilled_ask_n_tasks)"
        " VALUES (%s, now(), %s, %s, %s, %s) RETURNING round_id",
        (
            tier,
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
    return round_id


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
