"""
Read the market back from the gateway database: orders, rounds, and contracts.

The caller's key decides what it sees: a buyer gets its own bids and contracts,
the operator gets everything. Asks and other buyers' bids are never shown to a
buyer, since a party that sees pending orders can undercut them.

Import as:

import research.Noesis.noesis_platform.market_view as rnnpmavi
"""

import datetime
import logging
from typing import Any, List, Optional

import fastapi
import psycopg
import psycopg.rows as psyrows
import pydantic

import helpers.hprint as hprint

import research.Noesis.gateway.gateway_routing as rnogarou

_LOG = logging.getLogger(__name__)

# Rows returned per table, newest first.
_MAX_ROWS = 50


# #############################################################################
# Response body
# #############################################################################


class AccountView(pydantic.BaseModel):
    """
    The authenticated caller.
    """

    account_id: str
    kind: str


class BidView(pydantic.BaseModel):
    """
    One bid; `round_id` is `None` until an auction round processes it.
    """

    order_id: int
    account_id: str
    n_tasks: int
    c_level_min: str
    l_max: float
    r_min: float
    p_max: float
    submitted_at: datetime.datetime
    round_id: Optional[int]


class AskView(pydantic.BaseModel):
    """
    One ask; `standing` asks stay in the book for the next round.
    """

    order_id: int
    seller_id: str
    n_tasks: int
    c_level: str
    l_typical: float
    r_typical: float
    p_min: float
    submitted_at: datetime.datetime
    standing: bool
    remaining_n_tasks: int


class RoundView(pydantic.BaseModel):
    """
    One auction round; `clearing_price` is `None` when nothing traded.
    """

    round_id: int
    tier: str
    started_at: datetime.datetime
    cleared_at: Optional[datetime.datetime]
    clearing_price: Optional[float]
    matched_n_tasks: int
    unfilled_bid_n_tasks: int
    unfilled_ask_n_tasks: int


class ContractView(pydantic.BaseModel):
    """
    One contract between a buyer and a seller.
    """

    contract_id: int
    bid_order_id: int
    round_id: int
    buyer_account_id: str
    seller_id: str
    n_tasks: int
    buyer_tasks_started: int
    c_level: str
    l_max: float
    r_min: float
    price: float
    state: str
    qos_verdict: Optional[str]
    qos_latency_rate: Optional[float]
    qos_quality_rate: Optional[float]
    qos_n_requests: Optional[int]
    qos_n_canaries: Optional[int]
    qos_bank_version: Optional[str]
    qos_reason: Optional[str]


class MarketView(pydantic.BaseModel):
    """
    What one caller sees of the market.

    `asks` and `seller_ids` are `None` for a buyer: hidden, not empty.
    """

    account: AccountView
    bids: List[BidView]
    asks: Optional[List[AskView]]
    seller_ids: Optional[List[str]]
    rounds: List[RoundView]
    contracts: List[ContractView]
    # Longest a table can be: one with this many rows may have been cut.
    max_rows: int = _MAX_ROWS


# #############################################################################
# Queries
# #############################################################################


async def _fetch(
    conn: psycopg.AsyncConnection, row_class: Any, query: str, *params: Any
) -> List[Any]:
    """
    Run `query` and return one `row_class` per row, matched by column name.
    """
    async with conn.cursor(row_factory=psyrows.class_row(row_class)) as cursor:
        await cursor.execute(query, params)
        rows = await cursor.fetchall()
    return rows


async def read_market(
    conn: psycopg.AsyncConnection, account: rnogarou.Account
) -> MarketView:
    """
    Read the newest orders, rounds, and contracts that `account` may see.

    :param conn: open connection
    :param account: authenticated buyer or operator
    :return: the caller's view, each table newest first
    """
    _LOG.debug(hprint.to_str("account"))
    is_operator = account.kind == "operator"
    # The filter stays in SQL so that hidden rows never leave the database.
    owner = (is_operator, account.account_id, _MAX_ROWS)
    bids = await _fetch(
        conn,
        BidView,
        "SELECT order_id, account_id, n_tasks, c_level_min, l_max, r_min,"
        " p_max, submitted_at, round_id FROM bids"
        " WHERE %s OR account_id = %s ORDER BY order_id DESC LIMIT %s",
        *owner,
    )
    contracts = await _fetch(
        conn,
        ContractView,
        "SELECT c.contract_id, c.bid_order_id, c.round_id, c.buyer_account_id, c.seller_id,"
        " c.n_tasks, c.c_level, c.l_max, c.r_min, c.price, c.state,"
        " c.buyer_tasks_started, v.verdict AS qos_verdict,"
        " v.r_lat AS qos_latency_rate, v.q AS qos_quality_rate,"
        " v.n AS qos_n_requests, v.n_canary AS qos_n_canaries,"
        " v.bank_version AS qos_bank_version, v.reason AS qos_reason"
        " FROM contracts c LEFT JOIN contract_verdicts v"
        " ON c.contract_id = v.contract_id"
        " WHERE %s OR c.buyer_account_id = %s"
        " ORDER BY c.contract_id DESC LIMIT %s",
        *owner,
    )
    rounds = await _fetch(
        conn,
        RoundView,
        "SELECT round_id, tier, started_at, cleared_at, clearing_price,"
        " matched_n_tasks, unfilled_bid_n_tasks, unfilled_ask_n_tasks"
        " FROM rounds ORDER BY round_id DESC LIMIT %s",
        _MAX_ROWS,
    )
    asks = None
    seller_ids = None
    if is_operator:
        asks = await _fetch(
            conn,
            AskView,
            "SELECT a.order_id, a.seller_id, a.n_tasks, a.c_level, a.l_typical,"
            " a.r_typical, a.p_min, a.submitted_at, a.standing,"
            " CASE WHEN a.standing THEN a.n_tasks - COALESCE(("
            " SELECT SUM(c.n_tasks) FROM contracts c"
            " WHERE c.ask_order_id = a.order_id), 0) ELSE 0 END"
            " AS remaining_n_tasks FROM asks a"
            " ORDER BY a.order_id DESC LIMIT %s",
            _MAX_ROWS,
        )
        cursor = await conn.execute(
            "SELECT seller_id FROM sellers ORDER BY seller_id"
        )
        seller_ids = [row[0] for row in await cursor.fetchall()]
    view = MarketView(
        account=AccountView(account_id=account.account_id, kind=account.kind),
        bids=bids,
        asks=asks,
        seller_ids=seller_ids,
        rounds=rounds,
        contracts=contracts,
    )
    return view


# #############################################################################
# Router
# #############################################################################


def build_router() -> fastapi.APIRouter:
    """
    Build `GET /market` over the gateway's connection pool.

    :return: router to include in the app
    """
    router = fastapi.APIRouter()

    @router.get("/market")
    async def get_market(
        request: fastapi.Request,
        response: fastapi.Response,
        authorization: Optional[str] = fastapi.Header(None),
    ) -> MarketView:
        pool = request.app.state.pool
        account = await rnogarou.identify(
            pool, rnogarou.parse_bearer(authorization)
        )
        if account.kind not in ("buyer", "operator"):
            raise rnogarou.RoutingError(
                403,
                "wrong_account_kind",
                "This endpoint needs a buyer or operator key",
            )
        # The body depends on the key, so no cache may keep it.
        response.headers["Cache-Control"] = "no-store"
        async with pool.connection() as conn, conn.transaction():
            # One snapshot, so a contract never shows up without its round.
            await conn.execute(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
            )
            view = await read_market(conn, account)
        return view

    return router
