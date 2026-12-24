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
import research.Noesis.market.reputation_feedback as rnmrefe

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
    buyer_tasks_finished: int
    buyer_tasks_succeeded: int
    model_id: str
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


class ReputationEventView(pydantic.BaseModel):
    """
    One persisted seller reputation update, optionally tied to a verdict.
    """

    id: int
    seller_id: str
    contract_id: Optional[int]
    round_id: Optional[int]
    auction_tick: Optional[int]
    rho_before: float
    rho_after: float
    state_before: str
    state_after: str
    created_at: datetime.datetime
    verdict: Optional[str]


class SellerReputationView(pydantic.BaseModel):
    """
    Seller eligibility and bounded recent history at the market clock snapshot.
    """

    seller_id: str
    provider_name: str
    score: float
    state: str
    blocked_until_tick: Optional[int]
    cooldown_ticks_remaining: Optional[int]
    probation_passes: int
    history: List[ReputationEventView] = pydantic.Field(default_factory=list)
    history_truncated: bool = False


class ReputationView(pydantic.BaseModel):
    """
    Operator-only seller reputation and the actual market policy.
    """

    auction_tick: int
    threshold: float = rnmrefe.MIN_REPUTATION
    cooldown_ticks: int = rnmrefe.COOLDOWN_TICKS
    probation_passes_required: int = rnmrefe.PROBATION_PASSES_REQUIRED
    history_limit: int = _MAX_ROWS
    sellers: List[SellerReputationView]


class MarketView(pydantic.BaseModel):
    """
    What one caller sees of the market.

    `asks`, `seller_ids`, and `reputation` are `None` for a buyer: hidden, not empty.
    """

    account: AccountView
    bids: List[BidView]
    asks: Optional[List[AskView]]
    seller_ids: Optional[List[str]]
    rounds: List[RoundView]
    contracts: List[ContractView]
    gateway_url: str
    qos_enabled: bool
    reputation: Optional[ReputationView] = None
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


async def _read_reputation(conn: psycopg.AsyncConnection) -> ReputationView:
    """
    Load current eligibility and latest events for each seller in one snapshot.
    """
    cursor = await conn.execute("SELECT tick FROM market_clock")
    (tick,) = await cursor.fetchone()
    sellers = await _fetch(
        conn,
        SellerReputationView,
        "SELECT seller_id, provider_name, reputation AS score, state,"
        " blocked_until_round AS blocked_until_tick, probation_passes,"
        " CASE WHEN state = 'blocked' AND blocked_until_round IS NOT NULL"
        " THEN GREATEST(0, blocked_until_round - %s) END AS cooldown_ticks_remaining"
        " FROM sellers ORDER BY seller_id",
        tick,
    )
    # Fetch one extra event per seller to detect truncation. The lateral index
    # lookup avoids scanning and returning all historical events on each refresh.
    events = await _fetch(
        conn,
        ReputationEventView,
        "SELECT e.id, e.seller_id, e.contract_id, e.round_id, e.auction_tick,"
        " e.rho_before, e.rho_after, e.state_before, e.state_after, e.created_at,"
        " v.verdict FROM sellers s CROSS JOIN LATERAL ("
        " SELECT * FROM reputation_events WHERE seller_id = s.seller_id"
        " ORDER BY id DESC LIMIT %s) e"
        " LEFT JOIN contract_verdicts v ON v.contract_id = e.contract_id"
        " ORDER BY e.seller_id, e.id DESC",
        _MAX_ROWS + 1,
    )
    by_id = {seller.seller_id: seller for seller in sellers}
    for event in events:
        seller = by_id[event.seller_id]
        if len(seller.history) == _MAX_ROWS:
            seller.history_truncated = True
        else:
            seller.history.append(event)
    return ReputationView(auction_tick=tick, sellers=sellers)


async def read_market(
    conn: psycopg.AsyncConnection,
    account: rnogarou.Account,
    *,
    gateway_url: str,
    qos_enabled: bool,
) -> MarketView:
    """
    Read the newest orders, rounds, and contracts that `account` may see.

    :param conn: open connection
    :param account: authenticated buyer or operator
    :param gateway_url: public SDK base URL
    :param qos_enabled: whether the gateway is configured for monitoring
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
        " c.buyer_tasks_started, s.model_id, delivery.finished AS buyer_tasks_finished,"
        " delivery.succeeded AS buyer_tasks_succeeded, v.verdict AS qos_verdict,"
        " v.r_lat AS qos_latency_rate, v.q AS qos_quality_rate,"
        " v.n AS qos_n_requests, v.n_canary AS qos_n_canaries,"
        " v.bank_version AS qos_bank_version, v.reason AS qos_reason"
        " FROM contracts c JOIN sellers s ON s.seller_id = c.seller_id"
        " CROSS JOIN LATERAL (SELECT count(*) AS finished,"
        " count(*) FILTER (WHERE status = 'ok') AS succeeded"
        " FROM requests WHERE contract_id = c.contract_id AND NOT is_canary) delivery"
        " LEFT JOIN contract_verdicts v"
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
    reputation = None
    if is_operator:
        asks = await _fetch(
            conn,
            AskView,
            "SELECT a.order_id, a.seller_id, a.n_tasks, a.c_level, a.l_typical,"
            " a.r_typical, a.p_min, a.submitted_at, a.standing,"
            " CASE WHEN a.standing THEN a.n_tasks - COALESCE(("
            " SELECT SUM(c.n_tasks) FROM contracts c"
            " WHERE c.ask_order_id = a.order_id), 0) ELSE 0 END"
            " AS remaining_n_tasks FROM (SELECT order_id, seller_id, n_tasks,"
            " c_level, l_typical, r_typical, p_min, submitted_at,"
            " standing AND (supply_expires_at IS NULL OR supply_expires_at > now())"
            " AS standing FROM asks) a"
            " ORDER BY a.order_id DESC LIMIT %s",
            _MAX_ROWS,
        )
        reputation = await _read_reputation(conn)
        seller_ids = [seller.seller_id for seller in reputation.sellers]
    view = MarketView(
        account=AccountView(account_id=account.account_id, kind=account.kind),
        bids=bids,
        asks=asks,
        seller_ids=seller_ids,
        rounds=rounds,
        contracts=contracts,
        gateway_url=gateway_url,
        qos_enabled=qos_enabled,
        reputation=reputation,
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
            view = await read_market(
                conn,
                account,
                gateway_url=request.app.state.gateway_url,
                qos_enabled=request.app.state.qos_enabled,
            )
        return view

    return router
