"""
Accept market orders in the shared gateway database.

Import as:

import research.Noesis.noesis_platform.order_api as rnnporap
"""

import datetime
from typing import Optional

import fastapi
import psycopg
import pydantic

import research.Noesis.gateway.gateway_routing as rnogarou

# Text with a visible character and no NUL, which PostgreSQL `TEXT` rejects.
_TEXT_PATTERN = r"^[^\x00]*[^\s\x00][^\x00]*$"


# #############################################################################
# Request and response bodies
# #############################################################################


class OrderInput(pydantic.BaseModel):
    """
    Store fields common to both sides of the market.
    """

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)
    # PostgreSQL stores task quantities as signed 32-bit integers.
    n_tasks: int = pydantic.Field(strict=True, gt=0, le=2147483647)


class BidInput(OrderInput):
    """
    Store buyer terms for a new bid.
    """

    c_level_min: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    l_max: float = pydantic.Field(gt=0)
    r_min: float = pydantic.Field(ge=0, le=1)
    p_max: float = pydantic.Field(ge=0)


class AskInput(OrderInput):
    """
    Store seller capacity and terms submitted by the demo operator.
    """

    seller_id: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    c_level: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    l_typical: float = pydantic.Field(gt=0)
    r_typical: float = pydantic.Field(ge=0, le=1)
    p_min: float = pydantic.Field(ge=0)


class OrderReceipt(pydantic.BaseModel):
    """
    Store database-assigned identity within the submitted side of the book.
    """

    order_id: int
    submitted_at: datetime.datetime


# #############################################################################
# Router
# #############################################################################


def build_router() -> fastapi.APIRouter:
    """
    Build submission routes over the gateway's connection pool.

    :return: router to include in the app
    """
    router = fastapi.APIRouter()

    @router.post("/bids", status_code=201)
    async def submit_bid(
        bid: BidInput,
        request: fastapi.Request,
        authorization: Optional[str] = fastapi.Header(None),
    ) -> OrderReceipt:
        """
        Authenticate a buyer and persist its bid.

        :param bid: buyer's requested service terms
        :param request: request carrying the shared database pool
        :param authorization: bearer authorization header
        :return: database-assigned receipt
        """
        # Derive ownership from the authenticated account.
        pool = request.app.state.pool
        buyer = await rnogarou.authenticate(
            pool, rnogarou.parse_bearer(authorization), "buyer"
        )
        # PostgreSQL assigns the order id and timestamp on insertion.
        async with pool.connection() as conn:
            cursor = await conn.execute(
                "INSERT INTO bids (account_id, n_tasks, c_level_min, l_max,"
                " r_min, p_max) VALUES (%s, %s, %s, %s, %s, %s)"
                " RETURNING order_id, submitted_at",
                (
                    buyer.account_id,
                    bid.n_tasks,
                    bid.c_level_min,
                    bid.l_max,
                    bid.r_min,
                    bid.p_max,
                ),
            )
            order_id, submitted_at = await cursor.fetchone()
        return OrderReceipt(order_id=order_id, submitted_at=submitted_at)

    @router.post("/asks", status_code=201)
    async def submit_ask(
        ask: AskInput,
        request: fastapi.Request,
        authorization: Optional[str] = fastapi.Header(None),
    ) -> OrderReceipt:
        """
        Authenticate the operator and persist an ask for a registered seller.

        :param ask: seller's offered service terms
        :param request: request carrying the shared database pool
        :param authorization: bearer authorization header
        :return: database-assigned receipt
        """
        # The demo operator posts supply for seeded sellers.
        pool = request.app.state.pool
        await rnogarou.authenticate(
            pool, rnogarou.parse_bearer(authorization), "operator"
        )
        # The foreign key rejects asks for unknown sellers.
        try:
            async with pool.connection() as conn:
                cursor = await conn.execute(
                    "INSERT INTO asks (seller_id, n_tasks, c_level, l_typical,"
                    " r_typical, p_min) VALUES (%s, %s, %s, %s, %s, %s)"
                    " RETURNING order_id, submitted_at",
                    (
                        ask.seller_id,
                        ask.n_tasks,
                        ask.c_level,
                        ask.l_typical,
                        ask.r_typical,
                        ask.p_min,
                    ),
                )
                order_id, submitted_at = await cursor.fetchone()
        except psycopg.errors.ForeignKeyViolation as exc:
            raise rnogarou.RoutingError(
                404, "unknown_seller", "Unknown seller"
            ) from exc
        return OrderReceipt(order_id=order_id, submitted_at=submitted_at)

    return router
