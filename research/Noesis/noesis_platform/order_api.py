"""Accept market orders in the shared gateway database."""

import datetime
from typing import Optional

import fastapi
import psycopg
import pydantic

import research.Noesis.gateway.gateway_routing as rnogarou

# Text with a visible character and no NUL, which PostgreSQL `TEXT` rejects.
_TEXT_PATTERN = r"^[^\x00]*[^\s\x00][^\x00]*$"


class OrderInput(pydantic.BaseModel):
    """Fields common to both sides of the market."""

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)
    n_tasks: int = pydantic.Field(strict=True, gt=0, le=2147483647)


class BidInput(OrderInput):
    """Buyer terms for a new bid."""

    c_level_min: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    l_max: float = pydantic.Field(gt=0)
    r_min: float = pydantic.Field(ge=0, le=1)
    p_max: float = pydantic.Field(ge=0)


class AskInput(OrderInput):
    """Seller capacity and terms submitted by the demo operator."""

    seller_id: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    c_level: str = pydantic.Field(min_length=1, pattern=_TEXT_PATTERN)
    l_typical: float = pydantic.Field(gt=0)
    r_typical: float = pydantic.Field(ge=0, le=1)
    p_min: float = pydantic.Field(ge=0)


class OrderReceipt(pydantic.BaseModel):
    """Database-assigned identity within the submitted side of the book."""

    order_id: int
    submitted_at: datetime.datetime


def build_router() -> fastapi.APIRouter:
    """Build submission routes over the gateway's connection pool."""
    router = fastapi.APIRouter()

    @router.post("/bids", status_code=201)
    async def submit_bid(
        bid: BidInput,
        request: fastapi.Request,
        authorization: Optional[str] = fastapi.Header(None),
    ) -> OrderReceipt:
        pool = request.app.state.pool
        buyer = await rnogarou.authenticate(
            pool, rnogarou.parse_bearer(authorization), "buyer"
        )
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
        pool = request.app.state.pool
        await rnogarou.authenticate(
            pool, rnogarou.parse_bearer(authorization), "operator"
        )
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
