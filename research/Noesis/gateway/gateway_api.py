"""
HTTP endpoints for the Noesis gateway: OpenAI-compatible chat completions,
model listing, health, and operator admin.

Request flow for `POST /v1/chat/completions`:
auth -> contract -> route -> prompt cap -> clamp tokens -> (fault) -> provider
-> log -> OpenAI-shaped response.

`RoutingError`s raised by any endpoint are turned into OpenAI-style error
responses once, by the handler registered in `gateway_app.create_app()`.

Import as:

import research.Noesis.gateway.gateway_api as rnogaapi
"""

import dataclasses
import logging
import math
import secrets
import time
from typing import Any, Dict, List, Optional

import fastapi
import psycopg
import psycopg_pool
import pydantic
from fastapi import Header
from fastapi.responses import JSONResponse

import research.Noesis.common.noesis_seed as rnonosee
import research.Noesis.gateway.gateway_admin as rnogaadm
import research.Noesis.gateway.gateway_faults as rnogafau
import research.Noesis.gateway.gateway_pilot as rnogapil
import research.Noesis.gateway.gateway_providers as rnogapro
import research.Noesis.gateway.gateway_request_log as rnogarelo
import research.Noesis.gateway.gateway_routing as rnogarou

_LOG = logging.getLogger(__name__)

# HTTP status returned to the buyer for each failed provider status.
_FAILURE_HTTP_STATUS = {
    rnogapro.TIMEOUT: 504,
    rnogapro.UPSTREAM_ERROR: 502,
    rnogapro.GATEWAY_ERROR: 503,
    rnogapro.BUYER_ERROR: 400,
}

# Prompt-token estimate without a tokenizer (`docs/03-decisions.md` D36), from
# the tokens sellers bill in `notebooks/prompt_tokens.ipynb`: number-heavy text
# bills 1.75 characters per token, prose about 5, and the chat template adds up
# to about 40 tokens per request and 6 per extra message.
_CHARS_PER_TOKEN = 2
_REQUEST_OVERHEAD_TOKENS = 45
_MESSAGE_OVERHEAD_TOKENS = 6


# #############################################################################
# Request bodies
# #############################################################################


class ChatMessage(pydantic.BaseModel):
    """
    One OpenAI-style chat message.
    """

    role: str
    content: str


class ChatCompletionRequest(pydantic.BaseModel):
    """
    Subset of OpenAI's chat-completions request we support.

    Unknown fields are ignored, so standard SDKs work unchanged.
    """

    model: str
    messages: List[ChatMessage] = pydantic.Field(min_length=1)
    max_tokens: Optional[int] = pydantic.Field(default=None, gt=0)
    temperature: Optional[float] = pydantic.Field(default=None, ge=0, le=2)
    stream: bool = False


class BuyerAccountRequest(pydantic.BaseModel):
    """
    A distinct account for one pilot participant.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    account_id: str = pydantic.Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class DevContractRequest(pydantic.BaseModel):
    """
    Body of `POST /admin/dev-contract`.
    """

    buyer_id: str
    seller_id: str
    n_tasks: int = pydantic.Field(default=50, gt=0)
    l_max: float = pydantic.Field(default=2.0, gt=0)
    r_min: float = pydantic.Field(default=0.9, ge=0, le=1)
    price: float = pydantic.Field(default=0.0, ge=0)


class FaultRequest(pydantic.BaseModel):
    """
    Body of `PUT /admin/faults/{seller_id}`.
    """

    extra_latency_s: float = pydantic.Field(default=0.0, ge=0)
    model_override: str = ""
    slug_override: str = ""


# #############################################################################
# Helpers
# #############################################################################


def error_response(
    http_status: int,
    code: str,
    message: str,
    *,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    """
    Build an OpenAI-style error: `{"error": {"message", "type", "code"}}`.

    :param http_status: e.g., 404
    :param code: short machine-readable code, e.g., "contract_not_found"
    :param message: human-readable explanation
    :param headers: extra response headers
    :return: the response
    """
    error_type = "invalid_request_error" if http_status < 500 else "api_error"
    response = JSONResponse(
        status_code=http_status,
        content={
            "error": {"message": message, "type": error_type, "code": code}
        },
        headers=headers,
    )
    return response


def estimate_prompt_tokens(messages: List[ChatMessage]) -> int:
    """
    Estimate the prompt tokens a provider bills for `messages`.

    E.g., one message of 1,910 characters is estimated at 955 + 45 = 1,000
    tokens.

    :param messages: the request's messages
    :return: estimated prompt tokens, including the chat-template framing
    """
    n_chars = sum(len(message.content) for message in messages)
    n_tokens = (
        math.ceil(n_chars / _CHARS_PER_TOKEN)
        + _REQUEST_OVERHEAD_TOKENS
        + _MESSAGE_OVERHEAD_TOKENS * (len(messages) - 1)
    )
    return n_tokens


def _completion_body(
    request_id: int,
    model: str,
    max_tokens: int,
    result: rnogapro.ProviderResult,
) -> Dict[str, Any]:
    """
    Build an OpenAI chat-completion body from a successful result.
    """
    prompt_tokens = result.prompt_tokens or 0
    completion_tokens = result.completion_tokens or 0
    finish_reason = "length" if completion_tokens >= max_tokens else "stop"
    body = {
        "id": f"noesis-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return body


async def _require_operator(
    request: fastapi.Request, authorization: Optional[str]
) -> None:
    """
    Raise `RoutingError` unless the caller holds an operator key.
    """
    api_key = rnogarou.parse_bearer(authorization)
    await rnogarou.authenticate(request.app.state.pool, api_key, "operator")


async def _require_seller(request: fastapi.Request, seller_id: str) -> None:
    """
    Raise `RoutingError` 404 unless `seller_id` exists.
    """

    async with request.app.state.pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT 1 FROM sellers WHERE seller_id = %s", (seller_id,)
        )
        row = await cursor.fetchone()
    if row is None:
        raise rnogarou.RoutingError(
            404, "seller_not_found", f"Seller '{seller_id}' not found"
        )


# #############################################################################
# Router
# #############################################################################


def build_health_router() -> fastapi.APIRouter:
    """
    Build the unauthenticated `GET /health` route shared by every app that opens
    the database pool.
    """
    router = fastapi.APIRouter()

    @router.get("/health")
    async def health(request: fastapi.Request) -> JSONResponse:
        # An unreachable DB is the condition this endpoint reports, so it is
        # caught and turned into a 503 rather than propagated.
        try:
            state = request.app.state
            service = "gateway" if state.provider is not None else "order_api"
            await rnogapil.record_health(state.pool, service)
        except (psycopg.Error, psycopg_pool.PoolTimeout) as e:
            _LOG.warning("Health check failed: %s", type(e).__name__)
            return JSONResponse(
                status_code=503, content={"status": "error", "db": "down"}
            )
        return JSONResponse(content={"status": "ok", "db": "ok"})

    return router


def build_pilot_router() -> fastapi.APIRouter:
    """
    Build the operator-only `GET /admin/pilot` route.

    Both apps serve it: the market page can only call its own server.
    """
    router = fastapi.APIRouter()

    @router.get("/admin/pilot")
    async def pilot_report(
        request: fastapi.Request,
        response: fastapi.Response,
        contract_id: Optional[int] = fastapi.Query(None, ge=1, le=2**63 - 1),
        authorization: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        """
        Return protected market totals, spend, provider delivery and the trace
        of one contract.
        """
        await _require_operator(request, authorization)
        response.headers["Cache-Control"] = "no-store"
        return await rnogapil.report(
            request.app.state.pool, contract_id=contract_id
        )

    return router


def build_router() -> fastapi.APIRouter:
    """
    Build the gateway's routes.

    Endpoints read shared state from `request.app.state`: `pool`, `provider`,
    `settings`, `faults` (set up by `gateway_app.create_app()`).

    :return: router to include in the app
    """
    router = fastapi.APIRouter()

    @router.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
        x_noesis_contract: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        state = request.app.state
        settings = state.settings
        started = time.perf_counter()
        # Who is asking, and which seller serves them.
        api_key = rnogarou.parse_bearer(authorization)
        contract_id = rnogarou.parse_contract_id(x_noesis_contract)
        buyer = await rnogarou.authenticate(state.pool, api_key, "buyer")
        request.state.buyer_id = buyer.account_id
        request.state.contract_id = contract_id
        route = await rnogarou.resolve_route(
            state.pool, buyer.account_id, contract_id, allow_pending=True
        )
        if body.stream:
            await rnogapil.record_event(
                state.pool,
                "rejected",
                "stream_not_supported",
                buyer_id=buyer.account_id,
                contract_id=contract_id,
            )
            return error_response(
                400, "stream_not_supported", "Streaming is not supported"
            )
        if body.model != settings.model_id:
            await rnogapil.record_event(
                state.pool,
                "rejected",
                "model_not_found",
                buyer_id=buyer.account_id,
                contract_id=contract_id,
            )
            return error_response(
                404,
                "model_not_found",
                f"Model '{body.model}' not served; use '{settings.model_id}'",
            )
        # Reject a prompt over the task's prompt cap before any provider call,
        # as OpenAI does for prompts over the context length.
        prompt_tokens = estimate_prompt_tokens(body.messages)
        if prompt_tokens > settings.max_prompt_tokens:
            await rnogapil.record_event(
                state.pool,
                "rejected",
                "context_length_exceeded",
                buyer_id=buyer.account_id,
                contract_id=contract_id,
            )
            return error_response(
                400,
                "context_length_exceeded",
                f"Prompt is about {prompt_tokens} tokens; the limit is "
                f"{settings.max_prompt_tokens}",
            )
        # Clamp to the task definition (PRD D1).
        max_tokens = min(
            body.max_tokens or settings.max_tokens_cap, settings.max_tokens_cap
        )
        call = rnogapro.ProviderCall(
            model=settings.model_id,
            messages=[m.model_dump() for m in body.messages],
            max_tokens=max_tokens,
            timeout_s=settings.timeout_multiplier * route.l_max,
            temperature=body.temperature,
        )
        # Reserve capacity only after validating the buyer's request. The
        # first admitted attempt starts the contract's measurement window.
        event_id = await state.admit_buyer(route)
        # Serve, applying any demo fault for this seller.
        fault = state.faults.get(route.seller_id)
        gateway_wait_ms = (time.perf_counter() - started) * 1000
        result, injected = await rnogafau.call_with_fault(
            state.provider, route.provider_slug, call, fault
        )
        # Log every call, success or failure: the checker grades from these.
        request_id = await rnogarelo.log_request(
            state.pool,
            route,
            call,
            result,
            fault_injected=injected,
            close_on_fulfillment=state.close_on_fulfillment,
            event_id=event_id,
            gateway_wait_ms=gateway_wait_ms,
        )
        headers = {
            "X-Noesis-Request-Id": str(request_id),
            "X-Noesis-Contract": str(route.contract_id),
            "X-Noesis-Provider": result.served_by or "",
        }
        if result.status != rnogapro.OK:
            return error_response(
                _FAILURE_HTTP_STATUS[result.status],
                result.status,
                f"Provider call failed ({result.status})",
                headers=headers,
            )
        return JSONResponse(
            content=_completion_body(
                request_id, settings.model_id, max_tokens, result
            ),
            headers=headers,
        )

    @router.get("/v1/models")
    async def list_models(
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        state = request.app.state
        api_key = rnogarou.parse_bearer(authorization)
        await rnogarou.authenticate(state.pool, api_key, "buyer")
        model = {
            "id": state.settings.model_id,
            "object": "model",
            "owned_by": "noesis",
        }
        return JSONResponse(content={"object": "list", "data": [model]})

    @router.post("/admin/buyers", status_code=201)
    async def create_buyer(
        request: fastapi.Request,
        body: BuyerAccountRequest,
        authorization: Optional[str] = Header(None),
    ) -> JSONResponse:
        """
        Issue a buyer key once, without replacing an existing account.
        """
        await _require_operator(request, authorization)
        key = secrets.token_urlsafe(32)
        async with request.app.state.pool.connection() as conn:
            cursor = await conn.execute(
                "INSERT INTO accounts (account_id, kind, api_key_hash)"
                " VALUES (%s, 'buyer', %s) ON CONFLICT (account_id) DO NOTHING"
                " RETURNING account_id",
                (body.account_id, rnonosee.hash_api_key(key)),
            )
            if await cursor.fetchone() is None:
                return error_response(
                    409, "account_exists", "Account already exists"
                )
        return JSONResponse(
            {"account_id": body.account_id, "api_key": key},
            status_code=201,
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/admin/dev-contract", status_code=201)
    async def dev_contract(
        body: DevContractRequest,
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        await _require_operator(request, authorization)
        contract = await rnogaadm.create_dev_contract(
            request.app.state.pool,
            body.buyer_id,
            body.seller_id,
            n_tasks=body.n_tasks,
            l_max=body.l_max,
            r_min=body.r_min,
            price=body.price,
        )
        return JSONResponse(
            status_code=201, content=dataclasses.asdict(contract)
        )

    @router.get("/admin/faults")
    async def list_faults(
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        await _require_operator(request, authorization)
        faults = request.app.state.faults.all()
        content = {k: dataclasses.asdict(v) for k, v in faults.items()}
        return JSONResponse(content=content)

    @router.put("/admin/faults/{seller_id}")
    async def set_fault(
        seller_id: str,
        body: FaultRequest,
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        await _require_operator(request, authorization)
        await _require_seller(request, seller_id)
        if body.slug_override and not body.model_override:
            return error_response(
                400, "invalid_fault", "slug_override needs model_override"
            )
        fault = rnogafau.Fault(**body.model_dump())
        request.app.state.faults.set(seller_id, fault)
        _LOG.warning("FAULT INJECTION '%s': %s", seller_id, fault)
        content = {
            "seller_id": seller_id,
            **dataclasses.asdict(fault),
            "active": fault.is_active,
        }
        return JSONResponse(content=content)

    @router.delete("/admin/faults/{seller_id}")
    async def clear_fault(
        seller_id: str,
        request: fastapi.Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        await _require_operator(request, authorization)
        await _require_seller(request, seller_id)
        request.app.state.faults.clear(seller_id)
        _LOG.warning("FAULT INJECTION '%s': cleared", seller_id)
        return JSONResponse(content={"seller_id": seller_id, "active": False})

    return router
