"""
Drive the Noesis marketplace through its buyer and operator HTTP APIs.

Import as:

import research.Noesis.noesis_platform.buyer_simulator as rnnbusim
"""

import argparse
import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import random
import time
from typing import Dict, List, Mapping, Optional, Set

import httpx
import openai
import pydantic
import yaml

import research.Noesis.noesis_platform.order_api as rnnporap

_LOG = logging.getLogger(__name__)


class BuyerProfile(pydantic.BaseModel):
    """
    Demand distribution and credentials for one seeded buyer account.
    """

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)
    account_id: str = pydantic.Field(min_length=1)
    key_env: str = pydantic.Field(min_length=1)
    c_level_min: str = "standard"
    l_max: float = pydantic.Field(default=2, gt=0)
    r_min: float = pydantic.Field(default=0.9, ge=0, le=1)
    min_tasks: int = pydantic.Field(default=20, gt=0, le=60)
    max_tasks: int = pydantic.Field(default=60, gt=0, le=60)
    min_price: float = pydantic.Field(default=0.01, ge=0)
    max_price: float = pydantic.Field(default=0.02, ge=0)

    @pydantic.model_validator(mode="after")
    def validate_ranges(self) -> "BuyerProfile":
        if self.min_tasks > self.max_tasks or self.min_price > self.max_price:
            raise ValueError("Buyer ranges must be ordered")
        return self


class ScheduledFault(pydantic.BaseModel):
    """
    A temporary slowdown or model substitution for one seller.
    """

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)
    seller_id: str = pydantic.Field(min_length=1)
    start_seconds: float = pydantic.Field(ge=0)
    duration_seconds: float = pydantic.Field(gt=0)
    # Client-side fields of the public operator fault API.
    extra_latency_s: float = pydantic.Field(default=0.0, ge=0)
    model_override: str = ""
    slug_override: str = ""

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds

    @pydantic.model_validator(mode="after")
    def validate_fault(self) -> "ScheduledFault":
        if not (self.extra_latency_s or self.model_override):
            raise ValueError("A scheduled fault must change provider behavior")
        if self.slug_override and not self.model_override:
            raise ValueError("slug_override requires model_override")
        return self


class SimulatorConfig(pydantic.BaseModel):
    """
    Bounded workload configuration; credentials are environment variable names.
    """

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)
    duration_seconds: float = pydantic.Field(default=600, gt=0)
    bid_interval_seconds: float = pydantic.Field(default=10, gt=0)
    poll_interval_seconds: float = pydantic.Field(default=0.5, gt=0)
    request_interval_seconds: float = pydantic.Field(default=0.1, ge=0)
    max_buyer_calls: int = pydantic.Field(default=1200, gt=0)
    max_concurrency: int = pydantic.Field(default=8, gt=0, le=32)
    seed: int = 0
    # Match the gateway default without importing server settings.
    model_id: str = "meta-llama/llama-3.3-70b-instruct"
    buyers: List[BuyerProfile] = pydantic.Field(min_length=1)
    prompts: List[str] = pydantic.Field(min_length=1)
    operator_key_env: str = "NOESIS_OPERATOR_KEY"
    asks: List[rnnporap.AskInput] = pydantic.Field(default_factory=list)
    faults: List[ScheduledFault] = pydantic.Field(default_factory=list)

    @pydantic.model_validator(mode="after")
    def validate_config(self) -> "SimulatorConfig":
        if len({buyer.account_id for buyer in self.buyers}) != len(self.buyers):
            raise ValueError("Buyer accounts must be distinct")
        if any(not prompt.strip() for prompt in self.prompts):
            raise ValueError("Prompts must be nonempty")
        if len({ask.seller_id for ask in self.asks}) != len(self.asks):
            raise ValueError("Configure at most one standing ask per seller")
        last_end: Dict[str, float] = {}
        for fault in sorted(self.faults, key=lambda item: item.start_seconds):
            if fault.end_seconds > self.duration_seconds:
                raise ValueError("Fault extends past the run duration")
            if fault.start_seconds < last_end.get(fault.seller_id, 0):
                raise ValueError("Faults for a seller must not overlap")
            last_end[fault.seller_id] = fault.end_seconds
        return self


@dataclasses.dataclass
class RunSummary:
    """
    Count client activity without storing prompts, completions, or credentials.
    """

    bids: int = 0
    asks: int = 0
    contracts: int = 0
    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    faults: int = 0


def _headers(key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def _market(client: httpx.AsyncClient, key: str) -> dict:
    response = await client.get("/market", headers=_headers(key))
    response.raise_for_status()
    return response.json()


async def _offer_supply(
    client: httpx.AsyncClient,
    config: SimulatorConfig,
    key: str,
    summary: RunSummary,
) -> None:
    view = await _market(client, key)
    standing = {ask["seller_id"] for ask in view["asks"] if ask["standing"]}
    for ask in config.asks:
        if ask.seller_id not in standing:
            response = await client.post(
                "/asks", json=ask.model_dump(), headers=_headers(key)
            )
            response.raise_for_status()
            summary.asks += 1


async def _serve_contract(
    client: openai.AsyncOpenAI,
    contract: dict,
    config: SimulatorConfig,
    rng: random.Random,
    summary: RunSummary,
    semaphore: asyncio.Semaphore,
    deadline: float,
) -> None:
    remaining = contract["n_tasks"] - contract["buyer_tasks_started"]
    for _ in range(remaining):
        async with semaphore:
            if (
                time.monotonic() >= deadline
                or summary.attempted >= config.max_buyer_calls
            ):
                return
            summary.attempted += 1
            try:
                await client.chat.completions.create(
                    model=config.model_id,
                    messages=[
                        {"role": "user", "content": rng.choice(config.prompts)}
                    ],
                    extra_headers={
                        "X-Noesis-Contract": str(contract["contract_id"])
                    },
                    timeout=max(5.0, 2 * contract["l_max"] + 5.0),
                )
            except openai.APIStatusError as exc:
                summary.failed += 1
                if exc.status_code == 409:
                    # Capacity or lifecycle changed since the market snapshot.
                    return
                if exc.status_code < 500:
                    raise
                # Upstream timeouts/errors are expected under planted failures.
            except openai.APIConnectionError:
                summary.failed += 1
                # The request may already have committed admission. Stop this
                # contract rather than retrying an ambiguous request.
                return
            else:
                summary.succeeded += 1
        if summary.attempted >= config.max_buyer_calls:
            return
        await asyncio.sleep(
            min(
                config.request_interval_seconds,
                max(0, deadline - time.monotonic()),
            )
        )


async def _set_faults(
    client: httpx.AsyncClient,
    config: SimulatorConfig,
    key: str,
    start: float,
    applied: Set[str],
    completed: Set[int],
    summary: RunSummary,
) -> None:
    elapsed = time.monotonic() - start
    for index, fault in enumerate(
        sorted(config.faults, key=lambda item: item.start_seconds)
    ):
        if index in completed:
            continue
        path = f"/admin/faults/{fault.seller_id}"
        if elapsed >= fault.end_seconds:
            if fault.seller_id in applied:
                (
                    await client.delete(path, headers=_headers(key))
                ).raise_for_status()
                applied.remove(fault.seller_id)
            completed.add(index)
        elif elapsed >= fault.start_seconds and fault.seller_id not in applied:
            # Track before sending, so even an ambiguous response gets cleanup.
            applied.add(fault.seller_id)
            body = fault.model_dump(
                exclude={"seller_id", "start_seconds", "duration_seconds"}
            )
            (
                await client.put(path, json=body, headers=_headers(key))
            ).raise_for_status()
            summary.faults += 1


async def run_simulator(
    config: SimulatorConfig,
    api_url: str,
    gateway_url: str,
    environ: Mapping[str, str],
    *,
    api_transport: Optional[httpx.AsyncBaseTransport] = None,
    gateway_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> RunSummary:
    """
    Run finite demand and fulfillment through existing APIs with scoped keys.

    The caller uses a dedicated test marketplace and seeded buyer accounts.
    Transports can be injected for integration tests without real provider calls.
    """
    buyer_keys = {
        buyer.account_id: environ[buyer.key_env] for buyer in config.buyers
    }
    operator_key = (
        environ[config.operator_key_env] if config.asks or config.faults else ""
    )
    if (
        not all(buyer_keys.values())
        or (config.asks or config.faults)
        and not operator_key
    ):
        raise ValueError("Configured API keys must be nonempty")
    summary = RunSummary()
    semaphore = asyncio.Semaphore(config.max_concurrency)
    rng = random.Random(config.seed)
    applied: Set[str] = set()
    completed: Set[int] = set()
    # Process ends once its time or attempt budget is exhausted. Already-issued
    # requests finish within their configured HTTP timeouts.
    async with contextlib.AsyncExitStack() as stack:
        api = await stack.enter_async_context(
            httpx.AsyncClient(
                base_url=api_url, transport=api_transport, timeout=10
            )
        )
        gateway = await stack.enter_async_context(
            httpx.AsyncClient(
                base_url=gateway_url, transport=gateway_transport, timeout=10
            )
        )
        clients = {}
        for buyer in config.buyers:
            key = buyer_keys[buyer.account_id]
            view = await _market(api, key)
            if view["account"] != {
                "account_id": buyer.account_id,
                "kind": "buyer",
            }:
                raise ValueError(
                    f"Key does not belong to buyer {buyer.account_id}"
                )
            clients[buyer.account_id] = await stack.enter_async_context(
                openai.AsyncOpenAI(
                    base_url=gateway_url.rstrip("/") + "/v1",
                    api_key=key,
                    max_retries=0,
                    http_client=httpx.AsyncClient(transport=gateway_transport),
                )
            )
        if operator_key:
            operator_view = await _market(api, operator_key)
            if operator_view["account"]["kind"] != "operator":
                raise ValueError("Operator key must belong to an operator")
            sellers = set(operator_view["seller_ids"])
            configured = {ask.seller_id for ask in config.asks} | {
                fault.seller_id for fault in config.faults
            }
            if configured - sellers:
                raise ValueError("Unknown configured seller")
        if config.faults:
            response = await gateway.get(
                "/admin/faults", headers=_headers(operator_key)
            )
            response.raise_for_status()
            if set(response.json()) & {
                fault.seller_id for fault in config.faults
            }:
                raise ValueError("Configured seller already has an active fault")
        start = time.monotonic()
        deadline = start + config.duration_seconds
        next_bid = start
        bid_ids: Dict[str, Set[int]] = {
            buyer.account_id: set() for buyer in config.buyers
        }
        handled: Set[int] = set()
        try:
            async with asyncio.TaskGroup() as tasks:
                while (
                    time.monotonic() < deadline
                    and summary.attempted < config.max_buyer_calls
                ):
                    await _set_faults(
                        gateway,
                        config,
                        operator_key,
                        start,
                        applied,
                        completed,
                        summary,
                    )
                    if time.monotonic() >= next_bid:
                        if config.asks:
                            await _offer_supply(
                                api, config, operator_key, summary
                            )
                        for buyer in config.buyers:
                            if (
                                time.monotonic() >= deadline
                                or summary.attempted >= config.max_buyer_calls
                            ):
                                break
                            body = rnnporap.BidInput(
                                n_tasks=rng.randint(
                                    buyer.min_tasks, buyer.max_tasks
                                ),
                                c_level_min=buyer.c_level_min,
                                l_max=buyer.l_max,
                                r_min=buyer.r_min,
                                p_max=rng.uniform(
                                    buyer.min_price, buyer.max_price
                                ),
                            )
                            response = await api.post(
                                "/bids",
                                json=body.model_dump(),
                                headers=_headers(buyer_keys[buyer.account_id]),
                            )
                            response.raise_for_status()
                            bid_ids[buyer.account_id].add(
                                response.json()["order_id"]
                            )
                            summary.bids += 1
                        next_bid = time.monotonic() + config.bid_interval_seconds
                    for buyer in config.buyers:
                        view = await _market(api, buyer_keys[buyer.account_id])
                        for contract in view["contracts"]:
                            contract_id = contract["contract_id"]
                            if (
                                contract["bid_order_id"]
                                not in bid_ids[buyer.account_id]
                                or contract_id in handled
                                or contract["state"] not in {"PENDING", "ACTIVE"}
                            ):
                                continue
                            handled.add(contract_id)
                            summary.contracts += 1
                            # Separate random streams keep prompt choices independent
                            # of the order in which network operations complete.
                            tasks.create_task(
                                _serve_contract(
                                    clients[buyer.account_id],
                                    contract,
                                    config,
                                    random.Random(rng.getrandbits(64)),
                                    summary,
                                    semaphore,
                                    deadline,
                                )
                            )
                    await asyncio.sleep(
                        min(
                            config.poll_interval_seconds,
                            max(0, deadline - time.monotonic()),
                        )
                    )
        finally:
            for seller_id in sorted(applied):
                (
                    await gateway.delete(
                        f"/admin/faults/{seller_id}",
                        headers=_headers(operator_key),
                    )
                ).raise_for_status()
    return summary


def main() -> None:
    """
    Run the YAML-configured simulator with credentials supplied by the environment.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = SimulatorConfig.model_validate(yaml.safe_load(file))
    summary = asyncio.run(
        run_simulator(config, args.api_url, args.gateway_url, os.environ)
    )
    print(json.dumps(dataclasses.asdict(summary), sort_keys=True))


if __name__ == "__main__":
    main()
