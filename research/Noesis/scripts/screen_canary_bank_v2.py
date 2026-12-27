"""Screen v2 candidates without activating them or writing to the market."""

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import sqlite3
from decimal import Decimal
from typing import Sequence

import research.Noesis.checker.checker_calibration as rnochcal
import research.Noesis.checker.checker_canaries as rnochcan
import research.Noesis.checker.checker_grading as rnochgra
import research.Noesis.checker.checker_models as rnochmod
import research.Noesis.checker.checker_v2 as rnochv2
import research.Noesis.common.noesis_settings as rnonoset
import research.Noesis.gateway.gateway_openrouter as rnogaope
import research.Noesis.gateway.gateway_providers as rnogapro

# Split each envelope between input and output using the gateway's price filter.
# At 256 output tokens these allow $0.32/M and $0.04/M respectively.
_CAPS = (Decimal("0.000165"), Decimal("0.000021"))
_TRIES = 3


def check_budget(count: int, maximum: Decimal) -> Decimal:
    """Check the entire prefix, including any already recorded attempts."""
    cost = count * _TRIES * sum(_CAPS)
    print(
        f"{count} candidates, {count * _TRIES * 2} calls, worst-case USD {cost}"
    )
    if not maximum.is_finite() or maximum < cost:
        raise ValueError("Screen exceeds --max-cost-usd")
    return cost


async def screen(
    bank: Sequence[rnochmod.Canary],
    count: int,
    provider: rnogaope.OpenRouterProvider,
    journal: str,
    maximum: Decimal,
    *,
    concurrency: int = 1,
) -> Sequence[str]:
    """Commit a claim before dispatch. An ambiguous claim requires review."""
    if not 1 <= count <= len(bank):
        raise ValueError("Count outside candidate bank")
    check_budget(count, maximum)
    manifest = json.dumps(
        [
            rnochgra.V2_GRADER_VERSION,
            rnochv2.MAX_TOKENS,
            rnochv2.TIMEOUT,
            _TRIES,
            list(map(str, _CAPS)),
            [dataclasses.asdict(t) for t in rnochv2.SCREEN_TARGETS],
            [dataclasses.asdict(c) for c in bank],
        ],
        sort_keys=True,
    )
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    passed = []
    with contextlib.closing(sqlite3.connect(journal)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS plan (id INTEGER PRIMARY KEY, digest TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (id TEXT, slug TEXT, attempt INTEGER,"
            " result TEXT, PRIMARY KEY(id, slug, attempt))"
        )
        with db:
            db.execute("INSERT OR IGNORE INTO plan VALUES (1, ?)", (digest,))
            if db.execute("SELECT digest FROM plan").fetchone()[0] != digest:
                raise ValueError("Screen plan changed")
            if db.execute(
                "SELECT 1 FROM attempts WHERE result IS NULL"
            ).fetchone():
                raise RuntimeError(
                    "Unresolved attempt: verify billing before continuing"
                )

        async def check(
            canary: rnochmod.Canary, client: rnogaope.OpenRouterProvider
        ) -> None:
            observations = []
            for target, cap in zip(rnochv2.SCREEN_TARGETS, _CAPS):
                client.set_pilot_cap(cap)
                for attempt in range(1, _TRIES + 1):
                    key = (canary.canary_id, target.provider_slug, attempt)
                    with db:
                        claimed = db.execute(
                            "INSERT OR IGNORE INTO attempts VALUES (?, ?, ?, NULL)",
                            key,
                        ).rowcount
                    if claimed:
                        result = await client.call(
                            target.provider_slug,
                            rnogapro.ProviderCall(
                                model=target.model_id,
                                messages=[
                                    {"role": "user", "content": canary.prompt}
                                ],
                                max_tokens=rnochv2.MAX_TOKENS,
                                timeout_s=rnochv2.TIMEOUT,
                                temperature=0.0,
                            ),
                        )
                        payload = json.dumps(
                            {
                                "status": result.status,
                                "text": result.text,
                                "cost": result.cost_usd
                                if result.cost_reported
                                else None,
                                "latency": result.latency_s,
                            }
                        )
                        with db:
                            db.execute(
                                "UPDATE attempts SET result=? WHERE id=? AND slug=? AND attempt=?",
                                (payload, *key),
                            )
                    else:
                        payload = db.execute(
                            "SELECT result FROM attempts WHERE id=? AND slug=? AND attempt=?",
                            key,
                        ).fetchone()[0]
                    if payload is None:
                        raise RuntimeError("Attempt already in progress")
                    saved = json.loads(payload)
                    cost = saved["cost"]
                    if cost is not None and Decimal(str(cost)) > cap:
                        raise RuntimeError(
                            "Reported charge exceeded reservation"
                        )
                    correct = None
                    if saved["status"] == rnogapro.OK:
                        correct = rnochgra.grade_response(
                            canary, saved["text"]
                        ).correct
                    observations.append(
                        rnochmod.CalibrationObservation(
                            canary.canary_id,
                            target,
                            attempt,
                            saved["status"],
                            correct,
                            saved["latency"] * 1000,
                            cost or 0,
                            saved["text"],
                        )
                    )
            (decision,) = rnochcal.evaluate_canaries(
                (canary,), rnochv2.SCREEN_TARGETS, observations, _TRIES
            )
            if decision.accepted:
                passed.append(canary.canary_id)

        if concurrency == 1:
            for canary in bank[:count]:
                await check(canary, provider)
        else:
            # Each worker owns its price settings. SQLite operations are
            # synchronous and never span an await or a network call.
            pending = iter(bank[:count])

            async def worker(client: rnogaope.OpenRouterProvider) -> None:
                for canary in pending:
                    await check(canary, client)

            async with contextlib.AsyncExitStack() as stack:
                clients = [provider]
                for _ in range(concurrency - 1):
                    client = rnogaope.OpenRouterProvider(
                        os.environ["OPENROUTER_API_KEY"]
                    )
                    stack.push_async_callback(client.aclose)
                    clients.append(client)
                results = await asyncio.gather(
                    *(worker(client) for client in clients),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            passed.sort()
    return passed


def _write_passed(journal: str, passed: Sequence[str]) -> None:
    """Publish IDs only after the requested prefix is complete."""
    with open(journal + ".passed.tmp", "w", encoding="utf-8") as stream:
        stream.writelines(identifier + "\n" for identifier in passed)
    os.replace(journal + ".passed.tmp", journal + ".passed")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--concurrency", type=int, choices=range(1, 17), default=1
    )
    parser.add_argument("--max-cost-usd", type=Decimal, required=True)
    parser.add_argument("--journal")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    bank = rnochcan.load_canary_bank(args.bank_dir, "v2")
    count = len(bank) if args.count is None else args.count
    if not 1 <= count <= len(bank):
        parser.error("Invalid count")
    if not args.execute:
        check_budget(count, args.max_cost_usd)
        print("Dry run only. No calls or writes.")
        return
    if not args.journal:
        parser.error("--journal is required for execution")
    if rnonoset.load_settings().max_tokens_cap < rnochv2.MAX_TOKENS:
        raise ValueError("Screen requires a gateway cap of at least 256")
    provider = rnogaope.OpenRouterProvider(os.environ["OPENROUTER_API_KEY"])
    try:
        passed = await screen(
            bank,
            count,
            provider,
            args.journal,
            args.max_cost_usd,
            concurrency=args.concurrency,
        )
    finally:
        await provider.aclose()
    _write_passed(args.journal, passed)
    print(f"{len(passed)} candidates passed screening. No approvals.")


if __name__ == "__main__":
    asyncio.run(main())
