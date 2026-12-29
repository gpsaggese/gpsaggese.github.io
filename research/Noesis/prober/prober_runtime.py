"""
Claim, execute, grade, and persist due canary probes.

Import as:

import research.Noesis.prober.prober_runtime as rnoprrun
"""

import asyncio
import dataclasses
import logging
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import psycopg_pool

import research.Noesis.checker.checker_capability as rnochcap
import research.Noesis.checker.checker_models as rnochmod
import research.Noesis.checker.checker_probe_schedule as rnochprsc
import research.Noesis.checker.checker_store as rnochsto
import research.Noesis.checker.checker_v2 as rnochv2
import research.Noesis.gateway.gateway_faults as rnogafau
import research.Noesis.gateway.gateway_pilot as rnogapil
import research.Noesis.gateway.gateway_providers as rnogapro
import research.Noesis.gateway.gateway_request_log as rnogarelo
import research.Noesis.gateway.gateway_routing as rnogarou

_LOG = logging.getLogger(__name__)

# Longest hold on one buyer request while its contract's probes queue. It keeps
# hung probes from blocking buyers.
_MAX_START_WAIT_S = 5.0

# Extra age, beyond the longest call, before an unowned probe counts as lost.
_ABANDONED_GRACE_S = 60.0


class ProbeExecutionError(RuntimeError):
    """
    Signal an internal probe-state failure.
    """


@dataclasses.dataclass(frozen=True)
class ProbeCycleResult:
    """
    Represent all outcomes from one non-blocking scheduler pass.
    """

    executions: Tuple[rnochmod.ProbeExecution, ...]
    errors: Tuple[str, ...]
    deferred_contract_ids: Tuple[int, ...] = ()


def build_probe_call(
    route: rnogarou.Route,
    canary: rnochmod.Canary,
    policy: rnochmod.ProbePolicy,
) -> rnogapro.ProviderCall:
    """
    Build a buyer-shaped provider request with no canary marker.
    """
    timeout = policy.timeout_multiplier * route.l_max
    if policy.bank_version == "v2":
        timeout = max(timeout, rnochv2.TIMEOUT)
    return rnogapro.ProviderCall(
        model=policy.model_id,
        messages=[{"role": "user", "content": canary.prompt}],
        max_tokens=policy.max_tokens,
        timeout_s=timeout,
        temperature=0.0,
    )


async def execute_probe(
    pool: psycopg_pool.AsyncConnectionPool,
    provider: rnogapro.Provider,
    faults: rnogafau.FaultRegistry,
    probe_id: int,
    contract_id: int,
    canary: rnochmod.Canary,
    policy: rnochmod.ProbePolicy,
    *,
    measurer: rnochcap.CapabilityMeasurer = rnochcap.DEFAULT_MEASURER,
    event_id: Optional[int] = None,
) -> rnochmod.ProbeExecution:
    """
    Execute one claimed slot through the normal gateway serving path.
    """
    started = await rnochsto.mark_probe_running(pool, probe_id)
    if not started:
        raise ProbeExecutionError(
            "probe %s was not in SCHEDULED state" % probe_id
        )
    try:
        route = await rnogarou.resolve_internal_route(pool, contract_id)
        call = build_probe_call(route, canary, policy)
        if event_id is None:
            event_id = await rnogapil.reserve(pool, route, probe_id=probe_id)
        fault = faults.get(route.seller_id)
        result, injected = await rnogafau.call_with_fault(
            provider, route.provider_slug, call, fault
        )
        if result.status == rnogapro.OK:
            grade = measurer.measure(canary, result.text)
            correct = grade.correct
            grader_reason = grade.reason
        else:
            correct = None
            grader_reason = "PROVIDER_%s" % result.status.upper()
        version = rnochcap.grader_version(canary.bank_version, measurer)
        request_id = await rnogarelo.log_request(
            pool,
            route,
            call,
            result,
            is_canary=True,
            event_id=event_id,
            canary_id=canary.canary_id,
            canary_correct=correct,
            grader_version=version,
            fault_injected=injected,
        )
        completed = await rnochsto.complete_probe(
            pool, probe_id, request_id, version
        )
        if not completed:
            raise ProbeExecutionError(
                "probe %s was no longer RUNNING" % probe_id
            )
    except Exception as error:  # noqa: BLE001
        try:
            await rnochsto.fail_probe(pool, probe_id, type(error).__name__)
        except Exception:  # noqa: BLE001
            _LOG.exception("Could not persist failure for probe %s", probe_id)
        raise
    return rnochmod.ProbeExecution(
        probe_id=probe_id,
        request_id=request_id,
        provider_status=result.status,
        correct=correct,
        grader_reason=grader_reason,
    )


class ProbeDispatcher:
    """
    Own the gateway's queued and running probes across both scheduling paths.
    """

    def __init__(self, concurrency: int) -> None:
        self._capacity = asyncio.Semaphore(concurrency)
        self._tasks: Set[asyncio.Task] = set()
        # Contract id -> one event per queued probe, set once it gets a permit.
        self._queued: Dict[int, Set[asyncio.Event]] = {}
        # Unfinished probes owned by this process. The lock keeps
        # `fail_abandoned()` from seeing a claim before it is recorded here.
        self._live: Set[int] = set()
        self._claim_lock = asyncio.Lock()

    def _mark_started(self, contract_id: int, started: asyncio.Event) -> None:
        """
        Release waiting buyers.

        Safe to call twice for one probe.
        """
        started.set()
        queued = self._queued.get(contract_id)
        if queued is not None:
            queued.discard(started)
            if not queued:
                del self._queued[contract_id]

    def _finished(self, task: asyncio.Task) -> None:
        """
        Consume exceptions even when no caller is awaiting the task.
        """
        self._tasks.discard(task)
        if task.cancelled():
            _LOG.error("%s cancelled", task.get_name())
        elif (error := task.exception()) is not None:
            _LOG.error("%s failed: %s", task.get_name(), type(error).__name__)

    async def submit(
        self,
        pool: psycopg_pool.AsyncConnectionPool,
        provider: rnogapro.Provider,
        faults: rnogafau.FaultRegistry,
        item: rnochmod.ProbeScheduleItem,
        canary: rnochmod.Canary,
        policy: rnochmod.ProbePolicy,
    ) -> None:
        """
        Claim and reserve before returning.

        Only the probe waits for capacity.
        """
        snapshot = rnogafau.FaultRegistry()
        for seller, fault in faults.all().items():
            snapshot.set(seller, fault)
        async with self._claim_lock:
            probe_id = await rnochsto.claim_probe_slot(
                pool,
                item.contract_id,
                item.probe_slot,
                item.canary_id,
                scheduled_at=item.due_at,
            )
            if probe_id is None:
                return
            self._live.add(probe_id)
        queued = False
        try:
            route = await rnogarou.resolve_internal_route(pool, item.contract_id)
            event_id = await rnogapil.reserve(pool, route, probe_id=probe_id)
        except Exception as error:  # noqa: BLE001
            await rnochsto.fail_probe(pool, probe_id, type(error).__name__)
            _LOG.error(
                "Probe %s reservation failed: %s", probe_id, type(error).__name__
            )
            return
        else:
            queued = True
        finally:
            if not queued:
                self._live.discard(probe_id)

        started = asyncio.Event()
        self._queued.setdefault(item.contract_id, set()).add(started)

        async def run() -> None:
            try:
                async with self._capacity:
                    self._mark_started(item.contract_id, started)
                    await execute_probe(
                        pool,
                        provider,
                        snapshot,
                        probe_id,
                        item.contract_id,
                        canary,
                        policy,
                        event_id=event_id,
                    )
            except asyncio.CancelledError:
                # Preserve the charge hold if delivery was ambiguous.
                await rnochsto.fail_probe(pool, probe_id, "CancelledError")
                raise
            finally:
                # A probe cancelled in the queue must release its buyer too.
                self._mark_started(item.contract_id, started)

        task = asyncio.create_task(run(), name=f"probe-{probe_id}")
        self._tasks.add(task)
        task.add_done_callback(self._finished)
        task.add_done_callback(lambda _: self._live.discard(probe_id))

    async def fail_abandoned(
        self,
        pool: psycopg_pool.AsyncConnectionPool,
        policy: rnochmod.ProbePolicy,
        now: datetime,
    ) -> Tuple[int, ...]:
        """
        Fail probes left unfinished by a crash, so their contracts can close.

        :return: ids of the failed probes
        """

        async with self._claim_lock:
            abandoned = await rnochsto.fail_abandoned_probes(
                pool,
                now,
                self._live,
                timeout_multiplier=policy.timeout_multiplier,
                minimum_timeout_s=rnochv2.TIMEOUT,
                grace_s=_ABANDONED_GRACE_S,
            )
        if abandoned:
            _LOG.warning("Failed abandoned probes: %s", abandoned)
        return abandoned

    async def wait_until_started(
        self, contract_id: int, *, timeout_s: Optional[float] = None
    ) -> bool:
        """
        Wait until no probe of `contract_id` is queued for a permit.

        Without this, a fast buyer finishes before its queued probes run, and the
        seller can recover before they reach it. Other contracts' probes are not
        waited for, and neither are answers.

        :param timeout_s: longest wait; default `_MAX_START_WAIT_S`
        :return: whether every probe started in time
        """
        if timeout_s is None:
            timeout_s = _MAX_START_WAIT_S
        queued = tuple(self._queued.get(contract_id, ()))
        if not queued:
            return True
        try:
            async with asyncio.timeout(timeout_s):
                for started in queued:
                    await started.wait()
        except TimeoutError:
            return False
        return True

    async def drain(self) -> None:
        """
        Finish all queued work before closing the provider or database.
        """
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


async def _claim_and_execute(
    pool: psycopg_pool.AsyncConnectionPool,
    provider: rnogapro.Provider,
    faults: rnogafau.FaultRegistry,
    item: rnochmod.ProbeScheduleItem,
    canary: rnochmod.Canary,
    policy: rnochmod.ProbePolicy,
) -> Tuple[Optional[rnochmod.ProbeExecution], Optional[str]]:
    """
    Claim a slot and isolate failures after the database claim succeeds.
    """
    probe_id = await rnochsto.claim_probe_slot(
        pool,
        item.contract_id,
        item.probe_slot,
        item.canary_id,
        scheduled_at=item.due_at,
    )
    if probe_id is None:
        return None, None
    try:
        execution = await execute_probe(
            pool,
            provider,
            faults,
            probe_id,
            item.contract_id,
            canary,
            policy,
        )
        return execution, None
    except Exception as error:  # noqa: BLE001
        message = "probe %s: %s" % (probe_id, type(error).__name__)
        _LOG.error("Could not execute %s", message)
        return None, message


async def run_due_probes(
    pool: psycopg_pool.AsyncConnectionPool,
    provider: rnogapro.Provider,
    faults: rnogafau.FaultRegistry,
    policy: rnochmod.ProbePolicy,
    schedule_secret: str,
    now: datetime,
    *,
    max_probes: Optional[int] = None,
    contract_id: Optional[int] = None,
    dispatcher: Optional[ProbeDispatcher] = None,
) -> ProbeCycleResult:
    """
    Schedule one pass.

    Gateway dispatchers return after claiming and queuing. Standalone callers
    wait for their bounded batches to finish.

    Each due slot is claimed with a database uniqueness constraint before I/O.
    The optional limit bounds periodic passes; one-shot callers drain all due
    items in bounded waves. Deferred contracts must await their queued evidence.
    Internal failure of one probe is recorded and does not stop later probes.
    """
    if max_probes is not None and max_probes < 1:
        raise ValueError("max_probes must be positive")
    if contract_id is None:
        contracts = await rnochsto.list_active_contracts(pool)
    else:
        contract = await rnochsto.get_contract(pool, contract_id)
        if contract is None or contract.state != "ACTIVE":
            return ProbeCycleResult((), ())
        contracts = (contract,)
    canaries = await rnochsto.load_active_canaries(pool, policy.bank_version)
    canaries_by_id: Dict[str, rnochmod.Canary] = {
        canary.canary_id: canary for canary in canaries
    }
    executions: List[rnochmod.ProbeExecution] = []
    errors = []
    due_items: List[rnochmod.ProbeScheduleItem] = []
    for contract in contracts:
        if contract.window_start is None:
            continue
        try:
            schedule = rnochprsc.build_probe_schedule(
                contract, canaries, schedule_secret
            )
            claimed_slots = await rnochsto.list_claimed_probe_slots(
                pool, contract.terms.contract_id
            )
            due = rnochprsc.get_due_probes(
                schedule,
                now,
                claimed_slots,
                buyer_tasks_started=contract.buyer_tasks_started,
            )
        except Exception as error:  # noqa: BLE001
            message = "contract %s: %s" % (
                contract.terms.contract_id,
                error,
            )
            _LOG.exception("Could not schedule probes for %s", message)
            errors.append(message)
            continue
        due_items.extend(due)
    # Earlier due slots take precedence across sellers and contracts. The
    # tiebreaker is deterministic even when multiple deadlines coincide.
    due_items.sort(
        key=lambda item: (item.due_at, item.contract_id, item.probe_slot)
    )
    deferred = ()
    if max_probes is not None:
        deferred = tuple(
            sorted({item.contract_id for item in due_items[max_probes:]})
        )
        due_items = due_items[:max_probes]
    if dispatcher is not None:
        for item in due_items:
            await dispatcher.submit(
                pool,
                provider,
                faults,
                item,
                canaries_by_id[item.canary_id],
                policy,
            )
        return ProbeCycleResult((), tuple(errors), deferred)
    for offset in range(0, len(due_items), policy.max_concurrency):
        batch = due_items[offset : offset + policy.max_concurrency]
        results = await asyncio.gather(
            *(
                _claim_and_execute(
                    pool,
                    provider,
                    faults,
                    item,
                    canaries_by_id[item.canary_id],
                    policy,
                )
                for item in batch
            ),
            return_exceptions=True,
        )
        # A claim-level failure is retried at the existing worker boundary.
        # Drain the whole in-flight batch first so no work escapes that boundary.
        for result in results:
            if isinstance(result, BaseException):
                raise result
            execution, error = result
            if execution is not None:
                executions.append(execution)
            if error is not None:
                errors.append(error)
    return ProbeCycleResult(tuple(executions), tuple(errors), deferred)
