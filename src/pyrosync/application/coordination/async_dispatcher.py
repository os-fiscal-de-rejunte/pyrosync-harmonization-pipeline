"""Bounded asyncio TaskGroup + ThreadPoolExecutor work-unit dispatcher."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pyrosync.application.dto.partition_plan import PartitionWorkUnit
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI, WorkUnitStatus
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort


@dataclass(frozen=True, slots=True)
class DispatchItemResult[TResult]:
    """Per-unit execution outcome produced by AsyncDispatcher."""

    unit: PartitionWorkUnit
    result: TResult | None = None
    skipped: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class GlobalDispatchItemResult[TResult]:
    """Global batch work-unit execution outcome produced by AsyncDispatcher."""

    unit: GlobalWorkUnit
    result: TResult | None = None
    skipped: bool = False
    error: str | None = None


class AsyncDispatcher:
    """Executes PartitionWorkUnits with bounded concurrency, checkpoints, and metrics."""

    def __init__(
        self,
        checkpoint_store: CheckpointStorePort,
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
        *,
        max_concurrency: int = 8,
        max_workers: int = 4,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self._checkpoints = checkpoint_store
        self._logger = logger
        self._metrics = metrics
        self._max_concurrency = max_concurrency
        self._max_workers = max_workers
        self._executor: ThreadPoolExecutor | None = None

    @property
    def executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers, thread_name_prefix="pyrosync-io"
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    async def __aenter__(self) -> AsyncDispatcher:
        _ = self.executor
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.close()

    async def dispatch_units[TResult](
        self,
        units: Sequence[PartitionWorkUnit],
        worker: Callable[[PartitionWorkUnit], Awaitable[TResult]],
        *,
        fail_fast: bool = False,
        skip_completed: bool = True,
    ) -> list[DispatchItemResult[TResult]]:
        """Runs worker across units under Semaphore + TaskGroup with checkpoint tracking."""
        return await self._dispatch_keyed_units(
            units=units,
            key_fn=lambda u: (u.unit_key, u.source_api, u.shard_id, u.partition_key),
            worker=worker,
            outcome_factory=lambda u, res, sk, err: DispatchItemResult(
                unit=u, result=res, skipped=sk, error=err
            ),
            fail_fast=fail_fast,
            skip_completed=skip_completed,
        )

    async def dispatch_global_units[TResult](
        self,
        units: Sequence[GlobalWorkUnit],
        worker: Callable[[GlobalWorkUnit], Awaitable[TResult]],
        *,
        fail_fast: bool = False,
        skip_completed: bool = True,
    ) -> list[GlobalDispatchItemResult[TResult]]:
        """Runs worker across GlobalWorkUnits under bounded concurrency + checkpoints."""
        return await self._dispatch_keyed_units(
            units=units,
            key_fn=lambda u: (
                u.unit_id,
                u.source_api,
                "global",
                f"global/{u.product}/{u.window.start.isoformat()}/{u.tile_id or 'all'}",
            ),
            worker=worker,
            outcome_factory=lambda u, res, sk, err: GlobalDispatchItemResult(
                unit=u, result=res, skipped=sk, error=err
            ),
            fail_fast=fail_fast,
            skip_completed=skip_completed,
        )

    async def _dispatch_keyed_units[TUnit, TResult, TOutcome](
        self,
        *,
        units: Sequence[TUnit],
        key_fn: Callable[[TUnit], tuple[str, SourceAPI, str, str]],
        worker: Callable[[TUnit], Awaitable[TResult]],
        outcome_factory: Callable[[TUnit, TResult | None, bool, str | None], TOutcome],
        fail_fast: bool,
        skip_completed: bool,
    ) -> list[TOutcome]:
        if not units:
            return []

        semaphore = asyncio.Semaphore(self._max_concurrency)
        outcomes: list[TOutcome | None] = [None] * len(units)

        async def _run_one(idx: int, unit: TUnit) -> None:
            unit_key, source_api, shard_id, partition_key = key_fn(unit)
            existing_status = self._checkpoints.get_work_unit_status(unit_key)
            if skip_completed and existing_status == WorkUnitStatus.COMPLETED:
                self._metrics.increment(
                    "work_unit.skipped",
                    source_api=source_api.value,
                    shard_id=shard_id,
                )
                outcomes[idx] = outcome_factory(unit, None, True, None)
                return

            async with semaphore:
                self._checkpoints.upsert_work_unit(
                    unit_key,
                    source_api,
                    shard_id,
                    partition_key,
                    WorkUnitStatus.IN_PROGRESS,
                )
                t0 = time.perf_counter()
                try:
                    value = await worker(unit)
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._checkpoints.upsert_work_unit(
                        unit_key,
                        source_api,
                        shard_id,
                        partition_key,
                        WorkUnitStatus.FAILED,
                        error_message=str(exc),
                    )
                    self._metrics.increment(
                        "work_unit.failed",
                        source_api=source_api.value,
                        shard_id=shard_id,
                    )
                    self._metrics.observe(
                        "work_unit.duration_ms",
                        elapsed_ms,
                        source_api=source_api.value,
                    )
                    self._logger.error(
                        "work_unit_failed",
                        unit_key=unit_key,
                        source_api=source_api.value,
                        shard_id=shard_id,
                        error=str(exc),
                    )
                    if fail_fast:
                        raise
                    outcomes[idx] = outcome_factory(unit, None, False, str(exc))
                    return

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._checkpoints.upsert_work_unit(
                    unit_key,
                    source_api,
                    shard_id,
                    partition_key,
                    WorkUnitStatus.COMPLETED,
                )
                self._metrics.increment(
                    "work_unit.completed",
                    source_api=source_api.value,
                    shard_id=shard_id,
                )
                self._metrics.observe(
                    "work_unit.duration_ms",
                    elapsed_ms,
                    source_api=source_api.value,
                )
                outcomes[idx] = outcome_factory(unit, value, False, None)

        async with asyncio.TaskGroup() as tg:
            for idx, unit in enumerate(units):
                tg.create_task(_run_one(idx, unit))

        return [item for item in outcomes if item is not None]
