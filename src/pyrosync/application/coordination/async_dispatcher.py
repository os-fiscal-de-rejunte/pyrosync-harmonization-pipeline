"""Bounded asyncio TaskGroup + ThreadPoolExecutor work-unit dispatcher."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pyrosync.application.dto.partition_plan import PartitionWorkUnit
from pyrosync.domain.models.enums import WorkUnitStatus
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort


@dataclass(frozen=True, slots=True)
class DispatchItemResult[TResult]:
    """Per-unit execution outcome produced by AsyncDispatcher."""

    unit: PartitionWorkUnit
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
        if not units:
            return []

        semaphore = asyncio.Semaphore(self._max_concurrency)
        outcomes: list[DispatchItemResult[TResult] | None] = [None] * len(units)

        async def _run_one(idx: int, unit: PartitionWorkUnit) -> None:
            existing_status = self._checkpoints.get_work_unit_status(unit.unit_key)
            if skip_completed and existing_status == WorkUnitStatus.COMPLETED:
                self._metrics.increment(
                    "work_unit.skipped",
                    source_api=unit.source_api.value,
                    region_id=unit.region_id,
                )
                outcomes[idx] = DispatchItemResult(unit=unit, skipped=True)
                return

            async with semaphore:
                self._checkpoints.upsert_work_unit(
                    unit.unit_key,
                    unit.source_api,
                    unit.region_id,
                    unit.partition_key,
                    WorkUnitStatus.IN_PROGRESS,
                )
                t0 = time.perf_counter()
                try:
                    value = await worker(unit)
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._checkpoints.upsert_work_unit(
                        unit.unit_key,
                        unit.source_api,
                        unit.region_id,
                        unit.partition_key,
                        WorkUnitStatus.FAILED,
                        error_message=str(exc),
                    )
                    self._metrics.increment(
                        "work_unit.failed",
                        source_api=unit.source_api.value,
                        region_id=unit.region_id,
                    )
                    self._metrics.observe(
                        "work_unit.duration_ms",
                        elapsed_ms,
                        source_api=unit.source_api.value,
                    )
                    self._logger.error(
                        "work_unit_failed",
                        unit_key=unit.unit_key,
                        source_api=unit.source_api.value,
                        region_id=unit.region_id,
                        error=str(exc),
                    )
                    if fail_fast:
                        raise
                    outcomes[idx] = DispatchItemResult(unit=unit, error=str(exc))
                    return

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._checkpoints.upsert_work_unit(
                    unit.unit_key,
                    unit.source_api,
                    unit.region_id,
                    unit.partition_key,
                    WorkUnitStatus.COMPLETED,
                )
                self._metrics.increment(
                    "work_unit.completed",
                    source_api=unit.source_api.value,
                    region_id=unit.region_id,
                )
                self._metrics.observe(
                    "work_unit.duration_ms",
                    elapsed_ms,
                    source_api=unit.source_api.value,
                )
                outcomes[idx] = DispatchItemResult(unit=unit, result=value)

        async with asyncio.TaskGroup() as tg:
            for idx, unit in enumerate(units):
                tg.create_task(_run_one(idx, unit))

        return [item for item in outcomes if item is not None]
