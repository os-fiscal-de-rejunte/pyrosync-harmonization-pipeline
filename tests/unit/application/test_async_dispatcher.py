"""Unit tests for AsyncDispatcher concurrency capping, checkpoints, and error modes."""

from __future__ import annotations

import asyncio
from datetime import date

import pytest

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.dto.partition_plan import PartitionWorkUnit
from pyrosync.domain.models.entities import PartitionWatermark
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import DateWindow, ShardScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort


class _StubCheckpointStore(CheckpointStorePort):
    def __init__(self, initial: dict[str, WorkUnitStatus] | None = None) -> None:
        self.statuses: dict[str, WorkUnitStatus] = dict(initial or {})
        self.transitions: list[tuple[str, WorkUnitStatus, str | None]] = []

    def get_work_unit_status(self, unit_key: str) -> WorkUnitStatus | None:
        return self.statuses.get(unit_key)

    def upsert_work_unit(
        self,
        unit_key: str,
        source_api: SourceAPI,
        shard_id: str,
        partition_key: str,
        status: WorkUnitStatus,
        *,
        external_job_id: str | None = None,
        payload_sha256: str | None = None,
        row_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        self.statuses[unit_key] = status
        self.transitions.append((unit_key, status, error_message))

    def get_watermark(
        self, sensor_family: SensorFamily, shard_id: str
    ) -> PartitionWatermark | None:
        return None

    def upsert_watermark(self, watermark: PartitionWatermark) -> None:
        return None

    def record_partition_manifest(
        self,
        layer: str,
        dataset_name: str,
        scope: ShardScope,
        manifest_hash: str,
        row_count: int,
        is_sp_finalized: bool,
    ) -> None:
        return None

    def is_partition_finalized(self, layer: str, dataset_name: str, scope: ShardScope) -> bool:
        return False

    def get_appeears_task(self, task_name: str) -> tuple[str, str] | None:
        return None

    def save_appeears_task(
        self,
        task_name: str,
        task_id: str,
        shard_id: str,
        product_bundle: str,
        date_window: str,
        status: str,
    ) -> None:
        return None


class _StubLogger(TelemetryLoggerPort):
    def __init__(self) -> None:
        self.errors: list[tuple[str, dict[str, object]]] = []

    def info(self, event: str, **fields: object) -> None:
        return None

    def warning(self, event: str, **fields: object) -> None:
        return None

    def error(self, event: str, **fields: object) -> None:
        self.errors.append((event, fields))


class _StubMetrics(MetricsCollectorPort):
    def __init__(self) -> None:
        self.counters: dict[str, float] = {}

    def increment(self, metric: str, value: float = 1.0, **tags: str) -> None:
        self.counters[metric] = self.counters.get(metric, 0.0) + value

    def observe(self, metric: str, value: float, **tags: str) -> None:
        return None


def _make_units(count: int) -> list[PartitionWorkUnit]:
    win = DateWindow(date(2025, 9, 1), date(2025, 9, 5))
    return [
        PartitionWorkUnit(
            unit_key=f"unit_{i:02d}",
            source_api=SourceAPI.FIRMS,
            shard_id="81817ffffffffff",
            product="VIIRS_NOAA20_SP",
            tier=ProcessingTier.SP,
            window=win,
            tile=None,
            partition_key="shard_id=81817ffffffffff/year=2025/month=9",
            target_dataset="bronze_firms_hotspots",
            partition_tuple=("81817ffffffffff", 2025, 9),
            is_finalized_sp=False,
        )
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_dispatcher_caps_concurrency_and_skips_completed_units() -> None:
    units = _make_units(10)
    store = _StubCheckpointStore(
        initial={"unit_00": WorkUnitStatus.COMPLETED, "unit_05": WorkUnitStatus.COMPLETED}
    )
    logger = _StubLogger()
    metrics = _StubMetrics()

    in_flight = 0
    peak_in_flight = 0
    executed: list[str] = []

    async def worker(unit: PartitionWorkUnit) -> str:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        executed.append(unit.unit_key)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return unit.unit_key.upper()

    async with AsyncDispatcher(store, logger, metrics, max_concurrency=3, max_workers=2) as disp:
        assert disp.executor is not None
        results = await disp.dispatch_units(units, worker, skip_completed=True)

    assert disp._executor is None
    assert peak_in_flight <= 3
    assert len(results) == 10
    assert len(executed) == 8
    assert results[0].skipped is True
    assert results[5].skipped is True
    assert results[1].result == "UNIT_01"
    assert metrics.counters["work_unit.skipped"] == 2.0
    assert metrics.counters["work_unit.completed"] == 8.0


@pytest.mark.asyncio
async def test_dispatcher_error_isolation_and_fail_fast() -> None:
    units = _make_units(4)
    store = _StubCheckpointStore()
    logger = _StubLogger()
    metrics = _StubMetrics()

    async def flaky_worker(unit: PartitionWorkUnit) -> int:
        if unit.unit_key == "unit_02":
            raise RuntimeError("transient_429")
        return 1

    disp = AsyncDispatcher(store, logger, metrics, max_concurrency=4, max_workers=1)
    try:
        results = await disp.dispatch_units(units, flaky_worker, fail_fast=False)
    finally:
        disp.close()

    assert store.statuses["unit_02"] == WorkUnitStatus.FAILED
    assert store.statuses["unit_00"] == WorkUnitStatus.COMPLETED
    assert store.statuses["unit_03"] == WorkUnitStatus.COMPLETED
    assert results[2].error == "transient_429"
    assert metrics.counters["work_unit.failed"] == 1.0
    assert len(logger.errors) == 1

    # fail_fast=True aborts TaskGroup with ExceptionGroup
    store_ff = _StubCheckpointStore()
    disp_ff = AsyncDispatcher(store_ff, logger, metrics, max_concurrency=2, max_workers=1)
    with pytest.raises(ExceptionGroup):
        await disp_ff.dispatch_units(units, flaky_worker, fail_fast=True)
    disp_ff.close()

    # Empty input fast-path and invalid parameter validation
    assert await disp_ff.dispatch_units([], flaky_worker) == []
    with pytest.raises(ValueError):
        AsyncDispatcher(store_ff, logger, metrics, max_concurrency=0)
    with pytest.raises(ValueError):
        AsyncDispatcher(store_ff, logger, metrics, max_workers=0)
