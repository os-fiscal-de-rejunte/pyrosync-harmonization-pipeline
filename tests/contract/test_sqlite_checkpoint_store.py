"""Contract tests for SqliteCheckpointStore WAL ACID ledgers and concurrency."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from pyrosync.domain.models.entities import PartitionWatermark
from pyrosync.domain.models.enums import SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import PartitionScope
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore


def test_sqlite_checkpoint_store_wal_and_crud_lifecycles(
    lakehouse_dirs: dict[str, Path],
) -> None:
    db_path = lakehouse_dirs["checkpoints"] / "pyrosync_state.db"
    store = SqliteCheckpointStore(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    # Work units lifecycle
    unit_key = "FIRMS:cerrado_matopiba:2025-09"
    assert store.get_work_unit_status(unit_key) is None
    store.upsert_work_unit(
        unit_key,
        SourceAPI.FIRMS,
        "cerrado_matopiba",
        "region_id=cerrado_matopiba/year=2025/month=9",
        WorkUnitStatus.IN_PROGRESS,
        payload_sha256="abc123",
    )
    assert store.get_work_unit_status(unit_key) == WorkUnitStatus.IN_PROGRESS
    store.upsert_work_unit(
        unit_key,
        SourceAPI.FIRMS,
        "cerrado_matopiba",
        "region_id=cerrado_matopiba/year=2025/month=9",
        WorkUnitStatus.COMPLETED,
        row_count=128,
    )
    assert store.get_work_unit_status(unit_key) == WorkUnitStatus.COMPLETED

    # Watermark lifecycle
    assert store.get_watermark(SensorFamily.MODIS, "cerrado_matopiba") is None
    wm = PartitionWatermark(
        sensor_family=SensorFamily.MODIS,
        region_id="cerrado_matopiba",
        sp_finalized_watermark=date(2025, 9, 10),
        nrt_watermark=date(2025, 9, 15),
        last_availability_max_sp=date(2025, 9, 12),
        updated_at_utc=datetime(2025, 9, 15, 18, 0, tzinfo=UTC),
    )
    store.upsert_watermark(wm)
    assert store.get_watermark(SensorFamily.MODIS, "cerrado_matopiba") == wm

    null_wm = PartitionWatermark(
        sensor_family=SensorFamily.VIIRS,
        region_id="pantanal_basin",
        sp_finalized_watermark=None,
        nrt_watermark=None,
        last_availability_max_sp=None,
        updated_at_utc=datetime(2025, 9, 15, 19, 0, tzinfo=UTC),
    )
    store.upsert_watermark(null_wm)
    assert store.get_watermark(SensorFamily.VIIRS, "pantanal_basin") == null_wm

    # Partition manifests lifecycle
    scope = PartitionScope(region_id="cerrado_matopiba", year=2025, month=9)
    assert not store.is_partition_finalized("silver", "silver_firms_detections", scope)
    store.record_partition_manifest(
        "silver", "silver_firms_detections", scope, "hash-nrt", 100, is_sp_finalized=False
    )
    assert not store.is_partition_finalized("silver", "silver_firms_detections", scope)
    store.record_partition_manifest(
        "silver", "silver_firms_detections", scope, "hash-sp", 95, is_sp_finalized=True
    )
    assert store.is_partition_finalized("silver", "silver_firms_detections", scope)

    # AppEEARS task lifecycle
    assert store.get_appeears_task("cerrado_2025_landcover") is None
    store.save_appeears_task(
        "cerrado_2025_landcover",
        "task-uuid-1",
        "cerrado_matopiba",
        "MCD12Q1.061",
        "2025-01-01..2025-12-31",
        "processing",
    )
    assert store.get_appeears_task("cerrado_2025_landcover") == ("task-uuid-1", "processing")
    store.save_appeears_task(
        "cerrado_2025_landcover",
        "task-uuid-1",
        "cerrado_matopiba",
        "MCD12Q1.061",
        "2025-01-01..2025-12-31",
        "done",
    )
    assert store.get_appeears_task("cerrado_2025_landcover") == ("task-uuid-1", "done")


def test_sqlite_checkpoint_store_concurrent_begin_immediate_writes(
    lakehouse_dirs: dict[str, Path],
) -> None:
    store = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "concurrent.db")

    def _write_unit(idx: int) -> None:
        store.upsert_work_unit(
            f"unit-{idx}",
            SourceAPI.POWER,
            "pantanal_basin",
            f"region_id=pantanal_basin/year=2025/month={(idx % 12) + 1}",
            WorkUnitStatus.COMPLETED,
            row_count=idx,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_write_unit, range(48)))

    for idx in range(48):
        assert store.get_work_unit_status(f"unit-{idx}") == WorkUnitStatus.COMPLETED


def test_sqlite_checkpoint_store_write_tx_rollback_on_failure(
    lakehouse_dirs: dict[str, Path],
) -> None:
    store = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "rollback.db")
    store.upsert_work_unit(
        "unit-committed",
        SourceAPI.FIRMS,
        "cerrado_matopiba",
        "region_id=cerrado_matopiba/year=2025/month=9",
        WorkUnitStatus.COMPLETED,
        row_count=10,
    )

    with pytest.raises(RuntimeError, match="forced failure"), store._write_tx() as conn:
        conn.execute(
            """
            INSERT INTO work_units (
                unit_key, source_api, region_id, partition_key, status,
                external_job_id, payload_sha256, row_count, error_message, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "unit-rolled-back",
                "FIRMS",
                "cerrado_matopiba",
                "region_id=cerrado_matopiba/year=2025/month=10",
                "IN_PROGRESS",
                None,
                None,
                0,
                None,
                "2025-09-15T18:00:00+00:00",
            ),
        )
        raise RuntimeError("forced failure")

    assert store.get_work_unit_status("unit-committed") == WorkUnitStatus.COMPLETED
    assert store.get_work_unit_status("unit-rolled-back") is None
