"""Unit tests for SQLite WAL tile ledger, continental AppEEARS cursor, and v1->v2 migration."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

from pyrosync.domain.models.enums import SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import ShardScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort, TileCacheLedgerPort
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore


def test_tile_granule_ledger_claim_mark_recover_and_concurrency(tmp_path: Path) -> None:
    store = SqliteCheckpointStore(tmp_path / "ledger.db")
    assert isinstance(store, CheckpointStorePort)
    assert isinstance(store, TileCacheLedgerPort)

    obs_date = date(2025, 9, 8)
    assert store.has_tile_granule("h13v09", "MOD14A1", obs_date) is False

    # First claim wins; duplicate IN_PROGRESS claim loses
    assert (
        store.claim_tile_granule(
            "h13v09",
            "MOD14A1",
            obs_date,
            "https://example.invalid/mod14a1.tif",
            WorkUnitStatus.IN_PROGRESS,
        )
        is True
    )
    assert (
        store.claim_tile_granule(
            "h13v09",
            "MOD14A1",
            obs_date,
            "https://example.invalid/mod14a1.tif",
            WorkUnitStatus.IN_PROGRESS,
        )
        is False
    )
    assert store.has_tile_granule("h13v09", "MOD14A1", obs_date) is False

    # Failed tile can be re-claimed cleanly
    store.mark_tile_granule_status(
        "h13v09",
        "MOD14A1",
        obs_date,
        WorkUnitStatus.FAILED,
        row_count=0,
    )
    assert store.has_tile_granule("h13v09", "MOD14A1", obs_date) is False
    assert (
        store.claim_tile_granule(
            "h13v09",
            "MOD14A1",
            obs_date,
            "https://example.invalid/mod14a1.tif",
            WorkUnitStatus.IN_PROGRESS,
        )
        is True
    )

    # Completed tile stays cached and blocks duplicate claims
    store.mark_tile_granule_status(
        "h13v09",
        "MOD14A1",
        obs_date,
        WorkUnitStatus.COMPLETED,
        sha256="a" * 64,
        row_count=128,
    )
    assert store.has_tile_granule("h13v09", "MOD14A1", obs_date) is True
    assert (
        store.claim_tile_granule(
            "h13v09",
            "MOD14A1",
            obs_date,
            "https://example.invalid/mod14a1.tif",
            WorkUnitStatus.IN_PROGRESS,
        )
        is False
    )

    # Concurrent BEGIN IMMEDIATE race across 8 threads elects exactly 1 winner
    workers = 8
    barrier = threading.Barrier(workers)

    def _race_claim(idx: int) -> bool:
        barrier.wait()
        return store.claim_tile_granule(
            "h12v10",
            "VNP14A1",
            date(2025, 9, 9),
            f"https://example.invalid/worker-{idx}.h5",
            WorkUnitStatus.IN_PROGRESS,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_race_claim, range(workers)))
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == workers - 1


def test_continental_appeears_task_cursor_persistence(tmp_path: Path) -> None:
    store = SqliteCheckpointStore(tmp_path / "appeears.db")
    assert store.get_continental_appeears_task("SA", 2024, "MOD44B.061") is None

    store.save_continental_appeears_task("SA", 2024, "MOD44B.061", "task-sa-2024", "pending")
    assert store.get_continental_appeears_task("SA", 2024, "MOD44B.061") == (
        "task-sa-2024",
        "pending",
    )
    assert store.get_continental_appeears_task("NA", 2024, "MOD44B.061") is None

    store.save_continental_appeears_task("SA", 2024, "MOD44B.061", "task-sa-2024", "done")
    assert store.get_continental_appeears_task("SA", 2024, "MOD44B.061") == (
        "task-sa-2024",
        "done",
    )


def test_legacy_v1_region_id_sqlite_migrates_cleanly_to_v2_shard_id(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    now_iso = datetime(2025, 9, 10, 12, 0, tzinfo=UTC).isoformat()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE work_units (
                unit_key TEXT PRIMARY KEY,
                source_api TEXT NOT NULL,
                region_id TEXT NOT NULL,
                partition_key TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN ('PENDING','IN_PROGRESS','COMPLETED','FAILED')),
                external_job_id TEXT,
                payload_sha256 TEXT,
                row_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE partition_watermarks (
                sensor_family TEXT NOT NULL,
                region_id TEXT NOT NULL,
                sp_finalized_watermark TEXT,
                nrt_watermark TEXT,
                last_availability_max_sp TEXT,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (sensor_family, region_id)
            );
            CREATE TABLE partition_manifests (
                layer TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                region_id TEXT NOT NULL,
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                partition_manifest_hash TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                is_sp_finalized INTEGER NOT NULL CHECK(is_sp_finalized IN (0, 1)),
                committed_at_utc TEXT NOT NULL,
                PRIMARY KEY (layer, dataset_name, region_id, year, month)
            );
            CREATE TABLE appeears_tasks (
                task_name TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                region_id TEXT NOT NULL,
                product_bundle TEXT NOT NULL,
                date_window TEXT NOT NULL,
                status TEXT NOT NULL,
                submitted_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO work_units VALUES (
                'unit-legacy-1', 'FIRMS', '81817ffffffffff',
                'shard_id=81817ffffffffff/year=2025/month=9',
                'COMPLETED', NULL, 'hash-1', 15, NULL, ?
            )
            """,
            (now_iso,),
        )
        conn.execute(
            """
            INSERT INTO partition_watermarks VALUES (
                'MODIS', '81817ffffffffff', '2025-09-08', '2025-09-10', '2025-09-10', ?
            )
            """,
            (now_iso,),
        )
        conn.execute(
            """
            INSERT INTO partition_manifests VALUES (
                'bronze', 'bronze_firms_hotspots', '81817ffffffffff', 2025, 9,
                'manifest-hash-1', 15, 1, ?
            )
            """,
            (now_iso,),
        )
        conn.execute(
            """
            INSERT INTO appeears_tasks VALUES (
                'legacy-task-name', 'appeears-123', '81817ffffffffff', 'MCD12Q1.061',
                '2024-01-01..2024-12-31', 'done', ?, ?
            )
            """,
            (now_iso, now_iso),
        )
        conn.commit()

    migrated = SqliteCheckpointStore(db_path)

    # All pre-existing v1 records remain accessible after in-place v2 schema migration
    assert migrated.get_work_unit_status("unit-legacy-1") == WorkUnitStatus.COMPLETED
    wm = migrated.get_watermark(SensorFamily.MODIS, "81817ffffffffff")
    assert wm is not None
    assert wm.sp_finalized_watermark == date(2025, 9, 8)
    assert migrated.is_partition_finalized(
        "bronze",
        "bronze_firms_hotspots",
        ShardScope(shard_id="81817ffffffffff", year=2025, month=9),
    )
    assert migrated.get_appeears_task("legacy-task-name") == ("appeears-123", "done")

    # Verify new v2 schema columns and new tables cleanly exist
    with closing(sqlite3.connect(db_path)) as conn:
        user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        assert user_ver == 2
        for table in (
            "work_units",
            "partition_watermarks",
            "partition_manifests",
            "appeears_tasks",
        ):
            cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert "shard_id" in cols
            assert "region_id" not in cols
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"tile_granules", "continental_appeears_tasks"}.issubset(tables)

    # Writes work cleanly post-migration
    migrated.upsert_work_unit(
        "unit-post-mig",
        SourceAPI.POWER,
        "81817ffffffffff",
        "shard_id=81817ffffffffff/year=2025/month=9",
        WorkUnitStatus.COMPLETED,
        row_count=7,
    )
    assert migrated.get_work_unit_status("unit-post-mig") == WorkUnitStatus.COMPLETED
