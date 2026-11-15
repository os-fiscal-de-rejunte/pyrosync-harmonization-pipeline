"""ACID SQLite WAL checkpoint, watermark, partition manifest, and AppEEARS task ledger."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from pyrosync.domain.models.entities import PartitionWatermark
from pyrosync.domain.models.enums import SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import ShardScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort, TileCacheLedgerPort

_LEGACY_V1_TABLES: tuple[str, ...] = (
    "work_units",
    "partition_watermarks",
    "partition_manifests",
    "appeears_tasks",
)

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS work_units (
        unit_key TEXT PRIMARY KEY,
        source_api TEXT NOT NULL,
        shard_id TEXT NOT NULL,
        partition_key TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('PENDING','IN_PROGRESS','COMPLETED','FAILED')),
        external_job_id TEXT,
        payload_sha256 TEXT,
        row_count INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS partition_watermarks (
        sensor_family TEXT NOT NULL,
        shard_id TEXT NOT NULL,
        sp_finalized_watermark TEXT,
        nrt_watermark TEXT,
        last_availability_max_sp TEXT,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (sensor_family, shard_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS partition_manifests (
        layer TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        shard_id TEXT NOT NULL,
        year INTEGER NOT NULL,
        month INTEGER NOT NULL,
        partition_manifest_hash TEXT NOT NULL,
        row_count INTEGER NOT NULL,
        is_sp_finalized INTEGER NOT NULL CHECK(is_sp_finalized IN (0, 1)),
        committed_at_utc TEXT NOT NULL,
        PRIMARY KEY (layer, dataset_name, shard_id, year, month)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS appeears_tasks (
        task_name TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        shard_id TEXT NOT NULL,
        product_bundle TEXT NOT NULL,
        date_window TEXT NOT NULL,
        status TEXT NOT NULL,
        submitted_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tile_granules (
        tile_id TEXT NOT NULL,
        product TEXT NOT NULL,
        obs_date TEXT NOT NULL,
        source_uri TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('PENDING','IN_PROGRESS','COMPLETED','FAILED')),
        payload_sha256 TEXT,
        row_count INTEGER NOT NULL DEFAULT 0,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (tile_id, product, obs_date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS continental_appeears_tasks (
        continent_code TEXT NOT NULL,
        year INTEGER NOT NULL,
        product TEXT NOT NULL,
        task_id TEXT NOT NULL,
        status TEXT NOT NULL,
        submitted_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (continent_code, year, product)
    )
    """,
)


class SqliteCheckpointStore(CheckpointStorePort, TileCacheLedgerPort):
    """SQLite WAL state ledger using explicit BEGIN IMMEDIATE transactions on all mutations."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _initialize_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._migrate_v1_region_id_to_v2_shard_id(conn)
                for ddl in _SCHEMA_STATEMENTS:
                    conn.execute(ddl)
                conn.execute("PRAGMA user_version = 2;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    @staticmethod
    def _migrate_v1_region_id_to_v2_shard_id(conn: sqlite3.Connection) -> None:
        for table_name in _LEGACY_V1_TABLES:
            rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            if not rows:
                continue
            cols = {str(r["name"]) for r in rows}
            if "region_id" in cols and "shard_id" not in cols:
                conn.execute(f"ALTER TABLE {table_name} RENAME COLUMN region_id TO shard_id")

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def get_work_unit_status(self, unit_key: str) -> WorkUnitStatus | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT status FROM work_units WHERE unit_key = ?",
                (unit_key,),
            ).fetchone()
        return WorkUnitStatus(str(row["status"])) if row is not None else None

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
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO work_units (
                    unit_key, source_api, shard_id, partition_key, status,
                    external_job_id, payload_sha256, row_count, error_message, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(unit_key) DO UPDATE SET
                    source_api = excluded.source_api,
                    shard_id = excluded.shard_id,
                    partition_key = excluded.partition_key,
                    status = excluded.status,
                    external_job_id = COALESCE(
                        excluded.external_job_id, work_units.external_job_id
                    ),
                    payload_sha256 = COALESCE(excluded.payload_sha256, work_units.payload_sha256),
                    row_count = excluded.row_count,
                    error_message = excluded.error_message,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    unit_key,
                    source_api.value,
                    shard_id,
                    partition_key,
                    status.value,
                    external_job_id,
                    payload_sha256,
                    row_count,
                    error_message,
                    now_iso,
                ),
            )

    def get_watermark(
        self, sensor_family: SensorFamily, shard_id: str
    ) -> PartitionWatermark | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT sensor_family, shard_id, sp_finalized_watermark, nrt_watermark,
                       last_availability_max_sp, updated_at_utc
                FROM partition_watermarks
                WHERE sensor_family = ? AND shard_id = ?
                """,
                (sensor_family.value, shard_id),
            ).fetchone()
        if row is None:
            return None
        return PartitionWatermark(
            sensor_family=SensorFamily(str(row["sensor_family"])),
            shard_id=str(row["shard_id"]),
            sp_finalized_watermark=(
                date.fromisoformat(row["sp_finalized_watermark"])
                if row["sp_finalized_watermark"] is not None
                else None
            ),
            nrt_watermark=(
                date.fromisoformat(row["nrt_watermark"])
                if row["nrt_watermark"] is not None
                else None
            ),
            last_availability_max_sp=(
                date.fromisoformat(row["last_availability_max_sp"])
                if row["last_availability_max_sp"] is not None
                else None
            ),
            updated_at_utc=datetime.fromisoformat(str(row["updated_at_utc"])),
        )

    def upsert_watermark(self, watermark: PartitionWatermark) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO partition_watermarks (
                    sensor_family, shard_id, sp_finalized_watermark, nrt_watermark,
                    last_availability_max_sp, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(sensor_family, shard_id) DO UPDATE SET
                    sp_finalized_watermark = excluded.sp_finalized_watermark,
                    nrt_watermark = excluded.nrt_watermark,
                    last_availability_max_sp = excluded.last_availability_max_sp,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    watermark.sensor_family.value,
                    watermark.shard_id,
                    watermark.sp_finalized_watermark.isoformat()
                    if watermark.sp_finalized_watermark is not None
                    else None,
                    watermark.nrt_watermark.isoformat()
                    if watermark.nrt_watermark is not None
                    else None,
                    watermark.last_availability_max_sp.isoformat()
                    if watermark.last_availability_max_sp is not None
                    else None,
                    watermark.updated_at_utc.isoformat(),
                ),
            )

    def record_partition_manifest(
        self,
        layer: str,
        dataset_name: str,
        scope: ShardScope,
        manifest_hash: str,
        row_count: int,
        is_sp_finalized: bool,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO partition_manifests (
                    layer, dataset_name, shard_id, year, month,
                    partition_manifest_hash, row_count, is_sp_finalized, committed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(layer, dataset_name, shard_id, year, month) DO UPDATE SET
                    partition_manifest_hash = excluded.partition_manifest_hash,
                    row_count = excluded.row_count,
                    is_sp_finalized = excluded.is_sp_finalized,
                    committed_at_utc = excluded.committed_at_utc
                """,
                (
                    layer,
                    dataset_name,
                    scope.shard_id,
                    scope.year,
                    scope.month,
                    manifest_hash,
                    row_count,
                    1 if is_sp_finalized else 0,
                    now_iso,
                ),
            )

    def is_partition_finalized(self, layer: str, dataset_name: str, scope: ShardScope) -> bool:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT is_sp_finalized FROM partition_manifests
                WHERE layer = ? AND dataset_name = ? AND shard_id = ? AND year = ? AND month = ?
                """,
                (layer, dataset_name, scope.shard_id, scope.year, scope.month),
            ).fetchone()
        return bool(row is not None and int(row["is_sp_finalized"]) == 1)

    def get_appeears_task(self, task_name: str) -> tuple[str, str] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT task_id, status FROM appeears_tasks WHERE task_name = ?",
                (task_name,),
            ).fetchone()
        return (str(row["task_id"]), str(row["status"])) if row is not None else None

    def save_appeears_task(
        self,
        task_name: str,
        task_id: str,
        shard_id: str,
        product_bundle: str,
        date_window: str,
        status: str,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO appeears_tasks (
                    task_name, task_id, shard_id, product_bundle, date_window,
                    status, submitted_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_name) DO UPDATE SET
                    task_id = excluded.task_id,
                    shard_id = excluded.shard_id,
                    product_bundle = excluded.product_bundle,
                    date_window = excluded.date_window,
                    status = excluded.status,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    task_name,
                    task_id,
                    shard_id,
                    product_bundle,
                    date_window,
                    status,
                    now_iso,
                    now_iso,
                ),
            )

    def has_tile_granule(self, tile_id: str, product: str, obs_date: date) -> bool:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT status FROM tile_granules
                WHERE tile_id = ? AND product = ? AND obs_date = ?
                """,
                (tile_id, product, obs_date.isoformat()),
            ).fetchone()
        return bool(row is not None and str(row["status"]) == WorkUnitStatus.COMPLETED.value)

    def claim_tile_granule(
        self,
        tile_id: str,
        product: str,
        obs_date: date,
        source_uri: str,
        status: WorkUnitStatus,
    ) -> bool:
        now_iso = datetime.now(UTC).isoformat()
        obs_iso = obs_date.isoformat()
        with self._write_tx() as conn:
            existing = conn.execute(
                """
                SELECT status FROM tile_granules
                WHERE tile_id = ? AND product = ? AND obs_date = ?
                """,
                (tile_id, product, obs_iso),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO tile_granules (
                        tile_id, product, obs_date, source_uri, status,
                        payload_sha256, row_count, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, NULL, 0, ?)
                    """,
                    (tile_id, product, obs_iso, source_uri, status.value, now_iso),
                )
                return True
            cur_status = str(existing["status"])
            if cur_status in (WorkUnitStatus.IN_PROGRESS.value, WorkUnitStatus.COMPLETED.value):
                return False
            conn.execute(
                """
                UPDATE tile_granules
                SET source_uri = ?, status = ?, updated_at_utc = ?
                WHERE tile_id = ? AND product = ? AND obs_date = ?
                """,
                (source_uri, status.value, now_iso, tile_id, product, obs_iso),
            )
            return True

    def mark_tile_granule_status(
        self,
        tile_id: str,
        product: str,
        obs_date: date,
        status: WorkUnitStatus,
        *,
        sha256: str | None = None,
        row_count: int = 0,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        obs_iso = obs_date.isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO tile_granules (
                    tile_id, product, obs_date, source_uri, status,
                    payload_sha256, row_count, updated_at_utc
                ) VALUES (?, ?, ?, '', ?, ?, ?, ?)
                ON CONFLICT(tile_id, product, obs_date) DO UPDATE SET
                    status = excluded.status,
                    payload_sha256 = COALESCE(
                        excluded.payload_sha256, tile_granules.payload_sha256
                    ),
                    row_count = excluded.row_count,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (tile_id, product, obs_iso, status.value, sha256, row_count, now_iso),
            )

    def get_continental_appeears_task(
        self,
        continent_code: str,
        year: int,
        product: str,
    ) -> tuple[str, str] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT task_id, status FROM continental_appeears_tasks
                WHERE continent_code = ? AND year = ? AND product = ?
                """,
                (continent_code, year, product),
            ).fetchone()
        return (str(row["task_id"]), str(row["status"])) if row is not None else None

    def save_continental_appeears_task(
        self,
        continent_code: str,
        year: int,
        product: str,
        task_id: str,
        status: str,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO continental_appeears_tasks (
                    continent_code, year, product, task_id, status,
                    submitted_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(continent_code, year, product) DO UPDATE SET
                    task_id = excluded.task_id,
                    status = excluded.status,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (continent_code, year, product, task_id, status, now_iso, now_iso),
            )
