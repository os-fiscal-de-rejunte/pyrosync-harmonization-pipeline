"""Offline unit and CLI tests for Neon/PostgreSQL Medallion sink and mirroring repo."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import polars as pl
import psycopg
import pyarrow as pa
import pytest
from typer.testing import CliRunner

from pyrosync.cli.main import app
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    DATASET_SCHEMAS,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA,
    HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import PersistenceError, SchemaDriftError
from pyrosync.domain.ports.repositories import MedallionDatabaseSinkPort
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import (
    HOT_MEDALLION_DATASET_SPECS,
    MEDALLION_DATASET_SPECS,
    MirroringPartitionedParquetRepository,
    PostgresMedallionSink,
    arrow_type_to_postgres,
    build_create_table_sql,
    redact_dsn,
)
from pyrosync.infrastructure.persistence.selective_hot_sink import (
    BoundedHotTierSyncPolicy,
    SelectiveHotGoldMirrorRepository,
)

_RUNNER = CliRunner()


class _FakeCopy:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __enter__(self) -> _FakeCopy:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def write(self, data: bytes | str) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self._chunks.append(raw)


class _FakeCursor:
    def __init__(self, conn: _FakeConnection) -> None:
        self._conn = conn
        self._last_rows: list[tuple[Any, ...]] = []
        self.rowcount = 0

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> None:
        if self._conn.fail_on_next_execute:
            self._conn.fail_on_next_execute = False
            raise psycopg.OperationalError("SSL SYSCALL error: EOF detected")
        sql_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._conn.executed.append((sql_str, params))
        if (
            "information_schema.columns" in sql_str
            and isinstance(params, tuple)
            and len(params) == 2
        ):
            existing = self._conn.existing_columns.get((str(params[0]), str(params[1])), [])
            self._last_rows = [(col,) for col in existing]
            self.rowcount = len(self._last_rows)
        elif sql_str.startswith("DELETE FROM "):
            self._last_rows = []
            self.rowcount = self._conn.delete_rowcount
        else:
            self._last_rows = []
            self.rowcount = 0

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._last_rows)

    def executemany(self, query: Any, params_seq: Sequence[tuple[Any, ...]]) -> None:
        sql_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._conn.executed.append((sql_str, list(params_seq)))

    def copy(self, query: Any) -> _FakeCopy:
        sql_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        chunks: list[bytes] = []
        self._conn.copied.append((sql_str, chunks))
        return _FakeCopy(chunks)


class _FakeConnection:
    def __init__(
        self,
        *,
        fail_first_execute: bool = False,
        existing_columns: dict[tuple[str, str], list[str]] | None = None,
        delete_rowcount: int = 0,
    ) -> None:
        self.closed = False
        self.committed = 0
        self.rolled_back = 0
        self.fail_on_next_execute = fail_first_execute
        self.existing_columns = dict(existing_columns or {})
        self.delete_rowcount = delete_rowcount
        self.executed: list[tuple[str, Any]] = []
        self.copied: list[tuple[str, list[bytes]]] = []

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.committed += 1

    def rollback(self) -> None:
        self.rolled_back += 1

    def close(self) -> None:
        self.closed = True


class _RecordingSink(MedallionDatabaseSinkPort):
    def __init__(self, *, fail_sync: bool = False) -> None:
        self.calls: list[
            tuple[str, tuple[str, ...], tuple[tuple[str | int, ...], ...] | None, int]
        ] = []
        self.closed = False
        self._fail_sync = fail_sync

    def sync_dataset(
        self,
        dataset_name: str,
        arrow_schema: pa.Schema,
        partition_cols: Sequence[str],
        partition_tuples: Sequence[tuple[str | int, ...]] | None,
        lf: pl.LazyFrame,
    ) -> int:
        if self._fail_sync:
            raise PersistenceError("simulated sync error")
        df = lf.collect(engine="streaming")
        tuples = tuple(partition_tuples) if partition_tuples is not None else None
        self.calls.append((dataset_name, tuple(partition_cols), tuples, df.height))
        return df.height

    def close(self) -> None:
        self.closed = True


def _write_minimal_configs(cfg_dir: Path, *, repo_root: Path) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("settings.yaml", "harmonization.yaml", "shards.yaml", "sensors.yaml"):
        (cfg_dir / name).write_text(
            (repo_root / "configs" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )


def test_medallion_dataset_specs_cover_all_23_arrow_schemas_and_ddl_types() -> None:
    assert len(MEDALLION_DATASET_SPECS) == 23
    assert set(MEDALLION_DATASET_SPECS) == set(DATASET_SCHEMAS)

    by_schema = {"bronze": 0, "silver": 0, "gold": 0}
    for name, spec in MEDALLION_DATASET_SPECS.items():
        by_schema[spec.db_schema] += 1
        assert spec.arrow_schema is DATASET_SCHEMAS[name]
        for col in spec.partition_cols:
            assert col in spec.arrow_schema.names
    assert by_schema == {"bronze": 6, "silver": 4, "gold": 13}

    assert arrow_type_to_postgres(pa.uint64()) == "NUMERIC(20, 0)"
    assert arrow_type_to_postgres(pa.uint32()) == "BIGINT"
    assert arrow_type_to_postgres(pa.int64()) == "BIGINT"
    assert arrow_type_to_postgres(pa.int32()) == "INTEGER"
    assert arrow_type_to_postgres(pa.uint16()) == "INTEGER"
    assert arrow_type_to_postgres(pa.uint8()) == "SMALLINT"
    assert arrow_type_to_postgres(pa.int8()) == "SMALLINT"
    assert arrow_type_to_postgres(pa.int16()) == "SMALLINT"
    assert arrow_type_to_postgres(pa.float32()) == "REAL"
    assert arrow_type_to_postgres(pa.float64()) == "DOUBLE PRECISION"
    assert arrow_type_to_postgres(pa.bool_()) == "BOOLEAN"
    assert arrow_type_to_postgres(pa.date32()) == "DATE"
    assert arrow_type_to_postgres(pa.timestamp("us", tz="UTC")) == "TIMESTAMPTZ"
    assert arrow_type_to_postgres(pa.string()) == "TEXT"

    ddl = build_create_table_sql(
        "silver", "silver_weather_daily", SILVER_WEATHER_ARROW_SCHEMA
    ).as_string(None)
    assert ddl.startswith('CREATE TABLE IF NOT EXISTS "silver"."silver_weather_daily" (')
    assert '"merra2_cell_key" BIGINT NOT NULL' in ddl
    assert '"vpd_kpa" REAL' in ddl

    gold_ddl = build_create_table_sql(
        "gold", "fact_fire_detections", GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
    ).as_string(None)
    assert '"detection_sk" NUMERIC(20, 0) NOT NULL' in gold_ddl
    assert '"h3_cell_sk" NUMERIC(20, 0) NOT NULL' in gold_ddl


def test_redact_dsn_masks_uri_and_keyword_passwords() -> None:
    uri = "postgresql://neon_user:TopSecretPass99@ep-cool-pooler.neon.tech:5432/neondb?sslmode=require"
    redacted_uri = redact_dsn(uri)
    assert "TopSecretPass99" not in redacted_uri
    assert "neon_user:***@" in redacted_uri
    assert "sslmode=require" in redacted_uri

    kw = "host=ep.neon.tech user=alice password='my secret pass' dbname=neondb"
    redacted_kw = redact_dsn(kw)
    assert "my secret pass" not in redacted_kw
    assert "password=***" in redacted_kw

    def _boom_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise psycopg.OperationalError("connection refused")

    sink = PostgresMedallionSink(uri, connect_fn=_boom_connect)
    with pytest.raises(PersistenceError) as exc_info:
        sink.sync_dataset(
            "dim_merra2_grid",
            GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
            (),
            None,
            pl.LazyFrame(schema=arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)),
        )
    assert "TopSecretPass99" not in str(exc_info.value)
    assert "neon_user:***@" in str(exc_info.value)


def test_postgres_sink_partition_delete_copy_truncate_and_neon_reconnect() -> None:
    created_conns: list[_FakeConnection] = []

    def _connect_fn(_dsn: str, **_kwargs: Any) -> _FakeConnection:
        conn = _FakeConnection(fail_first_execute=(len(created_conns) == 0))
        created_conns.append(conn)
        return conn

    sink = PostgresMedallionSink("postgresql://u:pw@ep.neon.tech/neondb", connect_fn=_connect_fn)

    grid_schema = arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
    grid_lf = pl.DataFrame(
        [
            {
                "merra2_cell_key": 101,
                "grid_lat": -9.0,
                "grid_lon": -45.625,
                "grid_resolution_deg": "0.5x0.625",
            }
        ],
        schema=grid_schema,
    ).lazy()

    # First call fails once simulating Neon idle-suspend EOF, then reconnects and commits
    synced_unpart = sink.sync_dataset(
        "dim_merra2_grid", GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA, (), None, grid_lf
    )
    assert synced_unpart == 1
    assert len(created_conns) == 2
    assert created_conns[0].rolled_back == 1
    assert created_conns[0].closed is True
    live_conn = created_conns[1]
    assert live_conn.committed == 1
    assert any(
        sql_txt == 'TRUNCATE TABLE "gold"."dim_merra2_grid"' for sql_txt, _ in live_conn.executed
    )
    assert live_conn.copied[0][0].endswith("(FORMAT csv, NULL '')")
    csv_payload = b"".join(live_conn.copied[0][1]).decode("utf-8")
    assert csv_payload == "101,-9.0,-45.625,0.5x0.625\n"

    # Partitioned write: deletes touched tuples, copies matching rows in batches
    firms_schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
    now_utc = datetime(2025, 9, 8, 12, 0, tzinfo=UTC)
    firms_lf = pl.DataFrame(
        [
            {
                "shard_id": "81817ffffffffff",
                "year": 2025,
                "month": 9,
                "latitude": -9.0,
                "longitude": -45.5,
                "bright_mir_raw_k": 325.0,
                "bright_tir_raw_k": 295.0,
                "scan": 1.0,
                "track": 1.0,
                "acq_date": "2025-09-08",
                "acq_time": "1200",
                "satellite": "T",
                "instrument": "MODIS",
                "confidence_raw": "90",
                "version": "6.1",
                "frp": 25.0,
                "daynight": "D",
                "type_raw": 0,
                "ingestion_id": "ing-1",
                "ingested_at_utc": now_utc,
                "source_api": "FIRMS",
                "source_endpoint": "/api/area/csv/key/MODIS_SP",
                "source_product": "MODIS_SP",
                "processing_tier": "SP",
                "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
                "payload_checksum_sha256": "a" * 64,
                "raw_blob_uri": None,
            },
            {
                "shard_id": "81817ffffffffff",
                "year": 2025,
                "month": 10,
                "latitude": -9.1,
                "longitude": -45.4,
                "bright_mir_raw_k": 330.0,
                "bright_tir_raw_k": 294.0,
                "scan": 1.0,
                "track": 1.0,
                "acq_date": "2025-10-01",
                "acq_time": "1200",
                "satellite": "T",
                "instrument": "MODIS",
                "confidence_raw": "80",
                "version": "6.1",
                "frp": 15.0,
                "daynight": "D",
                "type_raw": 0,
                "ingestion_id": "ing-2",
                "ingested_at_utc": now_utc,
                "source_api": "FIRMS",
                "source_endpoint": "/api/area/csv/key/MODIS_SP",
                "source_product": "MODIS_SP",
                "processing_tier": "SP",
                "partition_key": "shard_id=81817ffffffffff/year=2025/month=10",
                "payload_checksum_sha256": "b" * 64,
                "raw_blob_uri": None,
            },
        ],
        schema=firms_schema,
    ).lazy()

    synced_part = sink.sync_dataset(
        "bronze_firms_hotspots",
        BRONZE_FIRMS_ARROW_SCHEMA,
        ("shard_id", "year", "month"),
        [("81817ffffffffff", 2025, 9)],
        firms_lf,
    )
    assert synced_part == 1
    delete_calls = [
        (q, p)
        for q, p in live_conn.executed
        if q.startswith('DELETE FROM "bronze"."bronze_firms_hotspots"')
    ]
    assert len(delete_calls) == 1
    assert delete_calls[0][1] == [("81817ffffffffff", 2025, 9)]
    assert len(live_conn.copied[1][1]) == 1

    # Retired 0-row partition still executes DELETE without opening COPY
    synced_empty = sink.sync_dataset(
        "bronze_firms_hotspots",
        BRONZE_FIRMS_ARROW_SCHEMA,
        ("shard_id", "year", "month"),
        [("81817ffffffffff", 2025, 10)],
        pl.LazyFrame(schema=firms_schema),
    )
    assert synced_empty == 0
    assert len(live_conn.copied) == 2

    sink.close()
    assert live_conn.closed is True


def test_mirroring_parquet_repository_commits_and_mirrors_touched_and_retired_partitions(
    tmp_path: Path,
) -> None:
    inner = AtomicPartitionedParquetRepository(tmp_path / "bronze")
    sink = _RecordingSink()
    repo = MirroringPartitionedParquetRepository(inner, sink)

    schema = arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
    # Partitioned test using SILVER_WEATHER_ARROW_SCHEMA
    w_schema = arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
    now_utc = datetime(2025, 9, 9, 0, 0, tzinfo=UTC)
    w_lf = pl.DataFrame(
        [
            {
                "merra2_cell_key": 11,
                "shard_id": "81817ffffffffff",
                "year": 2025,
                "month": 9,
                "obs_date": date(2025, 9, 8),
                "merra2_lat": -9.0,
                "merra2_lon": -45.625,
                "t2m_c": 29.0,
                "rh2m_pct": 40.0,
                "ws10m_ms": 3.5,
                "wd10m_deg": 120.0,
                "prectotcorr_mm_day": 0.0,
                "gwettop_frac": 0.3,
                "gwetroot_frac": 0.4,
                "vpd_kpa": 2.4,
                "dryness_index_composite": 0.7,
                "processing_tier": "REANALYSIS",
                "ingestion_id": "w-1",
                "ingested_at_utc": now_utc,
            },
            {
                "merra2_cell_key": 12,
                "shard_id": "81817ffffffffff",
                "year": 2025,
                "month": 10,
                "obs_date": date(2025, 10, 1),
                "merra2_lat": -9.0,
                "merra2_lon": -45.625,
                "t2m_c": 30.0,
                "rh2m_pct": 38.0,
                "ws10m_ms": 4.0,
                "wd10m_deg": 110.0,
                "prectotcorr_mm_day": 0.0,
                "gwettop_frac": 0.25,
                "gwetroot_frac": 0.35,
                "vpd_kpa": 2.6,
                "dryness_index_composite": 0.75,
                "processing_tier": "REANALYSIS",
                "ingestion_id": "w-2",
                "ingested_at_utc": now_utc,
            },
        ],
        schema=w_schema,
    ).lazy()

    written = repo.write_partitioned_atomic(
        w_lf,
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="r-1",
    )
    assert written == 2
    assert sink.calls[0] == (
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        (("81817ffffffffff", 2025, 10), ("81817ffffffffff", 2025, 9)),
        2,
    )

    # Zero-row retirement removes local leaf AND forwards retired tuple
    retired = repo.write_partitioned_atomic(
        pl.LazyFrame(schema=w_schema),
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="r-2",
        replace_partitions=True,
        target_partitions=[("81817ffffffffff", 2025, 10)],
    )
    assert retired == 0
    assert sink.calls[1] == (
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        (("81817ffffffffff", 2025, 10),),
        0,
    )
    assert (
        repo.scan("silver_meteorology_daily", expected_arrow_schema=SILVER_WEATHER_ARROW_SCHEMA)
        .collect()
        .height
        == 1
    )

    # Unpartitioned table mirroring works too (and failing sink leaves local Parquet intact)
    bad_sink = _RecordingSink(fail_sync=True)
    bad_repo = MirroringPartitionedParquetRepository(
        AtomicPartitionedParquetRepository(tmp_path / "gold_fail"), bad_sink
    )
    grid_lf = pl.DataFrame(
        [
            {
                "merra2_cell_key": 7,
                "grid_lat": -9.0,
                "grid_lon": -45.0,
                "grid_resolution_deg": "0.5x0.625",
            }
        ],
        schema=schema,
    ).lazy()
    with pytest.raises(PersistenceError, match="simulated sync error"):
        bad_repo.write_partitioned_atomic(
            grid_lf, "dim_merra2_grid", (), GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA, run_id="r-3"
        )
    assert (
        AtomicPartitionedParquetRepository(tmp_path / "gold_fail")
        .scan("dim_merra2_grid", expected_arrow_schema=GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
        .collect()
        .height
        == 1
    )


def test_container_and_sync_db_cli_missing_and_mocked_database_url(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _write_minimal_configs(cfg_dir, repo_root=repo_root)
    lake_dir = tmp_path / "lake"

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("PYROSYNC_DATABASE_URL", raising=False)
    monkeypatch.setenv("FIRMS_MAP_KEY", "test-key")

    settings_unset = PyroSyncSettings(data_dir=lake_dir, config_dir=cfg_dir)
    assert settings_unset.resolved_database_url is None

    settings_blank = PyroSyncSettings.model_validate(
        {"data_dir": lake_dir, "config_dir": cfg_dir, "database_url": "   "}
    )
    assert settings_blank.resolved_database_url is None

    # Empty DATABASE_URL keeps raw AtomicPartitionedParquetRepository and fails sync-db cleanly
    monkeypatch.setenv("DATABASE_URL", "")
    res_missing = _RUNNER.invoke(
        app,
        ["sync-db", "--data-dir", str(lake_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_missing.exit_code == 1
    assert "DATABASE_URL" in res_missing.output

    # Populate a Gold unpartitioned Parquet file and test build_container + sync-db CLI
    sensor_schema = arrow_schema_to_polars(GOLD_DIM_SENSOR_ARROW_SCHEMA)
    AtomicPartitionedParquetRepository(lake_dir / "gold").write_partitioned_atomic(
        pl.DataFrame(
            [
                {
                    "sensor_key": -1,
                    "sensor_code": "UNKNOWN",
                    "instrument": "UNKNOWN",
                    "satellite": "UNKNOWN",
                    "firms_sp_source": "UNKNOWN",
                    "firms_nrt_source": "UNKNOWN",
                    "nominal_nadir_res_m": 0,
                    "nadir_pixel_area_km2": 0.0,
                    "mir_band_name": "UNKNOWN",
                    "tir_band_name": "UNKNOWN",
                    "nominal_overpass_lst": "UNKNOWN",
                    "orbital_drift_flag": False,
                    "valid_from_date": date(1970, 1, 1),
                    "valid_to_date": date(9999, 12, 31),
                    "is_current": True,
                }
            ],
            schema=sensor_schema,
        ).lazy(),
        "dim_sensor",
        [],
        GOLD_DIM_SENSOR_ARROW_SCHEMA,
        run_id="seed",
    )

    fake_conns: list[_FakeConnection] = []

    def _fake_pg_connect(*_args: Any, **_kwargs: Any) -> _FakeConnection:
        c = _FakeConnection()
        fake_conns.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", _fake_pg_connect)
    monkeypatch.setenv("DATABASE_URL", "postgresql://neon:supersecret@ep-test.neon.tech/neondb")

    container = build_container(data_dir=lake_dir, config_dir=cfg_dir, require_credentials=False)
    try:
        assert container.db_sink is not None
        assert isinstance(container.bronze_repo, AtomicPartitionedParquetRepository)
        assert isinstance(container.silver_repo, AtomicPartitionedParquetRepository)
        assert isinstance(container.gold_repo, SelectiveHotGoldMirrorRepository)
    finally:
        asyncio.run(container.aclose())

    res_sync = _RUNNER.invoke(
        app,
        ["sync-db", "--layer", "gold", "--data-dir", str(lake_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_sync.exit_code == 0, res_sync.output
    assert "PyroSync PostgreSQL Sync Summary" in res_sync.output
    assert "dim_sensor" in res_sync.output
    assert len(fake_conns) == 1
    assert fake_conns[0].committed >= 1
    assert fake_conns[0].closed is True


def test_postgres_sink_schema_drift_guard_recreate_and_ttl_pruning() -> None:
    drifted_columns = {("gold", "dim_h3_cell"): ["h3_cell_sk", "region_id"]}

    strict_conn = _FakeConnection(existing_columns=drifted_columns)
    strict_sink = PostgresMedallionSink(
        "postgresql://u:pw@ep.neon.tech/neondb",
        connect_fn=lambda *_a, **_k: strict_conn,
        recreate_on_schema_drift=False,
    )
    hot_h3_schema = arrow_schema_to_polars(HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    with pytest.raises(SchemaDriftError, match="region_id"):
        strict_sink.sync_dataset(
            "dim_h3_cell",
            HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            ("shard_id",),
            None,
            pl.LazyFrame(schema=hot_h3_schema),
        )
    assert strict_conn.rolled_back == 1

    recreate_conn = _FakeConnection(existing_columns=drifted_columns, delete_rowcount=4)
    recreate_sink = PostgresMedallionSink(
        "postgresql://u:pw@ep.neon.tech/neondb",
        connect_fn=lambda *_a, **_k: recreate_conn,
        recreate_on_schema_drift=True,
    )
    recreate_sink.sync_dataset(
        "dim_h3_cell",
        HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        ("shard_id",),
        None,
        pl.LazyFrame(schema=hot_h3_schema),
    )
    assert any(
        'DROP TABLE IF EXISTS "gold"."dim_h3_cell" CASCADE' in q for q, _ in recreate_conn.executed
    )
    assert any(
        q.startswith('CREATE TABLE IF NOT EXISTS "gold"."dim_h3_cell"')
        for q, _ in recreate_conn.executed
    )

    pruned = recreate_sink.prune_expired_hot_windows(
        date(2025, 9, 30),
        detections_days=30,
        events_days=90,
        grid_alerts_days=7,
        forecasts_days=7,
    )
    assert set(pruned) == {
        "fact_fire_detections",
        "dim_fire_event",
        "fact_grid_daily_fire_state",
        "ml_hotspot_forecasts",
    }
    assert all(v == 4 for v in pruned.values())
    delete_queries = {q: p for q, p in recreate_conn.executed if q.startswith("DELETE FROM ")}
    assert delete_queries['DELETE FROM "gold"."fact_fire_detections" WHERE "date_key" < %s'] == (
        20250831,
    )
    assert delete_queries[
        'DELETE FROM "gold"."fact_grid_daily_fire_state" WHERE "date_key" < %s'
    ] == (20250923,)
    assert (
        delete_queries[
            'DELETE FROM "gold"."dim_fire_event" WHERE "shard_id" <> %s AND "end_datetime_utc" < %s'
        ][0]
        == "__sentinel__"
    )
    assert delete_queries['DELETE FROM "gold"."ml_hotspot_forecasts" WHERE "target_date" < %s'] == (
        date(2025, 9, 23),
    )


def test_selective_hot_gold_mirror_repository_filters_projects_and_gates_cold_layers(
    tmp_path: Path,
) -> None:
    assert len(HOT_MEDALLION_DATASET_SPECS) == 8
    policy = BoundedHotTierSyncPolicy(
        detections_days=30,
        events_days=90,
        grid_alerts_days=7,
        forecasts_days=7,
        forecast_min_prob=0.15,
    )
    assert policy.should_sync_dataset("bronze_firms_hotspots") is False
    assert policy.should_sync_dataset("silver_firms_detections") is False
    assert policy.should_sync_dataset("dim_weather") is False
    assert policy.should_sync_dataset("ml_grid_daily_features") is False
    assert policy.should_sync_dataset("dim_h3_cell") is True
    assert policy.should_sync_dataset("bronze_firms_hotspots", force_cold_sync=True) is True

    sink = _RecordingSink()
    repo = SelectiveHotGoldMirrorRepository(
        AtomicPartitionedParquetRepository(tmp_path / "gold"),
        sink,
        policy=policy,
        as_of_date_fn=lambda: date(2025, 9, 30),
    )

    # Cold Gold table (dim_weather) writes Parquet locally with ZERO SQL mirror calls
    w_schema = arrow_schema_to_polars(DATASET_SCHEMAS["dim_weather"])
    repo.write_partitioned_atomic(
        pl.DataFrame(schema=w_schema).lazy(),
        "dim_weather",
        ("shard_id", "year", "month"),
        DATASET_SCHEMAS["dim_weather"],
        "r-cold",
        replace_partitions=True,
        target_partitions=[("81817ffffffffff", 2025, 9)],
    )
    assert sink.calls == []

    # dim_h3_cell mirrors projected HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA (drops parent/merra/area cols)
    h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                {
                    "h3_cell_sk": 123,
                    "shard_id": "81817ffffffffff",
                    "h3_index": "868172fffffffff",
                    "grid_resolution": 6,
                    "h3_index_res5_parent": "858172fffffffff",
                    "h3_index_res6_parent": "868172fffffffff",
                    "centroid_lat": -9.0,
                    "centroid_lon": -45.5,
                    "cell_area_km2": 36.1,
                    "merra2_cell_key": 77,
                    "biome_group": "CERRADO",
                    "is_polar_ice": False,
                    "static_water_mask": False,
                }
            ],
            schema=h3_schema,
        ).lazy(),
        "dim_h3_cell",
        ("shard_id",),
        GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        "r-h3",
        replace_partitions=True,
        target_partitions=[("81817ffffffffff",)],
    )
    assert sink.calls[-1][0] == "dim_h3_cell"
    assert sink.calls[-1][3] == 1

    # fact_grid_daily_fire_state drops quiet zero rows & rows >7d old, keeps active alerts
    grid_schema = arrow_schema_to_polars(GOLD_FACT_GRID_DAILY_ARROW_SCHEMA)
    repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                {
                    "h3_cell_sk": 123,
                    "date_key": 20250929,
                    "shard_id": "81817ffffffffff",
                    "year": 2025,
                    "month": 9,
                    "dominant_obs_mask_key": 5,
                    "weather_key": -1,
                    "veg_land_key": -1,
                    "observation_status_code": "VALID_ZERO",
                    "is_valid_zero_fire": True,
                    "is_censored_unobserved": False,
                    "is_sp_finalized": True,
                    "total_detections_raw": 0,
                    "modis_detections": 0,
                    "viirs_detections": 0,
                    "valid_sensor_passes": 2,
                    "clear_land_fraction": 0.9,
                    "cloud_fraction": 0.1,
                    "bowtie_glint_fraction": 0.0,
                    "sum_frp_raw_mw": 0.0,
                    "sum_frp_harmonized_mw": 0.0,
                    "bias_corrected_frp_mw": 0.0,
                    "pass_normalized_frp_mw": 0.0,
                    "max_frp_density_mw_km2": 0.0,
                    "mean_confidence_pct": None,
                },
                {
                    "h3_cell_sk": 124,
                    "date_key": 20250928,
                    "shard_id": "81817ffffffffff",
                    "year": 2025,
                    "month": 9,
                    "dominant_obs_mask_key": 8,
                    "weather_key": -1,
                    "veg_land_key": -1,
                    "observation_status_code": "FIRE_DETECTED",
                    "is_valid_zero_fire": False,
                    "is_censored_unobserved": False,
                    "is_sp_finalized": True,
                    "total_detections_raw": 2,
                    "modis_detections": 0,
                    "viirs_detections": 2,
                    "valid_sensor_passes": 2,
                    "clear_land_fraction": 0.9,
                    "cloud_fraction": 0.1,
                    "bowtie_glint_fraction": 0.0,
                    "sum_frp_raw_mw": 45.0,
                    "sum_frp_harmonized_mw": 45.0,
                    "bias_corrected_frp_mw": 45.0,
                    "pass_normalized_frp_mw": 22.5,
                    "max_frp_density_mw_km2": 1.2,
                    "mean_confidence_pct": 85.0,
                },
                {
                    "h3_cell_sk": 125,
                    "date_key": 20250910,
                    "shard_id": "81817ffffffffff",
                    "year": 2025,
                    "month": 9,
                    "dominant_obs_mask_key": 8,
                    "weather_key": -1,
                    "veg_land_key": -1,
                    "observation_status_code": "FIRE_DETECTED",
                    "is_valid_zero_fire": False,
                    "is_censored_unobserved": False,
                    "is_sp_finalized": True,
                    "total_detections_raw": 1,
                    "modis_detections": 0,
                    "viirs_detections": 1,
                    "valid_sensor_passes": 2,
                    "clear_land_fraction": 0.9,
                    "cloud_fraction": 0.1,
                    "bowtie_glint_fraction": 0.0,
                    "sum_frp_raw_mw": 20.0,
                    "sum_frp_harmonized_mw": 20.0,
                    "bias_corrected_frp_mw": 20.0,
                    "pass_normalized_frp_mw": 10.0,
                    "max_frp_density_mw_km2": 0.6,
                    "mean_confidence_pct": 80.0,
                },
            ],
            schema=grid_schema,
        ).lazy(),
        "fact_grid_daily_fire_state",
        ("shard_id", "year", "month"),
        GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        "r-grid",
        replace_partitions=True,
        target_partitions=[("81817ffffffffff", 2025, 9)],
    )
    assert sink.calls[-1] == (
        "fact_grid_daily_fire_state",
        ("shard_id", "year", "month"),
        (("81817ffffffffff", 2025, 9),),
        1,
    )
    # Full 3 rows remain on cold Parquet intact!
    assert (
        repo.scan(
            "fact_grid_daily_fire_state",
            expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        )
        .collect()
        .height
        == 3
    )

    # dim_fire_event keeps __sentinel__ + 90d window; ml_hotspot_forecasts keeps >=0.15 + 7d
    ev_schema = arrow_schema_to_polars(GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA)
    filtered_ev = policy.filter_hot_rows(
        "dim_fire_event",
        pl.DataFrame(
            [
                {
                    "fire_event_key": "-1",
                    "shard_id": "__sentinel__",
                    "year": 0,
                    "month": 0,
                    "start_datetime_utc": datetime(1970, 1, 1, tzinfo=UTC),
                    "end_datetime_utc": datetime(1970, 1, 1, tzinfo=UTC),
                    "centroid_h3_res7": "0",
                    "duration_hours": 0.0,
                    "detection_count": 0,
                    "peak_frp_harmonized_mw": 0.0,
                    "total_fre_gj_proxy": 0.0,
                    "observed_by_modis": False,
                    "observed_by_viirs": False,
                },
                {
                    "fire_event_key": "old",
                    "shard_id": "81817ffffffffff",
                    "year": 2025,
                    "month": 5,
                    "start_datetime_utc": datetime(2025, 5, 1, tzinfo=UTC),
                    "end_datetime_utc": datetime(2025, 5, 2, tzinfo=UTC),
                    "centroid_h3_res7": "878172fffffffff",
                    "duration_hours": 24.0,
                    "detection_count": 3,
                    "peak_frp_harmonized_mw": 30.0,
                    "total_fre_gj_proxy": 1.0,
                    "observed_by_modis": True,
                    "observed_by_viirs": True,
                },
                {
                    "fire_event_key": "recent",
                    "shard_id": "81817ffffffffff",
                    "year": 2025,
                    "month": 9,
                    "start_datetime_utc": datetime(2025, 9, 20, tzinfo=UTC),
                    "end_datetime_utc": datetime(2025, 9, 21, tzinfo=UTC),
                    "centroid_h3_res7": "878172fffffffff",
                    "duration_hours": 24.0,
                    "detection_count": 5,
                    "peak_frp_harmonized_mw": 50.0,
                    "total_fre_gj_proxy": 2.0,
                    "observed_by_modis": False,
                    "observed_by_viirs": True,
                },
            ],
            schema=ev_schema,
        ).lazy(),
        date(2025, 9, 30),
    ).collect()
    assert filtered_ev["fire_event_key"].to_list() == ["-1", "recent"]

    fc_schema = arrow_schema_to_polars(GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA)
    filtered_fc = policy.filter_hot_rows(
        "ml_hotspot_forecasts",
        pl.DataFrame(
            [
                {
                    "h3_cell_sk": 1,
                    "shard_id": "81817ffffffffff",
                    "forecast_issue_date": date(2025, 9, 29),
                    "target_date": date(2025, 9, 30),
                    "horizon_days": 1,
                    "fire_prob_calibrated": 0.05,
                    "expected_frp_mw": 1.0,
                    "risk_tier": "LOW",
                    "model_version": "v1",
                    "processing_tier_input": "NRT",
                },
                {
                    "h3_cell_sk": 2,
                    "shard_id": "81817ffffffffff",
                    "forecast_issue_date": date(2025, 9, 29),
                    "target_date": date(2025, 9, 30),
                    "horizon_days": 1,
                    "fire_prob_calibrated": 0.42,
                    "expected_frp_mw": 25.0,
                    "risk_tier": "HIGH",
                    "model_version": "v1",
                    "processing_tier_input": "NRT",
                },
            ],
            schema=fc_schema,
        ).lazy(),
        date(2025, 9, 30),
    ).collect()
    assert filtered_fc["h3_cell_sk"].to_list() == [2]


def test_mirroring_and_hot_gold_use_scan_partitions_not_full_scan(tmp_path: Path) -> None:
    class _SpyTrackedRepo:
        def __init__(self, inner: AtomicPartitionedParquetRepository) -> None:
            self._inner = inner
            self.scan_calls: list[str] = []
            self.scan_partitions_calls: list[tuple[str, tuple[str, ...], tuple[Any, ...]]] = []

        def scan(
            self,
            dataset_name: str,
            columns: Sequence[str] | None = None,
            filters: pl.Expr | None = None,
            expected_arrow_schema: pa.Schema | None = None,
        ) -> pl.LazyFrame:
            self.scan_calls.append(dataset_name)
            return self._inner.scan(
                dataset_name=dataset_name,
                columns=columns,
                filters=filters,
                expected_arrow_schema=expected_arrow_schema,
            )

        def scan_partitions(
            self,
            dataset_name: str,
            partition_cols: Sequence[str],
            partitions: Sequence[tuple[str | int, ...]],
            columns: Sequence[str] | None = None,
            filters: pl.Expr | None = None,
            expected_arrow_schema: pa.Schema | None = None,
        ) -> pl.LazyFrame:
            self.scan_partitions_calls.append(
                (dataset_name, tuple(partition_cols), tuple(partitions))
            )
            return self._inner.scan_partitions(
                dataset_name=dataset_name,
                partition_cols=partition_cols,
                partitions=partitions,
                columns=columns,
                filters=filters,
                expected_arrow_schema=expected_arrow_schema,
            )

        def write_partitioned_atomic_tracked(
            self,
            lf: pl.LazyFrame,
            dataset_name: str,
            partition_cols: Sequence[str],
            expected_arrow_schema: pa.Schema,
            run_id: str,
            replace_partitions: bool = True,
            target_partitions: Sequence[tuple[str | int, ...]] | None = None,
        ) -> tuple[int, tuple[tuple[str | int, ...], ...]]:
            return self._inner.write_partitioned_atomic_tracked(
                lf=lf,
                dataset_name=dataset_name,
                partition_cols=partition_cols,
                expected_arrow_schema=expected_arrow_schema,
                run_id=run_id,
                replace_partitions=replace_partitions,
                target_partitions=target_partitions,
            )

    h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    h3_lf = pl.DataFrame(
        [
            {
                "h3_cell_sk": 1001,
                "shard_id": "81817ffffffffff",
                "h3_index": "86817264fffffff",
                "grid_resolution": 6,
                "h3_index_res5_parent": "85817267fffffff",
                "h3_index_res6_parent": "86817264fffffff",
                "centroid_lat": -8.75,
                "centroid_lon": -45.5,
                "cell_area_km2": 36.1,
                "merra2_cell_key": 10,
                "biome_group": "SAVANNA",
                "is_polar_ice": False,
                "static_water_mask": False,
            }
        ],
        schema=h3_schema,
    ).lazy()
    merra_schema = arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
    merra_lf = pl.DataFrame(
        [
            {
                "merra2_cell_key": 10,
                "grid_lat": -8.5,
                "grid_lon": -45.625,
                "grid_resolution_deg": "0.5x0.625",
            }
        ],
        schema=merra_schema,
    ).lazy()
    sensor_schema = arrow_schema_to_polars(GOLD_DIM_SENSOR_ARROW_SCHEMA)
    sensor_lf = pl.DataFrame(
        [
            {
                "sensor_key": 1,
                "sensor_code": "MODIS_TERRA",
                "instrument": "MODIS",
                "satellite": "Terra",
                "firms_sp_source": "MODIS_SP",
                "firms_nrt_source": "MODIS_NRT",
                "nominal_nadir_res_m": 1000,
                "nadir_pixel_area_km2": 1.0,
                "mir_band_name": "B21",
                "tir_band_name": "B31",
                "nominal_overpass_lst": "10:30",
                "orbital_drift_flag": False,
                "valid_from_date": date(2000, 1, 1),
                "valid_to_date": date(9999, 12, 31),
                "is_current": True,
            }
        ],
        schema=sensor_schema,
    ).lazy()

    mirror_spy = _SpyTrackedRepo(AtomicPartitionedParquetRepository(tmp_path / "mirror"))
    mirror_sink = _RecordingSink()
    mirror_repo = MirroringPartitionedParquetRepository(mirror_spy, mirror_sink)
    mirror_repo.write_partitioned_atomic(
        h3_lf, "dim_h3_cell", ["shard_id"], GOLD_DIM_H3_CELL_ARROW_SCHEMA, run_id="m-1"
    )
    mirror_repo.write_partitioned_atomic(
        merra_lf, "dim_merra2_grid", [], GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA, run_id="m-2"
    )
    assert mirror_spy.scan_calls == ["dim_merra2_grid"]
    assert mirror_spy.scan_partitions_calls == [
        ("dim_h3_cell", ("shard_id",), (("81817ffffffffff",),))
    ]

    hot_spy = _SpyTrackedRepo(AtomicPartitionedParquetRepository(tmp_path / "hot"))
    hot_sink = _RecordingSink()
    hot_repo = SelectiveHotGoldMirrorRepository(
        hot_spy,
        hot_sink,
        policy=BoundedHotTierSyncPolicy(),
        as_of_date_fn=lambda: date(2025, 9, 15),
    )
    hot_repo.write_partitioned_atomic(
        h3_lf, "dim_h3_cell", ["shard_id"], GOLD_DIM_H3_CELL_ARROW_SCHEMA, run_id="h-1"
    )
    hot_repo.write_partitioned_atomic(
        sensor_lf, "dim_sensor", [], GOLD_DIM_SENSOR_ARROW_SCHEMA, run_id="h-2"
    )
    assert hot_spy.scan_calls == ["dim_sensor"]
    assert hot_spy.scan_partitions_calls == [
        ("dim_h3_cell", ("shard_id",), (("81817ffffffffff",),))
    ]
