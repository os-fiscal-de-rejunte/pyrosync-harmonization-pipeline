"""Offline unit and CLI tests for Neon/PostgreSQL Medallion sink and mirroring repo."""

from __future__ import annotations

import asyncio
import json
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
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError, PersistenceError
from pyrosync.domain.ports.repositories import MedallionDatabaseSinkPort
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.persistence.lake_guard import MARKER, database_id
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import (
    MEDALLION_DATASET_SPECS,
    MirroringPartitionedParquetRepository,
    PostgresMedallionSink,
    arrow_type_to_postgres,
    build_create_table_sql,
    redact_dsn,
)

_RUNNER = CliRunner()


class _FakeCopy:
    def __init__(self, target_rows: list[tuple[Any, ...]]) -> None:
        self._rows = target_rows

    def __enter__(self) -> _FakeCopy:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def write_row(self, row: Sequence[Any]) -> None:
        self._rows.append(tuple(row))


class _FakeCursor:
    def __init__(self, conn: _FakeConnection) -> None:
        self._conn = conn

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

    def executemany(self, query: Any, params_seq: Sequence[tuple[Any, ...]]) -> None:
        sql_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._conn.executed.append((sql_str, list(params_seq)))

    def copy(self, query: Any) -> _FakeCopy:
        sql_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        copied: list[tuple[Any, ...]] = []
        self._conn.copied.append((sql_str, copied))
        return _FakeCopy(copied)


class _FakeConnection:
    def __init__(self, *, fail_first_execute: bool = False) -> None:
        self.closed = False
        self.committed = 0
        self.rolled_back = 0
        self.fail_on_next_execute = fail_first_execute
        self.executed: list[tuple[str, Any]] = []
        self.copied: list[tuple[str, list[tuple[Any, ...]]]] = []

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
    for name in ("settings.yaml", "harmonization.yaml", "regions.yaml", "sensors.yaml"):
        (cfg_dir / name).write_text(
            (repo_root / "configs" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )


def test_medallion_dataset_specs_cover_all_19_arrow_schemas_and_ddl_types() -> None:
    assert len(MEDALLION_DATASET_SPECS) == 19
    assert set(MEDALLION_DATASET_SPECS) == set(DATASET_SCHEMAS)

    by_schema = {"bronze": 0, "silver": 0, "gold": 0}
    for name, spec in MEDALLION_DATASET_SPECS.items():
        by_schema[spec.db_schema] += 1
        assert spec.arrow_schema is DATASET_SCHEMAS[name]
        for col in spec.partition_cols:
            assert col in spec.arrow_schema.names
    assert by_schema == {"bronze": 5, "silver": 4, "gold": 10}

    assert arrow_type_to_postgres(pa.uint64()) == "NUMERIC(20, 0)"
    assert arrow_type_to_postgres(pa.uint32()) == "BIGINT"
    assert arrow_type_to_postgres(pa.int64()) == "BIGINT"
    assert arrow_type_to_postgres(pa.int32()) == "INTEGER"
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
        sql_txt == 'DELETE FROM "gold"."dim_merra2_grid" WHERE "merra2_cell_key" = ANY(%s)'
        and params == ([101],)
        for sql_txt, params in live_conn.executed
    )
    assert all("TRUNCATE" not in statement for statement, _ in live_conn.executed)
    assert live_conn.copied[0][1] == [(101, -9.0, -45.625, "0.5x0.625")]

    # Partitioned write: deletes touched tuples, copies matching rows in batches
    firms_schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
    now_utc = datetime(2025, 9, 8, 12, 0, tzinfo=UTC)
    firms_lf = pl.DataFrame(
        [
            {
                "region_id": "cerrado",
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
                "partition_key": "region_id=cerrado/year=2025/month=9",
                "payload_checksum_sha256": "a" * 64,
                "raw_blob_uri": None,
            },
            {
                "region_id": "cerrado",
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
                "partition_key": "region_id=cerrado/year=2025/month=10",
                "payload_checksum_sha256": "b" * 64,
                "raw_blob_uri": None,
            },
        ],
        schema=firms_schema,
    ).lazy()

    synced_part = sink.sync_dataset(
        "bronze_firms_hotspots",
        BRONZE_FIRMS_ARROW_SCHEMA,
        ("region_id", "year", "month"),
        [("cerrado", 2025, 9)],
        firms_lf,
    )
    assert synced_part == 1
    delete_calls = [
        (q, p)
        for q, p in live_conn.executed
        if q.startswith('DELETE FROM "bronze"."bronze_firms_hotspots"')
    ]
    assert len(delete_calls) == 1
    assert delete_calls[0][1] == [("cerrado", 2025, 9)]
    assert len(live_conn.copied[1][1]) == 1

    with pytest.raises(ConfigurationError):
        sink.sync_dataset(
            "bronze_firms_hotspots",
            BRONZE_FIRMS_ARROW_SCHEMA,
            ("region_id", "year", "month"),
            None,
            firms_lf,
        )

    # Retired 0-row partition still executes DELETE without opening COPY
    synced_empty = sink.sync_dataset(
        "bronze_firms_hotspots",
        BRONZE_FIRMS_ARROW_SCHEMA,
        ("region_id", "year", "month"),
        [("cerrado", 2025, 10)],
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
                "region_id": "cerrado",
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
                "region_id": "cerrado",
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
        ("region_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="r-1",
    )
    assert written == 2
    assert sink.calls[0] == (
        "silver_meteorology_daily",
        ("region_id", "year", "month"),
        (("cerrado", 2025, 10), ("cerrado", 2025, 9)),
        2,
    )

    # Zero-row retirement of (cerrado, 2025, 10) removes local leaf AND forwards retired tuple
    retired = repo.write_partitioned_atomic(
        pl.LazyFrame(schema=w_schema),
        "silver_meteorology_daily",
        ("region_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="r-2",
        replace_partitions=True,
        target_partitions=[("cerrado", 2025, 10)],
    )
    assert retired == 0
    assert sink.calls[1] == (
        "silver_meteorology_daily",
        ("region_id", "year", "month"),
        (("cerrado", 2025, 10),),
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
    (lake_dir / MARKER).write_text(
        json.dumps({"version": 1, "database_id": database_id("postgresql://neon:supersecret@ep-test.neon.tech/neondb")}),
        encoding="utf-8",
    )

    container = build_container(data_dir=lake_dir, config_dir=cfg_dir, require_credentials=False)
    try:
        assert container.db_sink is not None
        assert isinstance(container.bronze_repo, MirroringPartitionedParquetRepository)
        assert isinstance(container.silver_repo, MirroringPartitionedParquetRepository)
        assert isinstance(container.gold_repo, MirroringPartitionedParquetRepository)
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
    assert fake_conns[0].committed == 1
    assert fake_conns[0].closed is True
