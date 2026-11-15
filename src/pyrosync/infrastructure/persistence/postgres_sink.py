"""PostgreSQL / Neon Cloud synchronization adapter mirroring Parquet Medallion tables."""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit, urlunsplit

import polars as pl
import psycopg
import pyarrow as pa
from psycopg import sql

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA,
    GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
)
from pyrosync.domain.contracts.gold_contracts import SENTINEL_SHARD_ID
from pyrosync.domain.exceptions import ConfigurationError, PersistenceError, SchemaDriftError
from pyrosync.domain.ports.repositories import (
    MedallionDatabaseSinkPort,
    PartitionedParquetRepositoryPort,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)

_KW_PASSWORD_RE = re.compile(r"(?i)(password\s*=\s*)('(?:\\'|[^'])*'|\"(?:\\\"|[^\"])*\"|\S+)")


@dataclass(frozen=True, slots=True)
class MedallionDatasetSpec:
    """Authoritative PostgreSQL schema target and partition keys for a Medallion table."""

    db_schema: Literal["bronze", "silver", "gold"]
    partition_cols: tuple[str, ...]
    arrow_schema: pa.Schema
    unique_key: tuple[str, ...] = ()


MEDALLION_DATASET_SPECS: dict[str, MedallionDatasetSpec] = {
    # Bronze (6)
    "bronze_firms_hotspots": MedallionDatasetSpec(
        "bronze", ("shard_id", "year", "month"), BRONZE_FIRMS_ARROW_SCHEMA
    ),
    "bronze_power_daily": MedallionDatasetSpec(
        "bronze", ("shard_id", "year", "month"), BRONZE_POWER_ARROW_SCHEMA
    ),
    "bronze_ornl_modis_subsets": MedallionDatasetSpec(
        "bronze", ("shard_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA
    ),
    "bronze_cmr_viirs_granules": MedallionDatasetSpec(
        "bronze", ("shard_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA
    ),
    "bronze_compact_mask_cells": MedallionDatasetSpec(
        "bronze", ("shard_id", "year", "month"), BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA
    ),
    "bronze_appeears_rasters": MedallionDatasetSpec(
        "bronze", ("shard_id", "year"), BRONZE_APPEEARS_ARROW_SCHEMA
    ),
    # Silver (4)
    "silver_firms_detections": MedallionDatasetSpec(
        "silver", ("shard_id", "year", "month"), SILVER_FIRMS_ARROW_SCHEMA
    ),
    "silver_observation_masks": MedallionDatasetSpec(
        "silver", ("shard_id", "year", "month"), SILVER_MASKS_ARROW_SCHEMA
    ),
    "silver_meteorology_daily": MedallionDatasetSpec(
        "silver", ("shard_id", "year", "month"), SILVER_WEATHER_ARROW_SCHEMA
    ),
    "silver_land_context": MedallionDatasetSpec(
        "silver", ("shard_id", "year"), SILVER_LAND_ARROW_SCHEMA
    ),
    # Gold (13)
    "fact_fire_detections": MedallionDatasetSpec(
        "gold", ("shard_id", "year", "month"), GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
    ),
    "fact_grid_daily_fire_state": MedallionDatasetSpec(
        "gold", ("shard_id", "year", "month"), GOLD_FACT_GRID_DAILY_ARROW_SCHEMA
    ),
    "dim_date": MedallionDatasetSpec("gold", (), GOLD_DIM_DATE_ARROW_SCHEMA),
    "dim_h3_cell": MedallionDatasetSpec("gold", ("shard_id",), GOLD_DIM_H3_CELL_ARROW_SCHEMA),
    "dim_merra2_grid": MedallionDatasetSpec("gold", (), GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA),
    "dim_sensor": MedallionDatasetSpec("gold", (), GOLD_DIM_SENSOR_ARROW_SCHEMA),
    "dim_observation_mask": MedallionDatasetSpec(
        "gold", (), GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA
    ),
    "dim_weather": MedallionDatasetSpec(
        "gold", ("shard_id", "year", "month"), GOLD_DIM_WEATHER_ARROW_SCHEMA
    ),
    "dim_vegetation_land": MedallionDatasetSpec(
        "gold", ("shard_id", "year"), GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA
    ),
    "dim_fire_event": MedallionDatasetSpec(
        "gold", ("shard_id", "year"), GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
    ),
    "ml_grid_daily_features": MedallionDatasetSpec(
        "gold", ("shard_id", "year", "month"), GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA
    ),
    "ml_training_samples": MedallionDatasetSpec(
        "gold", ("shard_id", "year"), GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA
    ),
    "ml_hotspot_forecasts": MedallionDatasetSpec(
        "gold", ("shard_id",), GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA
    ),
}

HOT_MEDALLION_DATASET_SPECS: dict[str, MedallionDatasetSpec] = {
    "fact_fire_detections": MEDALLION_DATASET_SPECS["fact_fire_detections"],
    "fact_grid_daily_fire_state": MEDALLION_DATASET_SPECS["fact_grid_daily_fire_state"],
    "dim_date": MEDALLION_DATASET_SPECS["dim_date"],
    "dim_h3_cell": MedallionDatasetSpec("gold", ("shard_id",), HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA),
    "dim_sensor": MEDALLION_DATASET_SPECS["dim_sensor"],
    "dim_observation_mask": MEDALLION_DATASET_SPECS["dim_observation_mask"],
    "dim_fire_event": MEDALLION_DATASET_SPECS["dim_fire_event"],
    "ml_hotspot_forecasts": MEDALLION_DATASET_SPECS["ml_hotspot_forecasts"],
}


def redact_dsn(dsn: str) -> str:
    """Masks passwords inside URI or keyword-style PostgreSQL connection strings."""
    trimmed = dsn.strip()
    if "://" in trimmed:
        parsed = urlsplit(trimmed)
        if parsed.password is not None:
            user = parsed.username or ""
            host = parsed.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            port_part = f":{parsed.port}" if parsed.port is not None else ""
            netloc = f"{user}:***@{host}{port_part}" if user else f":***@{host}{port_part}"
            return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return _KW_PASSWORD_RE.sub(r"\1***", trimmed)


def arrow_type_to_postgres(dt: pa.DataType) -> str:
    """Maps a PyArrow field type cleanly to an overflow-safe PostgreSQL DDL column type."""
    if pa.types.is_uint64(dt):
        return "NUMERIC(20, 0)"
    if pa.types.is_uint32(dt) or pa.types.is_int64(dt):
        return "BIGINT"
    if pa.types.is_int32(dt) or pa.types.is_uint16(dt):
        return "INTEGER"
    if pa.types.is_uint8(dt) or pa.types.is_int8(dt) or pa.types.is_int16(dt):
        return "SMALLINT"
    if pa.types.is_float32(dt):
        return "REAL"
    if pa.types.is_float64(dt):
        return "DOUBLE PRECISION"
    if pa.types.is_boolean(dt):
        return "BOOLEAN"
    if pa.types.is_date(dt):
        return "DATE"
    if pa.types.is_timestamp(dt):
        return "TIMESTAMPTZ" if dt.tz else "TIMESTAMP"
    if pa.types.is_string(dt) or pa.types.is_large_string(dt):
        return "TEXT"
    raise ConfigurationError(f"Unsupported Arrow column type for PostgreSQL DDL: {dt}")


def build_create_table_sql(
    db_schema: str,
    table_name: str,
    arrow_schema: pa.Schema,
) -> sql.Composed:
    """Constructs idempotent CREATE TABLE IF NOT EXISTS DDL from a PyArrow schema."""
    col_defs: list[sql.Composed] = []
    for field in arrow_schema:
        pg_type = arrow_type_to_postgres(field.type)
        null_clause = sql.SQL("") if field.nullable else sql.SQL(" NOT NULL")
        col_defs.append(
            sql.SQL("{} {}{}").format(sql.Identifier(field.name), sql.SQL(pg_type), null_clause)
        )
    return sql.SQL("CREATE TABLE IF NOT EXISTS {}.{} ({})").format(
        sql.Identifier(db_schema),
        sql.Identifier(table_name),
        sql.SQL(", ").join(col_defs),
    )


def _partition_tuples_filter(
    partition_cols: Sequence[str],
    partition_tuples: Sequence[tuple[str | int, ...]],
) -> pl.Expr:
    clauses = [
        pl.all_horizontal([pl.col(col) == val for col, val in zip(partition_cols, pt, strict=True)])
        for pt in partition_tuples
    ]
    return pl.any_horizontal(clauses) if clauses else pl.lit(False)


class TrackedParquetRepositoryProtocol(Protocol):
    """Repository protocol supporting partition-tracked atomic Parquet commits."""

    def scan(
        self,
        dataset_name: str,
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame: ...

    def scan_partitions(
        self,
        dataset_name: str,
        partition_cols: Sequence[str],
        partitions: Sequence[tuple[str | int, ...]],
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame: ...

    def write_partitioned_atomic_tracked(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> tuple[int, tuple[tuple[str | int, ...], ...]]: ...


class PostgresMedallionSink(MedallionDatabaseSinkPort):
    """Streaming PostgreSQL / Neon sink replacing partitions via parameterized DELETE + CSV COPY."""

    def __init__(
        self,
        dsn: str,
        *,
        connect_fn: Callable[..., Any] | None = None,
        batch_size: int = 5000,
        connect_timeout: int = 15,
        recreate_on_schema_drift: bool = False,
        dataset_specs: Mapping[str, MedallionDatasetSpec] | None = None,
    ) -> None:
        clean_dsn = dsn.strip()
        if not clean_dsn:
            raise ConfigurationError("DATABASE_URL must be non-empty for PostgresMedallionSink")
        if batch_size < 1:
            raise ConfigurationError(f"batch_size must be >= 1, got {batch_size}")
        self._dsn = clean_dsn
        self._safe_dsn = redact_dsn(clean_dsn)
        self._connect_fn = connect_fn or psycopg.connect
        self._batch_size = batch_size
        self._connect_timeout = connect_timeout
        self._recreate_on_schema_drift = recreate_on_schema_drift
        self._specs = dataset_specs if dataset_specs is not None else MEDALLION_DATASET_SPECS
        self._conn: Any | None = None
        self._ensured_tables: set[tuple[str, str]] = set()

    def _get_connection(self) -> Any:
        if self._conn is not None and not getattr(self._conn, "closed", False):
            return self._conn
        try:
            self._conn = self._connect_fn(
                self._dsn,
                autocommit=False,
                connect_timeout=self._connect_timeout,
            )
            return self._conn
        except Exception as exc:
            raise PersistenceError(
                f"Failed connecting to PostgreSQL ({self._safe_dsn}): {type(exc).__name__}"
            ) from exc

    def _reset_connection(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    def _ensure_table(
        self,
        cur: Any,
        db_schema: str,
        dataset_name: str,
        arrow_schema: pa.Schema,
        partition_cols: Sequence[str],
    ) -> None:
        if (db_schema, dataset_name) in self._ensured_tables:
            return
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(db_schema)))
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
            (db_schema, dataset_name),
        )
        existing_cols = [str(row[0]) for row in cur.fetchall()]
        expected_cols = list(arrow_schema.names)
        if existing_cols and existing_cols != expected_cols:
            if not self._recreate_on_schema_drift:
                raise SchemaDriftError(
                    f"Schema drift detected on {db_schema}.{dataset_name}: "
                    f"existing={existing_cols}, expected={expected_cols}"
                )
            cur.execute(
                sql.SQL("DROP TABLE IF EXISTS {}.{} CASCADE").format(
                    sql.Identifier(db_schema), sql.Identifier(dataset_name)
                )
            )

        cur.execute(build_create_table_sql(db_schema, dataset_name, arrow_schema))
        if partition_cols:
            idx_name = f"idx_{db_schema}_{dataset_name}_part"
            idx_cols = sql.SQL(", ").join(sql.Identifier(col) for col in partition_cols)
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {}.{} ({})").format(
                    sql.Identifier(idx_name),
                    sql.Identifier(db_schema),
                    sql.Identifier(dataset_name),
                    idx_cols,
                )
            )

    def _sync_once(
        self,
        *,
        db_schema: str,
        dataset_name: str,
        arrow_schema: pa.Schema,
        partition_cols: Sequence[str],
        partition_tuples: Sequence[tuple[str | int, ...]] | None,
        df: pl.DataFrame,
    ) -> int:
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                self._ensure_table(cur, db_schema, dataset_name, arrow_schema, partition_cols)
                if not partition_cols or partition_tuples is None:
                    cur.execute(
                        sql.SQL("TRUNCATE TABLE {}.{}").format(
                            sql.Identifier(db_schema), sql.Identifier(dataset_name)
                        )
                    )
                else:
                    where_sql = sql.SQL(" AND ").join(
                        sql.SQL("{} = %s").format(sql.Identifier(col)) for col in partition_cols
                    )
                    delete_sql = sql.SQL("DELETE FROM {}.{} WHERE {}").format(
                        sql.Identifier(db_schema),
                        sql.Identifier(dataset_name),
                        where_sql,
                    )
                    cur.executemany(delete_sql, [tuple(pt) for pt in partition_tuples])

                rows_synced = 0
                if not df.is_empty():
                    col_ids = sql.SQL(", ").join(
                        sql.Identifier(name) for name in arrow_schema.names
                    )
                    copy_sql = sql.SQL("COPY {}.{} ({}) FROM STDIN (FORMAT csv, NULL '')").format(
                        sql.Identifier(db_schema),
                        sql.Identifier(dataset_name),
                        col_ids,
                    )
                    with cur.copy(copy_sql) as copy:
                        for batch_df in df.iter_slices(self._batch_size):
                            csv_buf = io.BytesIO()
                            batch_df.write_csv(csv_buf, include_header=False, null_value="")
                            copy.write(csv_buf.getvalue())
                            rows_synced += batch_df.height
            conn.commit()
            self._ensured_tables.add((db_schema, dataset_name))
            return rows_synced
        except (psycopg.OperationalError, psycopg.InterfaceError, SchemaDriftError):
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        except Exception as exc:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise PersistenceError(
                f"PostgreSQL sync failed for {db_schema}.{dataset_name} ({self._safe_dsn}): "
                f"{type(exc).__name__}"
            ) from exc

    def sync_dataset(
        self,
        dataset_name: str,
        arrow_schema: pa.Schema,
        partition_cols: Sequence[str],
        partition_tuples: Sequence[tuple[str | int, ...]] | None,
        lf: pl.LazyFrame,
    ) -> int:
        """Replaces touched partitions (or truncates unpartitioned tables) and streams COPY rows."""
        spec = self._specs.get(dataset_name)
        if spec is None:
            raise ConfigurationError(
                f"Unknown Medallion dataset {dataset_name!r} for Postgres sync"
            )
        if partition_cols and partition_tuples is not None and len(partition_tuples) == 0:
            return 0

        col_names = list(arrow_schema.names)
        scoped_lf = lf.select(col_names)
        if partition_cols and partition_tuples is not None:
            scoped_lf = scoped_lf.filter(_partition_tuples_filter(partition_cols, partition_tuples))
        df = scoped_lf.collect(engine="streaming")

        for attempt in range(2):
            try:
                return self._sync_once(
                    db_schema=spec.db_schema,
                    dataset_name=dataset_name,
                    arrow_schema=arrow_schema,
                    partition_cols=partition_cols,
                    partition_tuples=partition_tuples,
                    df=df,
                )
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                self._reset_connection()
                if attempt == 1:
                    raise PersistenceError(
                        f"PostgreSQL connection error syncing {spec.db_schema}.{dataset_name} "
                        f"({self._safe_dsn}): {type(exc).__name__}"
                    ) from exc
        return 0

    def prune_expired_hot_windows(
        self,
        as_of_date: date,
        *,
        detections_days: int = 30,
        events_days: int = 90,
        grid_alerts_days: int = 7,
        forecasts_days: int = 7,
    ) -> dict[str, int]:
        """Enforces bounded TTL retention across hot Gold PostgreSQL tables."""
        det_cutoff_key = int((as_of_date - timedelta(days=detections_days)).strftime("%Y%m%d"))
        grid_cutoff_key = int((as_of_date - timedelta(days=grid_alerts_days)).strftime("%Y%m%d"))
        event_cutoff_dt = datetime.combine(
            as_of_date - timedelta(days=events_days), time.min, tzinfo=UTC
        )
        fc_cutoff_date = as_of_date - timedelta(days=forecasts_days)

        statements: list[tuple[str, sql.Composed, tuple[Any, ...]]] = [
            (
                "fact_fire_detections",
                sql.SQL("DELETE FROM {}.{} WHERE {} < %s").format(
                    sql.Identifier("gold"),
                    sql.Identifier("fact_fire_detections"),
                    sql.Identifier("date_key"),
                ),
                (det_cutoff_key,),
            ),
            (
                "dim_fire_event",
                sql.SQL("DELETE FROM {}.{} WHERE {} <> %s AND {} < %s").format(
                    sql.Identifier("gold"),
                    sql.Identifier("dim_fire_event"),
                    sql.Identifier("shard_id"),
                    sql.Identifier("end_datetime_utc"),
                ),
                (SENTINEL_SHARD_ID, event_cutoff_dt),
            ),
            (
                "fact_grid_daily_fire_state",
                sql.SQL("DELETE FROM {}.{} WHERE {} < %s").format(
                    sql.Identifier("gold"),
                    sql.Identifier("fact_grid_daily_fire_state"),
                    sql.Identifier("date_key"),
                ),
                (grid_cutoff_key,),
            ),
            (
                "ml_hotspot_forecasts",
                sql.SQL("DELETE FROM {}.{} WHERE {} < %s").format(
                    sql.Identifier("gold"),
                    sql.Identifier("ml_hotspot_forecasts"),
                    sql.Identifier("target_date"),
                ),
                (fc_cutoff_date,),
            ),
        ]

        deleted: dict[str, int] = {}
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                for table_name, stmt, params in statements:
                    sp_name = sql.Identifier(f"sp_prune_{table_name}")
                    cur.execute(sql.SQL("SAVEPOINT {}").format(sp_name))
                    try:
                        cur.execute(stmt, params)
                        row_count = max(0, int(getattr(cur, "rowcount", 0) or 0))
                    except psycopg.errors.UndefinedTable:
                        cur.execute(sql.SQL("ROLLBACK TO SAVEPOINT {}").format(sp_name))
                        deleted[table_name] = 0
                    else:
                        cur.execute(sql.SQL("RELEASE SAVEPOINT {}").format(sp_name))
                        deleted[table_name] = row_count
            conn.commit()
            return deleted
        except Exception as exc:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise PersistenceError(
                f"PostgreSQL hot-window pruning failed ({self._safe_dsn}): {type(exc).__name__}"
            ) from exc

    def close(self) -> None:
        self._reset_connection()


class MirroringPartitionedParquetRepository(PartitionedParquetRepositoryPort):
    """Wraps a tracked Parquet repository and mirrors committed partitions to SQL sink."""

    def __init__(
        self,
        inner: TrackedParquetRepositoryProtocol | AtomicPartitionedParquetRepository,
        db_sink: MedallionDatabaseSinkPort,
    ) -> None:
        self._inner = inner
        self._db_sink = db_sink

    def scan(
        self,
        dataset_name: str,
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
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
        return self._inner.scan_partitions(
            dataset_name=dataset_name,
            partition_cols=partition_cols,
            partitions=partitions,
            columns=columns,
            filters=filters,
            expected_arrow_schema=expected_arrow_schema,
        )

    def write_partitioned_atomic(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> int:
        rows_written, touched_partitions = self._inner.write_partitioned_atomic_tracked(
            lf=lf,
            dataset_name=dataset_name,
            partition_cols=partition_cols,
            expected_arrow_schema=expected_arrow_schema,
            run_id=run_id,
            replace_partitions=replace_partitions,
            target_partitions=target_partitions,
        )
        if partition_cols and not touched_partitions:
            return rows_written

        if partition_cols:
            sync_lf = self._inner.scan_partitions(
                dataset_name=dataset_name,
                partition_cols=partition_cols,
                partitions=touched_partitions,
                expected_arrow_schema=expected_arrow_schema,
            )
            partitions_arg: Sequence[tuple[str | int, ...]] | None = touched_partitions
        else:
            sync_lf = self._inner.scan(dataset_name, expected_arrow_schema=expected_arrow_schema)
            partitions_arg = None

        self._db_sink.sync_dataset(
            dataset_name=dataset_name,
            arrow_schema=expected_arrow_schema,
            partition_cols=partition_cols,
            partition_tuples=partitions_arg,
            lf=sync_lf,
        )
        return rows_written


def sync_layer_from_repository(
    layer: Literal["bronze", "silver", "gold"],
    repo: PartitionedParquetRepositoryPort,
    db_sink: MedallionDatabaseSinkPort,
) -> dict[str, int]:
    """Syncs all populated local Parquet datasets for a Medallion layer into PostgreSQL."""
    synced: dict[str, int] = {}
    for dataset_name, spec in MEDALLION_DATASET_SPECS.items():
        if spec.db_schema != layer:
            continue
        lf = repo.scan(dataset_name, expected_arrow_schema=spec.arrow_schema)
        if lf.limit(1).collect(engine="streaming").is_empty():
            synced[dataset_name] = 0
            continue
        synced[dataset_name] = db_sink.sync_dataset(
            dataset_name=dataset_name,
            arrow_schema=spec.arrow_schema,
            partition_cols=spec.partition_cols,
            partition_tuples=None,
            lf=lf,
        )
    return synced
