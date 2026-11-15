"""Bounded hot-tier Neon/PostgreSQL sync policy and selective mirroring repository."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta

import polars as pl
import pyarrow as pa

from pyrosync.domain.contracts.gold_contracts import SENTINEL_SHARD_ID
from pyrosync.domain.ports.repositories import (
    HotTierSyncPolicyPort,
    MedallionDatabaseSinkPort,
    PartitionedParquetRepositoryPort,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import (
    HOT_MEDALLION_DATASET_SPECS,
    MEDALLION_DATASET_SPECS,
    TrackedParquetRepositoryProtocol,
)


class BoundedHotTierSyncPolicy(HotTierSyncPolicyPort):
    """Enforces bounded hot-serving windows, column pruning, and cold-table isolation."""

    def __init__(
        self,
        *,
        detections_days: int = 30,
        events_days: int = 90,
        grid_alerts_days: int = 7,
        forecasts_days: int = 7,
        forecast_min_prob: float = 0.15,
    ) -> None:
        self._detections_days = detections_days
        self._events_days = events_days
        self._grid_alerts_days = grid_alerts_days
        self._forecasts_days = forecasts_days
        self._forecast_min_prob = forecast_min_prob

    def should_sync_dataset(self, dataset_name: str, force_cold_sync: bool = False) -> bool:
        if force_cold_sync:
            return dataset_name in MEDALLION_DATASET_SPECS
        return dataset_name in HOT_MEDALLION_DATASET_SPECS

    def project_hot_schema(self, dataset_name: str, arrow_schema: pa.Schema) -> pa.Schema:
        hot_spec = HOT_MEDALLION_DATASET_SPECS.get(dataset_name)
        return hot_spec.arrow_schema if hot_spec is not None else arrow_schema

    def ttl_cutoff_date(self, dataset_name: str, as_of_date: date) -> date | None:
        windows = {
            "fact_fire_detections": self._detections_days,
            "dim_fire_event": self._events_days,
            "fact_grid_daily_fire_state": self._grid_alerts_days,
            "ml_hotspot_forecasts": self._forecasts_days,
        }
        days = windows.get(dataset_name)
        return None if days is None else as_of_date - timedelta(days=days)

    def filter_hot_rows(
        self, dataset_name: str, lf: pl.LazyFrame, as_of_date: date
    ) -> pl.LazyFrame:
        cutoff = self.ttl_cutoff_date(dataset_name, as_of_date)
        if cutoff is None:
            return lf
        cutoff_key = int(cutoff.strftime("%Y%m%d"))

        if dataset_name == "fact_fire_detections":
            return lf.filter(pl.col("date_key") >= cutoff_key)
        if dataset_name == "dim_fire_event":
            cutoff_dt = datetime.combine(cutoff, time.min, tzinfo=UTC)
            return lf.filter(
                (pl.col("shard_id") == SENTINEL_SHARD_ID)
                | (pl.col("end_datetime_utc") >= cutoff_dt)
            )
        if dataset_name == "fact_grid_daily_fire_state":
            return lf.filter(
                (pl.col("date_key") >= cutoff_key)
                & ((pl.col("total_detections_raw") > 0) | (pl.col("max_frp_density_mw_km2") > 0))
            )
        if dataset_name == "ml_hotspot_forecasts":
            return lf.filter(
                (pl.col("target_date") >= cutoff)
                & (pl.col("fire_prob_calibrated") >= self._forecast_min_prob)
            )
        return lf


class SelectiveHotGoldMirrorRepository(PartitionedParquetRepositoryPort):
    """Writes full Parquet to inner cold repo and selectively mirrors bounded hot tables to SQL."""

    def __init__(
        self,
        inner: TrackedParquetRepositoryProtocol | AtomicPartitionedParquetRepository,
        db_sink: MedallionDatabaseSinkPort,
        *,
        policy: HotTierSyncPolicyPort | None = None,
        as_of_date_fn: Callable[[], date] | None = None,
        force_cold_sync: bool = False,
    ) -> None:
        self._inner = inner
        self._db_sink = db_sink
        self._policy = policy or BoundedHotTierSyncPolicy()
        self._as_of_date_fn = as_of_date_fn or (lambda: datetime.now(UTC).date())
        self._force_cold_sync = force_cold_sync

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
        if not self._policy.should_sync_dataset(
            dataset_name, force_cold_sync=self._force_cold_sync
        ):
            return rows_written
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

        if self._force_cold_sync:
            target_schema = expected_arrow_schema
        else:
            sync_lf = self._policy.filter_hot_rows(dataset_name, sync_lf, self._as_of_date_fn())
            target_schema = self._policy.project_hot_schema(dataset_name, expected_arrow_schema)

        self._db_sink.sync_dataset(
            dataset_name=dataset_name,
            arrow_schema=target_schema,
            partition_cols=partition_cols,
            partition_tuples=partitions_arg,
            lf=sync_lf.select(list(target_schema.names)),
        )
        return rows_written


def sync_hot_gold_from_repository(
    repo: PartitionedParquetRepositoryPort,
    db_sink: MedallionDatabaseSinkPort,
    policy: HotTierSyncPolicyPort,
    *,
    as_of_date: date,
    force_cold_sync: bool = False,
) -> dict[str, int]:
    """Synchronizes bounded hot Gold tables (or full cold Gold if forced) from repo to SQL."""
    specs = MEDALLION_DATASET_SPECS if force_cold_sync else HOT_MEDALLION_DATASET_SPECS
    synced: dict[str, int] = {}
    for dataset_name, spec in specs.items():
        if spec.db_schema != "gold":
            continue
        if not policy.should_sync_dataset(dataset_name, force_cold_sync=force_cold_sync):
            continue
        full_schema = MEDALLION_DATASET_SPECS[dataset_name].arrow_schema
        lf = repo.scan(dataset_name, expected_arrow_schema=full_schema)
        if lf.limit(1).collect(engine="streaming").is_empty():
            synced[dataset_name] = 0
            continue
        if not force_cold_sync:
            lf = policy.filter_hot_rows(dataset_name, lf, as_of_date)
            target_schema = policy.project_hot_schema(dataset_name, full_schema)
        else:
            target_schema = full_schema
        synced[dataset_name] = db_sink.sync_dataset(
            dataset_name=dataset_name,
            arrow_schema=target_schema,
            partition_cols=spec.partition_cols,
            partition_tuples=None,
            lf=lf.select(list(target_schema.names)),
        )
    return synced
