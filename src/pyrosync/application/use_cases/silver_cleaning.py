"""Silver cleaning use case orchestrating lazy validation and quarantine routing."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import date
from uuid import uuid4

import polars as pl

from pyrosync.application.coordination.partition_planner import iter_month_windows
from pyrosync.application.dto.requests import CleanRequest
from pyrosync.application.dto.results import LayerExecutionSummary, PartitionCommitResult
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.ports.repositories import (
    PartitionedParquetRepositoryPort,
    QuarantineSinkPort,
)
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort
from pyrosync.domain.ports.transformers import SilverTransformerPort

_ALL_SILVER_KEYS = ("firms", "masks", "weather", "land")


class SilverCleaningUseCase:
    """Transforms Bronze LazyFrames into validated Silver Parquet tables + Quarantine."""

    def __init__(
        self,
        bronze_repo: PartitionedParquetRepositoryPort,
        silver_repo: PartitionedParquetRepositoryPort,
        quarantine_sink: QuarantineSinkPort,
        transformers: Mapping[str, SilverTransformerPort],
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
        shards: Sequence[SpatialShardSpec],
        shard_registry: ShardRegistryPort | None = None,
    ) -> None:
        self._bronze = bronze_repo
        self._silver = silver_repo
        self._quarantine = quarantine_sink
        self._transformers = dict(transformers)
        self._logger = logger
        self._metrics = metrics
        self._shards_by_id = {s.shard_id: s for s in shards}
        self._shard_registry = shard_registry

    def _validate_shard_id(self, shard_id: str) -> None:
        if shard_id in self._shards_by_id:
            return
        if self._shard_registry is not None:
            self._shard_registry.get_shard(shard_id)
            return
        raise ConfigurationError(f"Unknown shard_id requested: {shard_id!r}")

    def execute(self, request: CleanRequest) -> LayerExecutionSummary:
        """Executes Silver validation, standardization, and dead-letter quarantine routing."""
        t0 = time.perf_counter()
        run_id = request.run_id or f"silver-{uuid4().hex[:12]}"
        target_shards = (
            list(request.shard_ids) if request.shard_ids else list(self._shards_by_id.keys())
        )
        for sid in target_shards:
            self._validate_shard_id(sid)

        active_keys = request.datasets or tuple(
            k for k in _ALL_SILVER_KEYS if k in self._transformers
        )
        for key in active_keys:
            if key not in _ALL_SILVER_KEYS:
                raise ConfigurationError(f"Unknown Silver dataset key: {key!r}")
            if key not in self._transformers:
                raise ConfigurationError(f"Missing SilverTransformerPort for {key!r}")

        month_scopes = iter_month_windows(request.start_date, request.end_date)
        years = sorted({y for y, _, _ in month_scopes})

        commits: list[PartitionCommitResult] = []
        total_rows = 0
        total_quarantined = 0

        for shard_id in target_shards:
            for year, month, _ in month_scopes:
                part_filter = (
                    (pl.col("shard_id") == shard_id)
                    & (pl.col("year") == year)
                    & (pl.col("month") == month)
                )
                part_key = f"shard_id={shard_id}/year={year}/month={month}"
                target_part: list[tuple[str | int, ...]] = [(shard_id, year, month)]

                if "firms" in active_keys:
                    bronze_lf = self._bronze.scan(
                        "bronze_firms_hotspots",
                        filters=part_filter,
                        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
                    )
                    valid_lf, q_lf = self._transformers["firms"].transform(bronze_lf, run_id)
                    q_rows = self._quarantine.write_quarantine(
                        q_lf, "silver_firms_detections", run_id
                    )
                    rows = self._silver.write_partitioned_atomic(
                        valid_lf,
                        dataset_name="silver_firms_detections",
                        partition_cols=["shard_id", "year", "month"],
                        expected_arrow_schema=SILVER_FIRMS_ARROW_SCHEMA,
                        run_id=run_id,
                        replace_partitions=True,
                        target_partitions=target_part,
                    )
                    total_rows += rows
                    total_quarantined += q_rows
                    commits.append(
                        PartitionCommitResult(
                            dataset_name="silver_firms_detections",
                            partition_key=part_key,
                            rows_written=rows,
                            quarantined_rows=q_rows,
                        )
                    )

                if "masks" in active_keys:
                    ornl_lf = self._bronze.scan(
                        "bronze_ornl_modis_subsets",
                        filters=part_filter,
                        expected_arrow_schema=BRONZE_MASK_PIXELS_ARROW_SCHEMA,
                    )
                    cmr_lf = self._bronze.scan(
                        "bronze_cmr_viirs_granules",
                        filters=part_filter,
                        expected_arrow_schema=BRONZE_MASK_PIXELS_ARROW_SCHEMA,
                    )
                    compact_lf = self._bronze.scan(
                        "bronze_compact_mask_cells",
                        filters=part_filter,
                        expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
                    )
                    pixel_lf = pl.concat([ornl_lf, cmr_lf], how="vertical")
                    has_pixels = not pixel_lf.limit(1).collect(engine="streaming").is_empty()
                    has_compact = not compact_lf.limit(1).collect(engine="streaming").is_empty()
                    valid_parts: list[pl.LazyFrame] = []
                    q_parts: list[pl.LazyFrame] = []
                    if has_pixels or not has_compact:
                        pix_valid, pix_q = self._transformers["masks"].transform(pixel_lf, run_id)
                        valid_parts.append(pix_valid)
                        q_parts.append(pix_q)
                    if has_compact:
                        cmp_valid, cmp_q = self._transformers["masks"].transform(compact_lf, run_id)
                        valid_parts.append(cmp_valid)
                        q_parts.append(cmp_q)
                    valid_lf = (
                        pl.concat(valid_parts, how="vertical")
                        if len(valid_parts) > 1
                        else valid_parts[0]
                    )
                    if has_pixels and has_compact:
                        valid_lf = valid_lf.sort("ingested_at_utc").unique(
                            subset=[
                                "shard_id",
                                "year",
                                "month",
                                "obs_date",
                                "h3_cell_sk",
                                "sensor_code",
                                "processing_tier",
                            ],
                            keep="last",
                        )
                    q_lf = (
                        pl.concat(q_parts, how="diagonal_relaxed")
                        if len(q_parts) > 1
                        else q_parts[0]
                    )
                    q_rows = self._quarantine.write_quarantine(
                        q_lf, "silver_observation_masks", run_id
                    )
                    rows = self._silver.write_partitioned_atomic(
                        valid_lf,
                        dataset_name="silver_observation_masks",
                        partition_cols=["shard_id", "year", "month"],
                        expected_arrow_schema=SILVER_MASKS_ARROW_SCHEMA,
                        run_id=run_id,
                        replace_partitions=True,
                        target_partitions=target_part,
                    )
                    total_rows += rows
                    total_quarantined += q_rows
                    commits.append(
                        PartitionCommitResult(
                            dataset_name="silver_observation_masks",
                            partition_key=part_key,
                            rows_written=rows,
                            quarantined_rows=q_rows,
                        )
                    )

                if "weather" in active_keys:
                    bronze_lf = self._bronze.scan(
                        "bronze_power_daily",
                        filters=part_filter,
                        expected_arrow_schema=BRONZE_POWER_ARROW_SCHEMA,
                    )
                    valid_lf, q_lf = self._transformers["weather"].transform(bronze_lf, run_id)
                    q_rows = self._quarantine.write_quarantine(
                        q_lf, "silver_meteorology_daily", run_id
                    )
                    rows = self._silver.write_partitioned_atomic(
                        valid_lf,
                        dataset_name="silver_meteorology_daily",
                        partition_cols=["shard_id", "year", "month"],
                        expected_arrow_schema=SILVER_WEATHER_ARROW_SCHEMA,
                        run_id=run_id,
                        replace_partitions=True,
                        target_partitions=target_part,
                    )
                    total_rows += rows
                    total_quarantined += q_rows
                    commits.append(
                        PartitionCommitResult(
                            dataset_name="silver_meteorology_daily",
                            partition_key=part_key,
                            rows_written=rows,
                            quarantined_rows=q_rows,
                        )
                    )

            if "land" in active_keys:
                nasadem_quarantined = False
                for year in years:
                    # Include NASADEM year=2000 so terrain broadcasts to target year
                    scan_years = sorted({year, 2000})
                    land_filter = (pl.col("shard_id") == shard_id) & pl.col("year").is_in(
                        scan_years
                    )
                    bronze_lf = self._bronze.scan(
                        "bronze_appeears_rasters",
                        filters=land_filter,
                        expected_arrow_schema=BRONZE_APPEEARS_ARROW_SCHEMA,
                    )
                    valid_lf, q_lf = self._transformers["land"].transform(bronze_lf, run_id)
                    q_to_write = (
                        q_lf.filter(pl.col("year").is_null() | (pl.col("year") != 2000))
                        if nasadem_quarantined and year != 2000
                        else q_lf
                    )
                    q_rows = self._quarantine.write_quarantine(
                        q_to_write, "silver_land_context", run_id
                    )
                    nasadem_quarantined = True
                    rows = self._silver.write_partitioned_atomic(
                        valid_lf.filter(pl.col("year") == year),
                        dataset_name="silver_land_context",
                        partition_cols=["shard_id", "year"],
                        expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA,
                        run_id=run_id,
                        replace_partitions=True,
                        target_partitions=[(shard_id, year)],
                    )
                    total_rows += rows
                    total_quarantined += q_rows
                    commits.append(
                        PartitionCommitResult(
                            dataset_name="silver_land_context",
                            partition_key=f"shard_id={shard_id}/year={year}",
                            rows_written=rows,
                            quarantined_rows=q_rows,
                        )
                    )

        elapsed = time.perf_counter() - t0
        self._metrics.increment("silver.rows_written", value=float(total_rows))
        self._metrics.increment("silver.rows_quarantined", value=float(total_quarantined))
        self._logger.info(
            "silver_cleaning_finished",
            run_id=run_id,
            partitions=len(commits),
            total_rows_written=total_rows,
            total_quarantined_rows=total_quarantined,
            duration_seconds=round(elapsed, 4),
        )
        return LayerExecutionSummary(
            layer="silver",
            units_succeeded=len(commits),
            total_rows_written=total_rows,
            total_quarantined_rows=total_quarantined,
            duration_seconds=elapsed,
            commits=tuple(commits),
        )

    def max_partition_date(self, shard_id: str, year: int, month: int) -> date | None:
        """Returns the latest committed Silver observation/detection date in a month."""
        part_filter = (
            (pl.col("shard_id") == shard_id) & (pl.col("year") == year) & (pl.col("month") == month)
        )
        candidates: list[date] = []
        for dataset_name, date_col, schema in (
            ("silver_firms_detections", "acq_date", SILVER_FIRMS_ARROW_SCHEMA),
            ("silver_observation_masks", "obs_date", SILVER_MASKS_ARROW_SCHEMA),
            ("silver_meteorology_daily", "obs_date", SILVER_WEATHER_ARROW_SCHEMA),
        ):
            val = (
                self._silver.scan(
                    dataset_name,
                    columns=[date_col],
                    filters=part_filter,
                    expected_arrow_schema=schema,
                )
                .select(pl.col(date_col).max())
                .collect(engine="streaming")
                .item()
            )
            if isinstance(val, date):
                candidates.append(val)
        return max(candidates) if candidates else None
