"""Bronze ingestion use case coordinating partitioned NASA extractions and manifests."""

from __future__ import annotations

import calendar
import hashlib
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from uuid import uuid4

import polars as pl
import pyarrow as pa

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.partition_plan import PartitionWorkUnit
from pyrosync.application.dto.requests import IngestRequest
from pyrosync.application.dto.results import LayerExecutionSummary, PartitionCommitResult
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import RegionSpec, SensorSpec
from pyrosync.domain.models.enums import (
    ProcessingTier,
    SensorFamily,
    SourceAPI,
    WorkUnitStatus,
)
from pyrosync.domain.models.value_objects import IngestionAudit, PartitionScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.extractors import DataExtractorPort
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort

_BRONZE_DATASET_SPECS: dict[str, tuple[tuple[str, ...], pa.Schema]] = {
    "bronze_firms_hotspots": (("region_id", "year", "month"), BRONZE_FIRMS_ARROW_SCHEMA),
    "bronze_power_daily": (("region_id", "year", "month"), BRONZE_POWER_ARROW_SCHEMA),
    "bronze_ornl_modis_subsets": (("region_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA),
    "bronze_cmr_viirs_granules": (("region_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA),
    "bronze_appeears_rasters": (("region_id", "year"), BRONZE_APPEEARS_ARROW_SCHEMA),
}


def _scope_from_unit(unit: PartitionWorkUnit) -> PartitionScope:
    if len(unit.partition_tuple) >= 3:
        return PartitionScope(
            region_id=str(unit.partition_tuple[0]),
            year=int(unit.partition_tuple[1]),
            month=int(unit.partition_tuple[2]),
        )
    return PartitionScope(
        region_id=str(unit.partition_tuple[0]),
        year=int(unit.partition_tuple[1]),
        month=1,
    )


def _partition_filter_expr(part_cols: Sequence[str], part_tuple: tuple[str | int, ...]) -> pl.Expr:
    expr: pl.Expr = pl.lit(True)
    for col_name, val in zip(part_cols, part_tuple, strict=True):
        expr = expr & (pl.col(col_name) == val)
    return expr


def _bronze_obs_date_expr(dataset_name: str) -> pl.Expr:
    if dataset_name == "bronze_firms_hotspots":
        return pl.col("acq_date").str.strptime(pl.Date, "%Y-%m-%d", strict=False)
    if dataset_name == "bronze_power_daily":
        return pl.col("obs_date_yyyymmdd").str.strptime(pl.Date, "%Y%m%d", strict=False)
    return pl.col("obs_date").cast(pl.Date, strict=False)


def _replace_predicate_for_unit(
    dataset_name: str,
    unit: PartitionWorkUnit,
    sensors: Sequence[SensorSpec],
) -> pl.Expr:
    obs_date_expr = _bronze_obs_date_expr(dataset_name)
    in_window = (obs_date_expr >= pl.lit(unit.window.start, dtype=pl.Date)) & (
        obs_date_expr <= pl.lit(unit.window.end, dtype=pl.Date)
    )
    if dataset_name == "bronze_firms_hotspots":
        if unit.tier == ProcessingTier.SP:
            products: set[str] = {unit.product}
            for sensor in sensors:
                if unit.product in (sensor.firms_sp_source, sensor.firms_nrt_source):
                    products.update((sensor.firms_sp_source, sensor.firms_nrt_source))
            return in_window & pl.col("source_product").is_in(sorted(products))
        return in_window & (pl.col("source_product") == unit.product)
    if dataset_name == "bronze_appeears_rasters":
        return in_window & (
            (pl.col("product_id") == unit.product) | (pl.col("source_product") == unit.product)
        )
    return in_window & (pl.col("source_product") == unit.product)


class BronzeIngestionUseCase:
    """Plans, dispatches, atomically commits, and manifests Bronze NASA ingestions."""

    def __init__(
        self,
        extractors: Mapping[SourceAPI, DataExtractorPort],
        bronze_repo: PartitionedParquetRepositoryPort,
        checkpoint_store: CheckpointStorePort,
        planner: PartitionPlanner,
        watermark_service: WatermarkService,
        dispatcher: AsyncDispatcher,
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
        regions: Sequence[RegionSpec],
        sensors: Sequence[SensorSpec],
    ) -> None:
        self._extractors = dict(extractors)
        self._bronze = bronze_repo
        self._checkpoints = checkpoint_store
        self._planner = planner
        self._watermarks = watermark_service
        self._dispatcher = dispatcher
        self._logger = logger
        self._metrics = metrics
        self._regions_by_id = {r.region_id: r for r in regions}
        self._sensors = list(sensors)

    def _select_regions(self, region_ids: Sequence[str]) -> list[RegionSpec]:
        if not region_ids:
            return list(self._regions_by_id.values())
        selected: list[RegionSpec] = []
        for rid in region_ids:
            if rid not in self._regions_by_id:
                raise ConfigurationError(f"Unknown region_id requested: {rid!r}")
            selected.append(self._regions_by_id[rid])
        return selected

    async def execute(
        self,
        request: IngestRequest,
        *,
        fail_fast: bool = False,
        today: date | None = None,
        advance_sp_watermark: bool = True,
    ) -> LayerExecutionSummary:
        """Executes Bronze partition planning, async extraction, and atomic Parquet commits."""
        t0 = time.perf_counter()
        run_id = request.run_id or f"bronze-{uuid4().hex[:12]}"
        regions = self._select_regions(request.region_ids)
        enabled_apis = (
            tuple(api for api in request.source_apis if api in self._extractors)
            if request.source_apis
            else tuple(self._extractors.keys())
        )

        sp_cutoffs, max_sp_by_product = await self._watermarks.resolve_sp_cutoffs(self._sensors)
        plan = self._planner.build_plan(
            regions=regions,
            sensors=self._sensors,
            start_date=request.start_date,
            end_date=request.end_date,
            sp_cutoffs_by_family=sp_cutoffs,
            source_apis=enabled_apis,
            include_static=request.include_static,
            today=today,
        )

        # Group units by target Hive partition so batches commit atomically together
        groups: dict[tuple[str, tuple[str | int, ...]], list[PartitionWorkUnit]] = defaultdict(list)
        for unit in plan.units:
            groups[(unit.target_dataset, unit.partition_tuple)].append(unit)

        units_to_run: list[PartitionWorkUnit] = []
        units_skipped = 0
        for (dataset_name, _part_tuple), group_units in groups.items():
            scope = _scope_from_unit(group_units[0])
            already_finalized = self._checkpoints.is_partition_finalized(
                "bronze", dataset_name, scope
            )
            all_finalized_group = all(u.is_finalized_sp for u in group_units)
            if not request.force_reingest_sp and already_finalized and all_finalized_group:
                units_skipped += len(group_units)
                continue

            all_completed = all(
                self._checkpoints.get_work_unit_status(u.unit_key) == WorkUnitStatus.COMPLETED
                for u in group_units
            )
            has_mutable = any(
                u.tier in (ProcessingTier.NRT, ProcessingTier.REANALYSIS)
                or (u.tier == ProcessingTier.SP and not u.is_finalized_sp)
                for u in group_units
            )
            if not request.force_reingest_sp and all_completed and not has_mutable:
                units_skipped += len(group_units)
                continue

            units_to_run.extend(group_units)

        async def _extract_unit(unit: PartitionWorkUnit) -> tuple[pl.LazyFrame, IngestionAudit]:
            extractor = self._extractors[unit.source_api]
            region = self._regions_by_id[unit.region_id]
            return await extractor.extract_partition(
                region=region,
                window=unit.window,
                tile=unit.tile,
                product=unit.product,
                tier=unit.tier,
                run_id=run_id,
            )

        outcomes = await self._dispatcher.dispatch_units(
            units_to_run,
            _extract_unit,
            fail_fast=fail_fast,
            skip_completed=False,
        )

        outcomes_by_group: dict[
            tuple[str, tuple[str | int, ...]],
            list[tuple[PartitionWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]],
        ] = defaultdict(list)
        for item in outcomes:
            key = (item.unit.target_dataset, item.unit.partition_tuple)
            outcomes_by_group[key].append((item.unit, item.result, item.error))

        commits: list[PartitionCommitResult] = []
        errors: list[str] = []
        units_succeeded = 0
        units_failed = 0
        total_rows = 0

        for (dataset_name, part_tuple), entries in sorted(outcomes_by_group.items()):
            part_errors = [err for _, _, err in entries if err is not None]
            part_key = entries[0][0].partition_key
            if part_errors:
                units_failed += len(part_errors)
                units_succeeded += len(entries) - len(part_errors)
                errors.extend(part_errors)
                commits.append(
                    PartitionCommitResult(
                        dataset_name=dataset_name,
                        partition_key=part_key,
                        rows_written=0,
                        error="; ".join(part_errors),
                    )
                )
                continue

            units_succeeded += len(entries)
            checksums = [res[1].payload_checksum_sha256 for _, res, _ in entries if res is not None]
            part_cols, schema = _BRONZE_DATASET_SPECS[dataset_name]
            combined_lf, is_sp_fin = self._merge_with_preserved_bronze_rows(
                dataset_name=dataset_name,
                part_cols=part_cols,
                part_tuple=part_tuple,
                schema=schema,
                entries=entries,
                sp_cutoffs=sp_cutoffs,
            )

            rows_written = self._bronze.write_partitioned_atomic(
                combined_lf,
                dataset_name=dataset_name,
                partition_cols=part_cols,
                expected_arrow_schema=schema,
                run_id=run_id,
                replace_partitions=True,
                target_partitions=[part_tuple],
            )
            total_rows += rows_written
            manifest_hash = hashlib.sha256("|".join(sorted(checksums)).encode("utf-8")).hexdigest()
            scope = _scope_from_unit(entries[0][0])
            self._checkpoints.record_partition_manifest(
                layer="bronze",
                dataset_name=dataset_name,
                scope=scope,
                manifest_hash=manifest_hash,
                row_count=rows_written,
                is_sp_finalized=is_sp_fin,
            )
            self._metrics.increment(
                "bronze.rows_written",
                value=float(rows_written),
                dataset=dataset_name,
                region_id=scope.region_id,
            )
            commits.append(
                PartitionCommitResult(
                    dataset_name=dataset_name,
                    partition_key=part_key,
                    rows_written=rows_written,
                    is_sp_finalized=is_sp_fin,
                )
            )

        self._update_watermarks(
            units_to_run,
            outcomes_by_group,
            sp_cutoffs,
            max_sp_by_product,
            advance_sp_watermark=advance_sp_watermark,
        )

        elapsed = time.perf_counter() - t0
        self._logger.info(
            "bronze_ingestion_finished",
            run_id=run_id,
            units_succeeded=units_succeeded,
            units_failed=units_failed,
            units_skipped=units_skipped,
            total_rows_written=total_rows,
            duration_seconds=round(elapsed, 4),
        )
        return LayerExecutionSummary(
            layer="bronze",
            units_succeeded=units_succeeded,
            units_failed=units_failed,
            units_skipped=units_skipped,
            total_rows_written=total_rows,
            duration_seconds=elapsed,
            commits=tuple(commits),
            errors=tuple(errors),
        )

    def _merge_with_preserved_bronze_rows(
        self,
        *,
        dataset_name: str,
        part_cols: tuple[str, ...],
        part_tuple: tuple[str | int, ...],
        schema: pa.Schema,
        entries: Sequence[
            tuple[PartitionWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]
        ],
        sp_cutoffs: Mapping[SensorFamily, date],
    ) -> tuple[pl.LazyFrame, bool]:
        lfs = [res[0] for _, res, _ in entries if res is not None]
        new_lf = pl.concat(lfs, how="vertical_relaxed") if len(lfs) > 1 else lfs[0]

        existing_lf = self._bronze.scan(
            dataset_name,
            filters=_partition_filter_expr(part_cols, part_tuple),
            expected_arrow_schema=schema,
        )
        replace_preds = [
            _replace_predicate_for_unit(dataset_name, u, self._sensors) for u, _, _ in entries
        ]
        preserved_lf = existing_lf.filter(~pl.any_horizontal(replace_preds).fill_null(False))
        has_preserved = not preserved_lf.limit(1).collect(engine="streaming").is_empty()
        combined_lf = (
            pl.concat([preserved_lf, new_lf], how="vertical_relaxed") if has_preserved else new_lf
        )
        is_sp_fin = self._is_partition_sp_finalized(
            dataset_name=dataset_name,
            scope=_scope_from_unit(entries[0][0]),
            entries=entries,
            preserved_lf=preserved_lf if has_preserved else None,
            sp_cutoffs=sp_cutoffs,
        )
        return combined_lf, is_sp_fin

    def _relevant_sp_cutoffs(
        self,
        dataset_name: str,
        sp_cutoffs: Mapping[SensorFamily, date],
    ) -> list[date]:
        if dataset_name == "bronze_ornl_modis_subsets":
            return [sp_cutoffs.get(SensorFamily.MODIS, date(1970, 1, 1))]
        if dataset_name == "bronze_cmr_viirs_granules":
            return [sp_cutoffs.get(SensorFamily.VIIRS, date(1970, 1, 1))]
        if dataset_name == "bronze_firms_hotspots":
            fams = sorted({s.sensor_family for s in self._sensors}, key=lambda f: f.value)
            return [sp_cutoffs.get(fam, date(1970, 1, 1)) for fam in fams] or [date(1970, 1, 1)]
        return []

    def _is_partition_sp_finalized(
        self,
        *,
        dataset_name: str,
        scope: PartitionScope,
        entries: Sequence[
            tuple[PartitionWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]
        ],
        preserved_lf: pl.LazyFrame | None,
        sp_cutoffs: Mapping[SensorFamily, date],
    ) -> bool:
        if not all(u.is_finalized_sp for u, _, _ in entries):
            return False
        if dataset_name == "bronze_appeears_rasters":
            return scope.year == 2000

        cutoffs = self._relevant_sp_cutoffs(dataset_name, sp_cutoffs)
        if not cutoffs:
            return False
        effective_cutoff = min(cutoffs)
        _, last_dom = calendar.monthrange(scope.year, scope.month)
        month_start = date(scope.year, scope.month, 1)
        month_end = date(scope.year, scope.month, last_dom)
        if month_end > effective_cutoff:
            return False

        if preserved_lf is not None:
            obs_date_expr = _bronze_obs_date_expr(dataset_name)
            mutable_preserved = (
                preserved_lf.filter(
                    (pl.col("processing_tier") != pl.lit(ProcessingTier.SP.value))
                    | (obs_date_expr > pl.lit(effective_cutoff, dtype=pl.Date))
                )
                .limit(1)
                .collect(engine="streaming")
            )
            if not mutable_preserved.is_empty():
                return False

        min_unit_start = min(u.window.start for u, _, _ in entries)
        max_unit_end = max(u.window.end for u, _, _ in entries)
        if min_unit_start <= month_start and max_unit_end >= month_end:
            return True

        if preserved_lf is not None:
            date_bounds = preserved_lf.select(
                _bronze_obs_date_expr(dataset_name).min().alias("min_dt"),
                _bronze_obs_date_expr(dataset_name).max().alias("max_dt"),
            ).collect(engine="streaming")
            p_min = date_bounds["min_dt"][0]
            p_max = date_bounds["max_dt"][0]
            if isinstance(p_min, date) and isinstance(p_max, date):
                return (
                    min(min_unit_start, p_min) <= month_start
                    and max(max_unit_end, p_max) >= month_end
                )
        return False

    def _update_watermarks(
        self,
        ran_units: Sequence[PartitionWorkUnit],
        outcomes_by_group: Mapping[
            tuple[str, tuple[str | int, ...]],
            list[tuple[PartitionWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]],
        ],
        sp_cutoffs: Mapping[SensorFamily, date],
        max_sp_by_product: Mapping[str, date],
        *,
        advance_sp_watermark: bool = True,
    ) -> None:
        committed_firms_units = [
            u
            for entries in outcomes_by_group.values()
            if not any(err is not None for _, _, err in entries)
            for u, _, _ in entries
            if u.source_api == SourceAPI.FIRMS
        ]
        if not committed_firms_units:
            return
        max_avail = max(max_sp_by_product.values()) if max_sp_by_product else None
        sensors_by_family: dict[SensorFamily, set[str]] = defaultdict(set)
        for sensor in self._sensors:
            sensors_by_family[sensor.sensor_family].update(
                (sensor.firms_sp_source, sensor.firms_nrt_source)
            )

        for region_id in {u.region_id for u in ran_units}:
            reg_units = [u for u in committed_firms_units if u.region_id == region_id]
            for fam, fam_sources in sensors_by_family.items():
                matching = [u for u in reg_units if u.product in fam_sources]
                if not matching:
                    continue
                sp_ends = [u.window.end for u in matching if u.tier == ProcessingTier.SP]
                nrt_ends = [u.window.end for u in matching if u.tier == ProcessingTier.NRT]
                sp_cap = sp_cutoffs.get(fam)
                sp_fin = (
                    min(max(sp_ends), sp_cap)
                    if (advance_sp_watermark and sp_ends and sp_cap)
                    else None
                )
                self._watermarks.advance_watermark(
                    fam,
                    region_id,
                    sp_finalized=sp_fin,
                    nrt_end=max(nrt_ends) if nrt_ends else None,
                    availability_max_sp=max_avail,
                )
