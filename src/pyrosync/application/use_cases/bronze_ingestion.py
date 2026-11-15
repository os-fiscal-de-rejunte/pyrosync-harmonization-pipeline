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
from pyrosync.application.coordination.global_shard_planner import GlobalShardPlanner
from pyrosync.application.coordination.partition_planner import (
    PartitionPlanner,
    iter_month_windows,
)
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.partition_plan import PartitionWorkUnit
from pyrosync.application.dto.requests import IngestRequest
from pyrosync.application.dto.results import LayerExecutionSummary, PartitionCommitResult
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import (
    ProcessingTier,
    SensorFamily,
    SourceAPI,
    WorkUnitStatus,
)
from pyrosync.domain.models.value_objects import IngestionAudit, ShardScope
from pyrosync.domain.policies.global_sharding import GLOBAL_LON_BANDS
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.extractors import DataExtractorPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort

_BRONZE_DATASET_SPECS: dict[str, tuple[tuple[str, ...], pa.Schema]] = {
    "bronze_firms_hotspots": (("shard_id", "year", "month"), BRONZE_FIRMS_ARROW_SCHEMA),
    "bronze_power_daily": (("shard_id", "year", "month"), BRONZE_POWER_ARROW_SCHEMA),
    "bronze_ornl_modis_subsets": (("shard_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA),
    "bronze_cmr_viirs_granules": (("shard_id", "year", "month"), BRONZE_MASK_PIXELS_ARROW_SCHEMA),
    "bronze_compact_mask_cells": (
        ("shard_id", "year", "month"),
        BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    ),
    "bronze_appeears_rasters": (("shard_id", "year"), BRONZE_APPEEARS_ARROW_SCHEMA),
}

_GLOBAL_API_DATASETS: dict[SourceAPI, str] = {
    SourceAPI.FIRMS: "bronze_firms_hotspots",
    SourceAPI.POWER: "bronze_power_daily",
    SourceAPI.ORNL_MODIS: "bronze_compact_mask_cells",
    SourceAPI.CMR_LPDAAC: "bronze_compact_mask_cells",
    SourceAPI.APPEEARS: "bronze_appeears_rasters",
}


def _scope_from_unit(unit: PartitionWorkUnit) -> ShardScope:
    if len(unit.partition_tuple) >= 3:
        return ShardScope(
            shard_id=str(unit.partition_tuple[0]),
            year=int(unit.partition_tuple[1]),
            month=int(unit.partition_tuple[2]),
        )
    return ShardScope(
        shard_id=str(unit.partition_tuple[0]),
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


def _replace_predicate(
    dataset_name: str,
    *,
    window_start: date,
    window_end: date,
    product: str,
    tier: ProcessingTier,
    sensors: Sequence[SensorSpec],
    target_shards: Sequence[str] = (),
    tile_id: str | None = None,
    only_non_sp: bool = False,
) -> pl.Expr:
    obs_date_expr = _bronze_obs_date_expr(dataset_name)
    in_window = (obs_date_expr >= pl.lit(window_start, dtype=pl.Date)) & (
        obs_date_expr <= pl.lit(window_end, dtype=pl.Date)
    )
    if target_shards:
        in_window = in_window & pl.col("shard_id").is_in(list(target_shards))
    if dataset_name == "bronze_compact_mask_cells":
        norm_tile = tile_id.strip().lower() if tile_id else ""
        if norm_tile and not norm_tile.startswith("global"):
            in_window = in_window & (pl.col("tile_id") == norm_tile)
    if only_non_sp:
        in_window = in_window & (pl.col("processing_tier") != pl.lit(ProcessingTier.SP.value))
    if dataset_name == "bronze_firms_hotspots":
        if tile_id and tile_id in GLOBAL_LON_BANDS:
            span = GLOBAL_LON_BANDS[tile_id]
            in_window = (
                in_window
                & (pl.col("longitude").cast(pl.Float64) >= span.west)
                & (pl.col("longitude").cast(pl.Float64) <= span.east)
            )
        if tier == ProcessingTier.SP:
            products: set[str] = {product}
            for sensor in sensors:
                if product in (sensor.firms_sp_source, sensor.firms_nrt_source):
                    products.update((sensor.firms_sp_source, sensor.firms_nrt_source))
            return in_window & pl.col("source_product").is_in(sorted(products))
        return in_window & (pl.col("source_product") == product)
    if dataset_name == "bronze_appeears_rasters":
        return in_window & (
            (pl.col("product_id") == product) | (pl.col("source_product") == product)
        )
    return in_window & (pl.col("source_product") == product)


_APPEEARS_NATURAL_KEY: tuple[str, ...] = (
    "shard_id",
    "year",
    "h3_cell_sk",
    "obs_date",
    "product_id",
    "layer_name",
)


def _collect_unit_obs_bounds(
    new_lf: pl.LazyFrame,
    dataset_name: str,
) -> tuple[dict[str, tuple[date, date]], dict[tuple[str, str], tuple[date, date]]]:
    has_tile = dataset_name == "bronze_compact_mask_cells"
    group_cols = ["source_product", "tile_id"] if has_tile else ["source_product"]
    bounds_df = (
        new_lf.with_columns(_bronze_obs_date_expr(dataset_name).alias("_obs_dt"))
        .group_by(group_cols)
        .agg(
            pl.col("_obs_dt").min().alias("_min_dt"),
            pl.col("_obs_dt").max().alias("_max_dt"),
        )
        .collect(engine="streaming")
    )
    prod_bounds: dict[str, tuple[date, date]] = {}
    tile_bounds: dict[tuple[str, str], tuple[date, date]] = {}
    for row in bounds_df.iter_rows(named=True):
        lo, hi = row["_min_dt"], row["_max_dt"]
        if not isinstance(lo, date) or not isinstance(hi, date):
            continue
        prod = str(row["source_product"])
        if prod in prod_bounds:
            prev_lo, prev_hi = prod_bounds[prod]
            prod_bounds[prod] = (min(prev_lo, lo), max(prev_hi, hi))
        else:
            prod_bounds[prod] = (lo, hi)
        if has_tile:
            tile_bounds[(prod, str(row["tile_id"]).strip().lower())] = (lo, hi)
    return prod_bounds, tile_bounds


def _resolved_unit_window(
    dataset_name: str,
    unit: GlobalWorkUnit,
    prod_bounds: Mapping[str, tuple[date, date]],
    tile_bounds: Mapping[tuple[str, str], tuple[date, date]],
) -> tuple[date, date, bool]:
    norm_tile = (unit.tile_id or "").strip().lower()
    if (
        dataset_name == "bronze_compact_mask_cells"
        and norm_tile
        and not norm_tile.startswith("global")
    ):
        if (unit.product, norm_tile) in tile_bounds:
            lo, hi = tile_bounds[(unit.product, norm_tile)]
            return lo, hi, True
        return unit.window.start, unit.window.end, False
    if unit.product in prod_bounds:
        lo, hi = prod_bounds[unit.product]
        return min(unit.window.start, lo), max(unit.window.end, hi), True
    return unit.window.start, unit.window.end, False


def _replace_predicate_for_unit(
    dataset_name: str,
    unit: PartitionWorkUnit,
    sensors: Sequence[SensorSpec],
) -> pl.Expr:
    return _replace_predicate(
        dataset_name,
        window_start=unit.window.start,
        window_end=unit.window.end,
        product=unit.product,
        tier=unit.tier,
        sensors=sensors,
    )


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
        shards: Sequence[SpatialShardSpec],
        sensors: Sequence[SensorSpec],
        *,
        global_extractors: Mapping[SourceAPI, GlobalBatchExtractorPort] | None = None,
        global_extractors_by_product: (
            Mapping[tuple[SourceAPI, str], GlobalBatchExtractorPort] | None
        ) = None,
        global_planner: GlobalShardPlanner | None = None,
    ) -> None:
        self._extractors = dict(extractors)
        self._global_extractors = dict(global_extractors) if global_extractors else {}
        self._global_extractors_by_product: dict[
            tuple[SourceAPI, str], GlobalBatchExtractorPort
        ] = {
            (api, product.upper()): ext
            for (api, product), ext in (global_extractors_by_product or {}).items()
        }
        self._global_planner = global_planner
        self._bronze = bronze_repo
        self._checkpoints = checkpoint_store
        self._planner = planner
        self._watermarks = watermark_service
        self._dispatcher = dispatcher
        self._logger = logger
        self._metrics = metrics
        self._shards_by_id = {s.shard_id: s for s in shards}
        self._sensors = list(sensors)

    def _select_shards(self, shard_ids: Sequence[str]) -> list[SpatialShardSpec]:
        if not shard_ids:
            return list(self._shards_by_id.values())
        selected: list[SpatialShardSpec] = []
        for sid in shard_ids:
            if sid not in self._shards_by_id:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")
            selected.append(self._shards_by_id[sid])
        return selected

    def _select_global_shards(self, shard_ids: Sequence[str]) -> list[SpatialShardSpec]:
        assert self._global_planner is not None
        registry = self._global_planner.registry
        if not shard_ids:
            all_reg = list(registry.all_land_shards())
            return all_reg if all_reg else list(self._shards_by_id.values())
        selected: list[SpatialShardSpec] = []
        for sid in shard_ids:
            spec = self._shards_by_id.get(sid)
            selected.append(spec if spec is not None else registry.get_shard(sid))
        return selected

    def _resolve_global_extractor(
        self,
        source_api: SourceAPI,
        product: str,
    ) -> GlobalBatchExtractorPort | None:
        norm = product.strip().upper()
        return (
            self._global_extractors_by_product.get((source_api, norm))
            or self._global_extractors_by_product.get((source_api, norm.split(".", 1)[0]))
            or self._global_extractors.get(source_api)
        )

    async def execute(
        self,
        request: IngestRequest,
        *,
        fail_fast: bool = False,
        today: date | None = None,
        advance_sp_watermark: bool = True,
    ) -> LayerExecutionSummary:
        """Executes Bronze partition planning, async extraction, and atomic Parquet commits."""
        if request.global_fanout:
            return await self.execute_global_fanout(
                request,
                fail_fast=fail_fast,
                today=today,
                advance_sp_watermark=advance_sp_watermark,
            )
        t0 = time.perf_counter()
        run_id = request.run_id or f"bronze-{uuid4().hex[:12]}"
        shards = self._select_shards(request.shard_ids)
        enabled_apis = (
            tuple(api for api in request.source_apis if api in self._extractors)
            if request.source_apis
            else tuple(self._extractors.keys())
        )

        sp_cutoffs, max_sp_by_product = await self._watermarks.resolve_sp_cutoffs(self._sensors)
        plan = self._planner.build_plan(
            shards=shards,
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
            shard = self._shards_by_id[unit.shard_id]
            return await extractor.extract_partition(
                shard=shard,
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
                shard_id=scope.shard_id,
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

    async def execute_global_fanout(
        self,
        request: IngestRequest,
        *,
        fail_fast: bool = False,
        today: date | None = None,
        advance_sp_watermark: bool = True,
    ) -> LayerExecutionSummary:
        """Executes global fan-out batch extraction routed atomically across multi-shard leaves."""
        if self._global_planner is None:
            raise ConfigurationError(
                "BronzeIngestionUseCase.execute_global_fanout requires global_planner"
            )
        t0 = time.perf_counter()
        run_id = request.run_id or f"bronze-global-{uuid4().hex[:12]}"
        shards = self._select_global_shards(request.shard_ids)
        target_shard_ids = tuple(s.shard_id for s in shards)
        available_apis = set(self._global_extractors.keys()) | {
            api for api, _ in self._global_extractors_by_product
        }
        enabled_apis = (
            tuple(api for api in request.source_apis if api in available_apis)
            if request.source_apis
            else tuple(sorted(available_apis, key=lambda api: api.value))
        )
        if not enabled_apis:
            return LayerExecutionSummary(
                layer="bronze",
                duration_seconds=time.perf_counter() - t0,
            )

        sp_cutoffs, max_sp_by_product = await self._watermarks.resolve_sp_cutoffs(self._sensors)
        plan = self._global_planner.build_plan(
            target_shards=target_shard_ids,
            sensors=self._sensors,
            start_date=request.start_date,
            end_date=request.end_date,
            sp_cutoffs_by_family=sp_cutoffs,
            source_apis=enabled_apis,
            include_static=request.include_static,
            today=today,
        )

        units_to_run: list[GlobalWorkUnit] = []
        units_skipped = 0
        for unit in plan.units:
            already_done = (
                self._checkpoints.get_work_unit_status(unit.unit_id) == WorkUnitStatus.COMPLETED
            )
            is_immutable = unit.tier in (ProcessingTier.SP, ProcessingTier.STATIC)
            if not request.force_reingest_sp and already_done and is_immutable:
                units_skipped += 1
                continue
            units_to_run.append(unit)

        async def _extract_global(unit: GlobalWorkUnit) -> tuple[pl.LazyFrame, IngestionAudit]:
            extractor = self._resolve_global_extractor(unit.source_api, unit.product)
            if extractor is None:
                raise ConfigurationError(
                    f"No global extractor registered for {unit.source_api.value}:{unit.product}"
                )
            return await extractor.extract_global_batch(unit=unit, run_id=run_id)

        outcomes = await self._dispatcher.dispatch_global_units(
            units_to_run,
            _extract_global,
            fail_fast=fail_fast,
            skip_completed=False,
        )

        by_dataset: dict[
            str,
            list[tuple[GlobalWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]],
        ] = defaultdict(list)
        for item in outcomes:
            by_dataset[_GLOBAL_API_DATASETS[item.unit.source_api]].append(
                (item.unit, item.result, item.error)
            )

        commits: list[PartitionCommitResult] = []
        errors: list[str] = []
        units_succeeded = 0
        units_failed = 0
        total_rows = 0

        for dataset_name, entries in sorted(by_dataset.items()):
            succeeded_entries = [
                (u, res) for u, res, err in entries if err is None and res is not None
            ]
            failed_errors = [err for _, _, err in entries if err is not None]
            units_succeeded += len(succeeded_entries)
            units_failed += len(failed_errors)
            errors.extend(failed_errors)
            if not succeeded_entries:
                continue

            part_cols, schema = _BRONZE_DATASET_SPECS[dataset_name]
            new_lf = (
                pl.concat([res[0] for _, res in succeeded_entries], how="vertical_relaxed")
                if len(succeeded_entries) > 1
                else succeeded_entries[0][1][0]
            )
            touched_df = new_lf.select(list(part_cols)).unique().collect(engine="streaming")
            touched_parts: set[tuple[str | int, ...]] = {
                tuple(row) for row in touched_df.iter_rows()
            }

            if dataset_name == "bronze_appeears_rasters":
                prod_bounds: dict[str, tuple[date, date]] = {}
                tile_bounds: dict[tuple[str, str], tuple[date, date]] = {}
                replace_preds: list[pl.Expr] = []
            else:
                prod_bounds, tile_bounds = _collect_unit_obs_bounds(new_lf, dataset_name)
                replace_preds = [
                    _replace_predicate(
                        dataset_name,
                        window_start=w_start,
                        window_end=w_end,
                        product=u.product,
                        tier=u.tier,
                        sensors=self._sensors,
                        target_shards=u.target_shards,
                        tile_id=u.tile_id,
                        only_non_sp=(
                            dataset_name == "bronze_compact_mask_cells"
                            and u.tier == ProcessingTier.SP
                            and not has_rows
                        ),
                    )
                    for u, _ in succeeded_entries
                    for w_start, w_end, has_rows in [
                        _resolved_unit_window(dataset_name, u, prod_bounds, tile_bounds)
                    ]
                ]

                # Scan existing SP candidate shard-months so empty SP clears superseded NRT rows.
                sp_units = [u for u, _ in succeeded_entries if u.tier == ProcessingTier.SP]
                if sp_units:
                    sp_candidates: set[tuple[str | int, ...]] = set()
                    for u in sp_units:
                        w_start, w_end, _ = _resolved_unit_window(
                            dataset_name, u, prod_bounds, tile_bounds
                        )
                        months = iter_month_windows(w_start, w_end)
                        for sid in u.target_shards or target_shard_ids:
                            for yr, mo, _ in months:
                                sp_candidates.add(
                                    (sid, yr, mo) if len(part_cols) == 3 else (sid, yr)
                                )
                    sp_only_preds = [
                        _replace_predicate(
                            dataset_name,
                            window_start=w_start,
                            window_end=w_end,
                            product=u.product,
                            tier=u.tier,
                            sensors=self._sensors,
                            target_shards=u.target_shards,
                            tile_id=u.tile_id,
                            only_non_sp=(
                                dataset_name == "bronze_compact_mask_cells"
                                and u.tier == ProcessingTier.SP
                                and not has_rows
                            ),
                        )
                        for u in sp_units
                        for w_start, w_end, has_rows in [
                            _resolved_unit_window(dataset_name, u, prod_bounds, tile_bounds)
                        ]
                    ]
                    sp_hit_df = (
                        self._bronze.scan_partitions(
                            dataset_name,
                            partition_cols=part_cols,
                            partitions=sorted(sp_candidates),
                            expected_arrow_schema=schema,
                        )
                        .filter(pl.any_horizontal(sp_only_preds).fill_null(False))
                        .select(list(part_cols))
                        .unique()
                        .collect(engine="streaming")
                    )
                    touched_parts.update(tuple(row) for row in sp_hit_df.iter_rows())

            if not touched_parts:
                continue

            sorted_parts = sorted(touched_parts, key=lambda pt: tuple(str(v) for v in pt))
            existing_lf = self._bronze.scan_partitions(
                dataset_name,
                partition_cols=part_cols,
                partitions=sorted_parts,
                expected_arrow_schema=schema,
            )
            if dataset_name == "bronze_appeears_rasters":
                if touched_df.is_empty():
                    preserved_lf = existing_lf
                else:
                    anti_keys = new_lf.select(list(_APPEEARS_NATURAL_KEY)).unique()
                    preserved_lf = existing_lf.join(
                        anti_keys,
                        on=list(_APPEEARS_NATURAL_KEY),
                        how="anti",
                    )
            else:
                preserved_lf = existing_lf.filter(
                    ~pl.any_horizontal(replace_preds).fill_null(False)
                )
            has_preserved = not preserved_lf.limit(1).collect(engine="streaming").is_empty()
            combined_lf = (
                pl.concat([preserved_lf, new_lf], how="vertical_relaxed")
                if has_preserved
                else new_lf
            )

            obs_date_expr = _bronze_obs_date_expr(dataset_name)
            stats_df = (
                combined_lf.group_by(list(part_cols))
                .agg(
                    pl.len().alias("_rows"),
                    (pl.col("processing_tier") != pl.lit(ProcessingTier.SP.value))
                    .any()
                    .alias("_has_non_sp"),
                    obs_date_expr.min().alias("_min_dt"),
                    obs_date_expr.max().alias("_max_dt"),
                )
                .collect(engine="streaming")
            )
            rows_written = self._bronze.write_partitioned_atomic(
                combined_lf,
                dataset_name=dataset_name,
                partition_cols=part_cols,
                expected_arrow_schema=schema,
                run_id=run_id,
                replace_partitions=True,
                target_partitions=sorted_parts,
            )
            total_rows += rows_written

            checksum_seed = "|".join(
                sorted(res[1].payload_checksum_sha256 for _, res in succeeded_entries)
            )
            manifest_hash = hashlib.sha256(checksum_seed.encode("utf-8")).hexdigest()
            stats_by_part: dict[
                tuple[str | int, ...], tuple[int, bool, date | None, date | None]
            ] = {
                tuple(row[: len(part_cols)]): (
                    int(row[len(part_cols)]),
                    bool(row[len(part_cols) + 1]),
                    row[len(part_cols) + 2] if isinstance(row[len(part_cols) + 2], date) else None,
                    row[len(part_cols) + 3] if isinstance(row[len(part_cols) + 3], date) else None,
                )
                for row in stats_df.iter_rows()
            }
            for pt in sorted_parts:
                part_rows, has_non_sp, obs_min, obs_max = stats_by_part.get(
                    pt, (0, True, None, None)
                )
                scope = (
                    ShardScope(shard_id=str(pt[0]), year=int(pt[1]), month=int(pt[2]))
                    if len(pt) >= 3
                    else ShardScope(shard_id=str(pt[0]), year=int(pt[1]), month=1)
                )
                is_sp_fin = self._is_global_partition_sp_finalized(
                    dataset_name=dataset_name,
                    scope=scope,
                    entries=entries,
                    has_non_sp=has_non_sp,
                    obs_min=obs_min,
                    obs_max=obs_max,
                    sp_cutoffs=sp_cutoffs,
                )
                self._checkpoints.record_partition_manifest(
                    layer="bronze",
                    dataset_name=dataset_name,
                    scope=scope,
                    manifest_hash=manifest_hash,
                    row_count=part_rows,
                    is_sp_finalized=is_sp_fin,
                )
                self._metrics.increment(
                    "bronze.rows_written",
                    value=float(part_rows),
                    dataset=dataset_name,
                    shard_id=scope.shard_id,
                )
                commits.append(
                    PartitionCommitResult(
                        dataset_name=dataset_name,
                        partition_key="/".join(
                            f"{col}={val}" for col, val in zip(part_cols, pt, strict=True)
                        ),
                        rows_written=part_rows,
                        is_sp_finalized=is_sp_fin,
                    )
                )

        self._update_global_watermarks(
            [u for u in units_to_run if u.source_api == SourceAPI.FIRMS],
            by_dataset.get("bronze_firms_hotspots", []),
            target_shard_ids,
            sp_cutoffs,
            max_sp_by_product,
            advance_sp_watermark=advance_sp_watermark,
        )

        elapsed = time.perf_counter() - t0
        self._logger.info(
            "bronze_global_fanout_finished",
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

    def _update_global_watermarks(
        self,
        firms_units: Sequence[GlobalWorkUnit],
        firms_outcomes: Sequence[
            tuple[GlobalWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]
        ],
        fallback_shards: tuple[str, ...],
        sp_cutoffs: Mapping[SensorFamily, date],
        max_sp_by_product: Mapping[str, date],
        *,
        advance_sp_watermark: bool,
    ) -> None:
        if not firms_units or any(err is not None for _, _, err in firms_outcomes):
            return
        max_avail = max(max_sp_by_product.values()) if max_sp_by_product else None
        sensors_by_family: dict[SensorFamily, set[str]] = defaultdict(set)
        for sensor in self._sensors:
            sensors_by_family[sensor.sensor_family].update(
                (sensor.firms_sp_source, sensor.firms_nrt_source)
            )
        committed_units = [u for u, res, err in firms_outcomes if err is None and res is not None]
        for shard_id in {
            sid for u in committed_units for sid in (u.target_shards or fallback_shards)
        }:
            shard_units = [
                u for u in committed_units if not u.target_shards or shard_id in u.target_shards
            ]
            for fam, fam_sources in sensors_by_family.items():
                matching = [u for u in shard_units if u.product in fam_sources]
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
                    shard_id,
                    sp_finalized=sp_fin,
                    nrt_end=max(nrt_ends) if nrt_ends else None,
                    availability_max_sp=max_avail,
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
        if dataset_name in ("bronze_firms_hotspots", "bronze_compact_mask_cells"):
            fams = sorted({s.sensor_family for s in self._sensors}, key=lambda f: f.value)
            return [sp_cutoffs.get(fam, date(1970, 1, 1)) for fam in fams] or [date(1970, 1, 1)]
        return []

    def _is_global_partition_sp_finalized(
        self,
        *,
        dataset_name: str,
        scope: ShardScope,
        entries: Sequence[
            tuple[GlobalWorkUnit, tuple[pl.LazyFrame, IngestionAudit] | None, str | None]
        ],
        has_non_sp: bool,
        obs_min: date | None,
        obs_max: date | None,
        sp_cutoffs: Mapping[SensorFamily, date],
    ) -> bool:
        if dataset_name == "bronze_appeears_rasters":
            matching_year = [
                (u, res, err)
                for u, res, err in entries
                if (not u.target_shards or scope.shard_id in u.target_shards)
                and u.window.start.year <= scope.year <= u.window.end.year
            ]
            return (
                scope.year == 2000
                and bool(matching_year)
                and all(err is None for _, _, err in matching_year)
            )

        cutoffs = self._relevant_sp_cutoffs(dataset_name, sp_cutoffs)
        if not cutoffs or has_non_sp:
            return False
        _, last_dom = calendar.monthrange(scope.year, scope.month)
        month_start = date(scope.year, scope.month, 1)
        month_end = date(scope.year, scope.month, last_dom)
        if month_end > min(cutoffs):
            return False

        matching_entries = [
            (u, res, err)
            for u, res, err in entries
            if (not u.target_shards or scope.shard_id in u.target_shards)
            and u.window.start <= month_end
            and u.window.end >= month_start
        ]
        if not matching_entries or any(
            err is not None or u.tier != ProcessingTier.SP for u, _, err in matching_entries
        ):
            return False

        min_unit_start = min(u.window.start for u, _, _ in matching_entries)
        max_unit_end = max(u.window.end for u, _, _ in matching_entries)
        if min_unit_start <= month_start and max_unit_end >= month_end:
            return True
        if obs_min is not None and obs_max is not None:
            return (
                min(min_unit_start, obs_min) <= month_start
                and max(max_unit_end, obs_max) >= month_end
            )
        return False

    def _is_partition_sp_finalized(
        self,
        *,
        dataset_name: str,
        scope: ShardScope,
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

        for shard_id in {u.shard_id for u in ran_units}:
            shard_units = [u for u in committed_firms_units if u.shard_id == shard_id]
            for fam, fam_sources in sensors_by_family.items():
                matching = [u for u in shard_units if u.product in fam_sources]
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
                    shard_id,
                    sp_finalized=sp_fin,
                    nrt_end=max(nrt_ends) if nrt_ends else None,
                    availability_max_sp=max_avail,
                )
