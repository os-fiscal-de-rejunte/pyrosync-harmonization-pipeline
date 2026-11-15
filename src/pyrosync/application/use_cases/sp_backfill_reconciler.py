"""Incremental SP-over-NRT backfill reconciler across Bronze, Silver, and Gold."""

from __future__ import annotations

import calendar
import time
from collections.abc import Sequence
from datetime import date
from uuid import uuid4

from pyrosync.application.coordination.partition_planner import iter_month_windows
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import CleanRequest, IngestRequest, ReconcileSPRequest
from pyrosync.application.dto.results import LayerExecutionSummary, PartitionCommitResult
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import ShardScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort

_RECONCILE_APIS: tuple[SourceAPI, ...] = (
    SourceAPI.FIRMS,
    SourceAPI.ORNL_MODIS,
    SourceAPI.CMR_LPDAAC,
    SourceAPI.POWER,
)


class SpBackfillReconcilerUseCase:
    """Detects newly finalized NASA SP dates and supersedes prior NRT partitions cleanly."""

    def __init__(
        self,
        watermark_service: WatermarkService,
        checkpoint_store: CheckpointStorePort,
        bronze_ingestion: BronzeIngestionUseCase,
        silver_cleaning: SilverCleaningUseCase,
        gold_dimensions: GoldDimensionBuilderUseCase,
        gold_harmonization: GoldHarmonizationUseCase,
        shards: Sequence[SpatialShardSpec],
        sensors: Sequence[SensorSpec],
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
    ) -> None:
        self._watermarks = watermark_service
        self._checkpoints = checkpoint_store
        self._bronze = bronze_ingestion
        self._silver = silver_cleaning
        self._gold_dims = gold_dimensions
        self._gold_harm = gold_harmonization
        self._shards_by_id = {s.shard_id: s for s in shards}
        self._sensors = list(sensors)
        self._logger = logger
        self._metrics = metrics

    async def reconcile(self, request: ReconcileSPRequest) -> LayerExecutionSummary:
        """Re-ingests newly confirmed SP partitions and rebuilds Silver + Gold."""
        t0 = time.perf_counter()
        run_id = request.run_id or f"reconcile-{uuid4().hex[:12]}"
        target_shards = (
            list(request.shard_ids) if request.shard_ids else list(self._shards_by_id.keys())
        )
        for sid in target_shards:
            if sid not in self._shards_by_id:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")

        sp_cutoffs_by_family, max_sp_by_product = await self._watermarks.resolve_sp_cutoffs(
            self._sensors
        )
        sp_cutoffs_str = {fam.value: dt for fam, dt in sp_cutoffs_by_family.items()}
        max_avail = max(max_sp_by_product.values()) if max_sp_by_product else None

        commits: list[PartitionCommitResult] = []
        errors: list[str] = []
        total_rows = 0
        units_succeeded = 0
        units_failed = 0
        units_skipped = 0

        families = sorted({s.sensor_family for s in self._sensors}, key=lambda f: f.value)
        pending_by_shard: list[tuple[str, dict[SensorFamily, tuple[date, date]]]] = []
        for shard_id in target_shards:
            pending_windows: dict[SensorFamily, tuple[date, date]] = {}
            for fam in families:
                cutoff = sp_cutoffs_by_family.get(fam, date(1970, 1, 1))
                win = self._watermarks.detect_backfill_scope(
                    fam,
                    shard_id,
                    cutoff,
                    default_lookback_days=request.lookback_days,
                )
                if win is not None:
                    pending_windows[fam] = (win.start, win.end)

            if not pending_windows:
                units_skipped += 1
                continue
            pending_by_shard.append((shard_id, pending_windows))

        if request.global_fanout and pending_by_shard:
            global_min = min(w[0] for _, pw in pending_by_shard for w in pw.values())
            global_max = max(w[1] for _, pw in pending_by_shard for w in pw.values())
            pending_shard_ids = tuple(sid for sid, _ in pending_by_shard)
            global_bronze = await self._bronze.execute_global_fanout(
                IngestRequest(
                    start_date=global_min,
                    end_date=global_max,
                    shard_ids=pending_shard_ids,
                    source_apis=_RECONCILE_APIS,
                    include_static=False,
                    force_reingest_sp=True,
                    global_fanout=True,
                    run_id=run_id,
                ),
                advance_sp_watermark=False,
            )
            if global_bronze.units_failed > 0:
                units_failed += global_bronze.units_failed
                errors.extend(global_bronze.errors)
                pending_by_shard = []

        for shard_id, pending_windows in pending_by_shard:
            min_start = min(w[0] for w in pending_windows.values())
            max_end = max(w[1] for w in pending_windows.values())
            month_windows = iter_month_windows(min_start, max_end)

            nrt_dates = [
                wm.nrt_watermark
                for fam in families
                if (wm := self._checkpoints.get_watermark(fam, shard_id)) is not None
                and wm.nrt_watermark is not None
            ]
            silver_dates = [
                dt
                for yr, mo, _ in month_windows
                if (dt := self._silver.max_partition_date(shard_id, yr, mo)) is not None
            ]
            effective_cutoff = (
                request.as_of_date
                if request.as_of_date is not None
                else max([max_end, *nrt_dates, *silver_dates])
            )

            if not request.global_fanout:
                bronze_summary = await self._bronze.execute(
                    IngestRequest(
                        start_date=min_start,
                        end_date=max_end,
                        shard_ids=(shard_id,),
                        source_apis=_RECONCILE_APIS,
                        include_static=False,
                        force_reingest_sp=True,
                        run_id=run_id,
                    ),
                    advance_sp_watermark=False,
                )
                if bronze_summary.units_failed > 0:
                    units_failed += bronze_summary.units_failed
                    errors.extend(bronze_summary.errors)
                    continue

            silver_summary = self._silver.execute(
                CleanRequest(
                    start_date=min_start,
                    end_date=max_end,
                    shard_ids=(shard_id,),
                    datasets=("firms", "masks", "weather"),
                    run_id=run_id,
                )
            )
            if silver_summary.units_failed > 0:
                units_failed += silver_summary.units_failed
                errors.extend(silver_summary.errors)
                continue

            all_sp_cutoff = (
                min(sp_cutoffs_by_family.values()) if sp_cutoffs_by_family else date(1970, 1, 1)
            )
            for year, month, _m_win in month_windows:
                self._gold_dims.build_partition_dimensions(shard_id, year, month, run_id)
                det_rows, grid_rows = self._gold_harm.build_partition(
                    shard_id, year, month, sp_cutoffs_str, effective_cutoff, run_id
                )
                _, last_dom = calendar.monthrange(year, month)
                month_finalized = date(year, month, last_dom) <= all_sp_cutoff
                scope = ShardScope(shard_id=shard_id, year=year, month=month)
                self._checkpoints.record_partition_manifest(
                    layer="gold",
                    dataset_name="fact_fire_detections",
                    scope=scope,
                    manifest_hash=f"sp-reconcile-{run_id}",
                    row_count=det_rows,
                    is_sp_finalized=month_finalized,
                )
                part_key = f"shard_id={shard_id}/year={year}/month={month}"
                commits.append(
                    PartitionCommitResult(
                        dataset_name="fact_fire_detections",
                        partition_key=part_key,
                        rows_written=det_rows,
                        is_sp_finalized=month_finalized,
                    )
                )
                commits.append(
                    PartitionCommitResult(
                        dataset_name="fact_grid_daily_fire_state",
                        partition_key=part_key,
                        rows_written=grid_rows,
                        is_sp_finalized=month_finalized,
                    )
                )
                total_rows += det_rows + grid_rows
                units_succeeded += 1

            for fam, (_, fam_end) in pending_windows.items():
                self._watermarks.advance_watermark(
                    fam,
                    shard_id,
                    sp_finalized=fam_end,
                    availability_max_sp=max_avail,
                )

        elapsed = time.perf_counter() - t0
        self._metrics.increment("sp_reconcile.rows_written", value=float(total_rows))
        self._logger.info(
            "sp_reconciliation_finished",
            run_id=run_id,
            units_succeeded=units_succeeded,
            units_failed=units_failed,
            units_skipped=units_skipped,
            total_rows_written=total_rows,
            duration_seconds=round(elapsed, 4),
        )
        return LayerExecutionSummary(
            layer="sp_reconciliation",
            units_succeeded=units_succeeded,
            units_failed=units_failed,
            units_skipped=units_skipped,
            total_rows_written=total_rows,
            duration_seconds=elapsed,
            commits=tuple(commits),
            errors=tuple(errors),
        )
