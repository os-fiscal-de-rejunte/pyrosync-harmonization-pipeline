"""End-to-end Medallion DAG orchestrator coordinating Seeding -> Bronze -> Silver -> Gold."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, date, datetime
from uuid import uuid4

from pyrosync.application.coordination.partition_planner import iter_month_windows
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import CleanRequest, IngestRequest, RunPipelineRequest
from pyrosync.application.dto.results import (
    LayerExecutionSummary,
    PartitionCommitResult,
    PipelineRunReport,
)
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import SensorSpec, SpatialShardSpec
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort


class PipelineRunner:
    """Executes the full Bronze -> Silver -> Gold Medallion DAG deterministically."""

    def __init__(
        self,
        gold_dimensions: GoldDimensionBuilderUseCase,
        bronze_ingestion: BronzeIngestionUseCase,
        silver_cleaning: SilverCleaningUseCase,
        gold_harmonization: GoldHarmonizationUseCase,
        watermark_service: WatermarkService,
        shards: Sequence[SpatialShardSpec],
        sensors: Sequence[SensorSpec],
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
    ) -> None:
        self._gold_dims = gold_dimensions
        self._bronze = bronze_ingestion
        self._silver = silver_cleaning
        self._gold_harm = gold_harmonization
        self._watermarks = watermark_service
        self._shards_by_id = {s.shard_id: s for s in shards}
        self._sensors = list(sensors)
        self._logger = logger
        self._metrics = metrics

    async def run(
        self,
        request: RunPipelineRequest,
        *,
        today: date | None = None,
    ) -> PipelineRunReport:
        """Executes Seeding -> Bronze -> Silver -> Gold and returns PipelineRunReport."""
        started_at = datetime.now(UTC)
        run_id = request.run_id or f"run-{uuid4().hex[:12]}"
        target_shard_ids = (
            tuple(request.shard_ids) if request.shard_ids else tuple(self._shards_by_id.keys())
        )
        target_shards: list[SpatialShardSpec] = []
        for sid in target_shard_ids:
            if sid not in self._shards_by_id:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")
            target_shards.append(self._shards_by_id[sid])

        self._logger.info(
            "pipeline_run_started",
            run_id=run_id,
            start_date=request.start_date.isoformat(),
            end_date=request.end_date.isoformat(),
            shards=list(target_shard_ids),
        )

        # 1. Seed conformed global dimensions + isolated single-copy sentinels once
        self._gold_dims.seed_conformed_dimensions(
            shards=target_shards,
            sensors=self._sensors,
            start_year=request.start_date.year,
            end_year=request.end_date.year,
            run_id=run_id,
        )

        # 2. Bronze ingestion
        bronze_summary = await self._bronze.execute(
            IngestRequest(
                start_date=request.start_date,
                end_date=request.end_date,
                shard_ids=target_shard_ids,
                source_apis=request.source_apis,
                include_static=request.include_static,
                global_fanout=request.global_fanout,
                run_id=run_id,
            ),
            fail_fast=request.fail_fast,
            today=today,
        )

        # 3. Silver cleaning & quarantine routing
        silver_summary = self._silver.execute(
            CleanRequest(
                start_date=request.start_date,
                end_date=request.end_date,
                shard_ids=target_shard_ids,
                run_id=run_id,
            )
        )
        self._gold_dims.refresh_h3_cell_biomes(list(target_shard_ids), run_id)

        # 4. Gold partition dimensions & Star/Snowflake harmonization
        gold_t0 = time.perf_counter()
        sp_cutoffs_by_family, _ = await self._watermarks.resolve_sp_cutoffs(self._sensors)
        sp_cutoffs_str = {fam.value: dt for fam, dt in sp_cutoffs_by_family.items()}
        all_families = sorted({s.sensor_family for s in self._sensors}, key=lambda f: f.value)
        external_shards = [sid for sid in self._shards_by_id if sid not in target_shard_ids]
        shard_cutoffs_map = self._watermarks.finalized_cutoffs_for_shards(
            external_shards, all_families
        )
        for tid in target_shard_ids:
            shard_cutoffs_map[tid] = sp_cutoffs_str
        effective_cutoff = request.effective_cutoff_date or request.end_date

        gold_commits: list[PartitionCommitResult] = []
        gold_total_rows = 0
        gold_units = 0
        month_scopes = iter_month_windows(request.start_date, request.end_date)
        built_dims: set[tuple[str, int, int]] = set()
        dirty_neighbors: set[tuple[str, int, int]] = set()
        owner_refresh: dict[str, set[int]] = {}

        def _record_gold_commits(sid: str, yr: int, mo: int, det_r: int, grid_r: int) -> None:
            nonlocal gold_total_rows
            part_key = f"shard_id={sid}/year={yr}/month={mo}"
            gold_commits.append(
                PartitionCommitResult("fact_fire_detections", part_key, rows_written=det_r)
            )
            gold_commits.append(
                PartitionCommitResult("fact_grid_daily_fire_state", part_key, rows_written=grid_r)
            )
            gold_total_rows += det_r + grid_r

        for shard_id in target_shard_ids:
            for year, month, _ in month_scopes:
                self._gold_dims.build_partition_dimensions(shard_id, year, month, run_id)
                built_dims.add((shard_id, year, month))
                gold_res = self._gold_harm.build_partition(
                    shard_id=shard_id,
                    year=year,
                    month=month,
                    sp_cutoffs=sp_cutoffs_str,
                    effective_cutoff_date=effective_cutoff,
                    run_id=run_id,
                    propagate_neighbors=True,
                    neighbor_sp_cutoffs=shard_cutoffs_map,
                )
                for nb_id in gold_res.dirty_neighbor_shards:
                    if nb_id in self._shards_by_id:
                        dirty_neighbors.add((nb_id, year, month))
                for own_id in gold_res.touched_owner_shards:
                    if own_id in self._shards_by_id:
                        owner_refresh.setdefault(own_id, set()).update(gold_res.affected_years)
                _record_gold_commits(shard_id, year, month, gold_res.det_rows, gold_res.grid_rows)
                gold_units += 1

        for nb_id, year, month in sorted(dirty_neighbors):
            if (nb_id, year, month) not in built_dims:
                self._gold_dims.build_partition_dimensions(nb_id, year, month, run_id)
                built_dims.add((nb_id, year, month))
            nb_res = self._gold_harm.build_partition(
                shard_id=nb_id,
                year=year,
                month=month,
                sp_cutoffs=shard_cutoffs_map.get(nb_id, sp_cutoffs_str),
                effective_cutoff_date=effective_cutoff,
                run_id=run_id,
                propagate_neighbors=False,
                neighbor_sp_cutoffs=shard_cutoffs_map,
            )
            for own_id in nb_res.touched_owner_shards:
                if own_id in self._shards_by_id:
                    owner_refresh.setdefault(own_id, set()).update(nb_res.affected_years)
            _record_gold_commits(nb_id, year, month, nb_res.det_rows, nb_res.grid_rows)

        for own_id, yrs in sorted(owner_refresh.items()):
            self._gold_harm.reconcile_event_owners([own_id], sorted(yrs), run_id)

        gold_elapsed = time.perf_counter() - gold_t0
        self._metrics.increment("gold.rows_written", value=float(gold_total_rows))
        gold_summary = LayerExecutionSummary(
            layer="gold",
            units_succeeded=gold_units,
            total_rows_written=gold_total_rows,
            duration_seconds=gold_elapsed,
            commits=tuple(gold_commits),
        )
        finished_at = datetime.now(UTC)
        self._logger.info(
            "pipeline_run_finished",
            run_id=run_id,
            bronze_rows=bronze_summary.total_rows_written,
            silver_rows=silver_summary.total_rows_written,
            gold_rows=gold_summary.total_rows_written,
        )
        return PipelineRunReport(
            run_id=run_id,
            started_at_utc=started_at,
            finished_at_utc=finished_at,
            bronze=bronze_summary,
            silver=silver_summary,
            gold=gold_summary,
            errors=bronze_summary.errors + silver_summary.errors + gold_summary.errors,
        )
