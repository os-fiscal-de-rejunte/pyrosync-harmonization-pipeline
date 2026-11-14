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
from pyrosync.domain.models.entities import RegionSpec, SensorSpec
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
        regions: Sequence[RegionSpec],
        sensors: Sequence[SensorSpec],
        logger: TelemetryLoggerPort,
        metrics: MetricsCollectorPort,
    ) -> None:
        self._gold_dims = gold_dimensions
        self._bronze = bronze_ingestion
        self._silver = silver_cleaning
        self._gold_harm = gold_harmonization
        self._watermarks = watermark_service
        self._regions_by_id = {r.region_id: r for r in regions}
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
        target_region_ids = (
            tuple(request.region_ids) if request.region_ids else tuple(self._regions_by_id.keys())
        )
        target_regions: list[RegionSpec] = []
        for rid in target_region_ids:
            if rid not in self._regions_by_id:
                raise ConfigurationError(f"Unknown region_id requested: {rid!r}")
            target_regions.append(self._regions_by_id[rid])

        self._logger.info(
            "pipeline_run_started",
            run_id=run_id,
            start_date=request.start_date.isoformat(),
            end_date=request.end_date.isoformat(),
            regions=list(target_region_ids),
        )

        # 1. Seed conformed global dimensions + isolated single-copy sentinels once
        self._gold_dims.seed_conformed_dimensions(
            regions=target_regions,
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
                region_ids=target_region_ids,
                source_apis=request.source_apis,
                include_static=request.include_static,
                run_id=run_id,
            ),
            fail_fast=request.fail_fast,
            today=today,
        )

        if bronze_summary.units_failed or bronze_summary.errors:
            return PipelineRunReport(
                run_id=run_id,
                started_at_utc=started_at,
                finished_at_utc=datetime.now(UTC),
                bronze=bronze_summary,
                silver=LayerExecutionSummary(layer="silver"),
                gold=LayerExecutionSummary(layer="gold"),
                errors=bronze_summary.errors,
            )

        # 3. Silver cleaning & quarantine routing
        silver_summary = self._silver.execute(
            CleanRequest(
                start_date=request.start_date,
                end_date=request.end_date,
                region_ids=target_region_ids,
                run_id=run_id,
            )
        )

        if silver_summary.units_failed or silver_summary.errors:
            return PipelineRunReport(
                run_id=run_id,
                started_at_utc=started_at,
                finished_at_utc=datetime.now(UTC),
                bronze=bronze_summary,
                silver=silver_summary,
                gold=LayerExecutionSummary(layer="gold"),
                errors=silver_summary.errors,
            )

        # 4. Gold partition dimensions & Star/Snowflake harmonization
        gold_t0 = time.perf_counter()
        sp_cutoffs_by_family, _ = await self._watermarks.resolve_sp_cutoffs(self._sensors)
        sp_cutoffs_str = {fam.value: dt for fam, dt in sp_cutoffs_by_family.items()}
        effective_cutoff = request.effective_cutoff_date or request.end_date

        gold_commits: list[PartitionCommitResult] = []
        gold_total_rows = 0
        gold_units = 0
        month_scopes = iter_month_windows(request.start_date, request.end_date)

        for region_id in target_region_ids:
            for year, month, _ in month_scopes:
                self._gold_dims.build_partition_dimensions(region_id, year, month, run_id)
                det_rows, grid_rows = self._gold_harm.build_partition(
                    region_id=region_id,
                    year=year,
                    month=month,
                    sp_cutoffs=sp_cutoffs_str,
                    effective_cutoff_date=effective_cutoff,
                    run_id=run_id,
                )
                part_key = f"region_id={region_id}/year={year}/month={month}"
                gold_commits.append(
                    PartitionCommitResult(
                        dataset_name="fact_fire_detections",
                        partition_key=part_key,
                        rows_written=det_rows,
                    )
                )
                gold_commits.append(
                    PartitionCommitResult(
                        dataset_name="fact_grid_daily_fire_state",
                        partition_key=part_key,
                        rows_written=grid_rows,
                    )
                )
                gold_total_rows += det_rows + grid_rows
                gold_units += 1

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
