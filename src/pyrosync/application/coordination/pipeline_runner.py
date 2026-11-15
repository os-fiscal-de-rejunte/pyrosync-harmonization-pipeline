"""End-to-end Medallion DAG orchestrator coordinating Seeding -> Bronze -> Silver -> Gold."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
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
from pyrosync.application.use_cases.gold_ml_features import GoldMLFeatureUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import SensorSpec, SpatialShardSpec
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort


class PipelineRunner:
    """Executes the full Bronze -> Silver -> Gold -> ML -> Hot-TTL DAG deterministically."""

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
        gold_ml_features: GoldMLFeatureUseCase | None = None,
        shard_registry: ShardRegistryPort | None = None,
        hot_prune_fn: Callable[[date], Mapping[str, int]] | None = None,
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
        self._gold_ml_features = gold_ml_features
        self._shard_registry = shard_registry
        self._hot_prune_fn = hot_prune_fn

    def _resolve_shard(self, shard_id: str) -> SpatialShardSpec:
        spec = self._shards_by_id.get(shard_id)
        if spec is not None:
            return spec
        if self._shard_registry is not None:
            return self._shard_registry.get_shard(shard_id)
        raise ConfigurationError(f"Unknown shard_id requested: {shard_id!r}")

    def _known_shard_ids(self) -> set[str]:
        known = set(self._shards_by_id)
        if self._shard_registry is not None:
            known.update(s.shard_id for s in self._shard_registry.all_land_shards())
        return known

    async def run(
        self,
        request: RunPipelineRequest,
        *,
        today: date | None = None,
    ) -> PipelineRunReport:
        """Executes Seeding -> Bronze -> Silver -> Gold -> ML -> TTL prune."""
        started_at = datetime.now(UTC)
        run_id = request.run_id or f"run-{uuid4().hex[:12]}"
        if request.shard_ids:
            target_shards = [self._resolve_shard(sid) for sid in request.shard_ids]
        elif request.global_fanout and self._shard_registry is not None:
            reg_shards = list(self._shard_registry.all_land_shards())
            target_shards = reg_shards if reg_shards else list(self._shards_by_id.values())
        else:
            target_shards = list(self._shards_by_id.values())
        target_shard_ids = tuple(s.shard_id for s in target_shards)
        known_shard_ids = self._known_shard_ids()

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
        external_shards = [sid for sid in known_shard_ids if sid not in target_shard_ids]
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
        ml_partitions: set[tuple[str, int, int]] = set()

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
                    if nb_id in known_shard_ids:
                        dirty_neighbors.add((nb_id, year, month))
                for own_id in gold_res.touched_owner_shards:
                    if own_id in known_shard_ids:
                        owner_refresh.setdefault(own_id, set()).update(gold_res.affected_years)
                _record_gold_commits(shard_id, year, month, gold_res.det_rows, gold_res.grid_rows)
                ml_partitions.add((shard_id, year, month))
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
                if own_id in known_shard_ids:
                    owner_refresh.setdefault(own_id, set()).update(nb_res.affected_years)
            _record_gold_commits(nb_id, year, month, nb_res.det_rows, nb_res.grid_rows)
            ml_partitions.add((nb_id, year, month))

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

        # 6. Causal Gold ML daily features
        ml_summary: LayerExecutionSummary | None = None
        if self._gold_ml_features is not None:
            ml_t0 = time.perf_counter()
            ml_commits: list[PartitionCommitResult] = []
            ml_total_rows = 0
            for ml_sid, ml_yr, ml_mo in sorted(ml_partitions):
                ml_rows = self._gold_ml_features.build_month_features(ml_sid, ml_yr, ml_mo, run_id)
                ml_commits.append(
                    PartitionCommitResult(
                        dataset_name="ml_grid_daily_features",
                        partition_key=f"shard_id={ml_sid}/year={ml_yr}/month={ml_mo}",
                        rows_written=ml_rows,
                    )
                )
                ml_total_rows += ml_rows
            ml_summary = LayerExecutionSummary(
                layer="ml_features",
                units_succeeded=len(ml_commits),
                total_rows_written=ml_total_rows,
                duration_seconds=time.perf_counter() - ml_t0,
                commits=tuple(ml_commits),
            )

        # 7. Bounded hot SQL TTL window pruning
        if self._hot_prune_fn is not None:
            self._hot_prune_fn(today or effective_cutoff)

        finished_at = datetime.now(UTC)
        self._logger.info(
            "pipeline_run_finished",
            run_id=run_id,
            bronze_rows=bronze_summary.total_rows_written,
            silver_rows=silver_summary.total_rows_written,
            gold_rows=gold_summary.total_rows_written,
            ml_rows=ml_summary.total_rows_written if ml_summary is not None else 0,
        )
        return PipelineRunReport(
            run_id=run_id,
            started_at_utc=started_at,
            finished_at_utc=finished_at,
            bronze=bronze_summary,
            silver=silver_summary,
            gold=gold_summary,
            errors=bronze_summary.errors + silver_summary.errors + gold_summary.errors,
            ml_features=ml_summary,
        )
