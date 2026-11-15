"""TDD tests for Task 11: Full-halo antimeridian ST-DBSCAN and depth-1 reconciliation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import h3
import polars as pl
import pytest

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.pipeline_runner import PipelineRunner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import ReconcileSPRequest, RunPipelineRequest
from pyrosync.application.dto.results import GoldBuildResult
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.application.use_cases.sp_backfill_reconciler import SpBackfillReconcilerUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    SENTINEL_STR_KEY,
    find_orphaned_foreign_keys,
    has_unique_primary_key,
)
from pyrosync.domain.models.entities import SensorEpoch, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import (
    BoundingBox,
    DateWindow,
    IngestionAudit,
    SpatialTile,
)
from pyrosync.domain.policies.global_sharding import boundary_geo_span_from_h3, shard_halo_ids
from pyrosync.domain.ports.decoders import SpatialTileResolverPort
from pyrosync.domain.ports.extractors import DataAvailabilityPort, DataExtractorPort
from pyrosync.infrastructure.harmonization.empirical_frp_strategy import (
    EmpiricalPowerLawFrpStrategy,
)
from pyrosync.infrastructure.harmonization.h3_grid_strategy import H3HexGridStrategy
from pyrosync.infrastructure.harmonization.sp_nrt_watermark_strategy import (
    WatermarkSupersedingStrategy,
)
from pyrosync.infrastructure.harmonization.st_dbscan_strategy import STDBSCANEventStrategy
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
)
from pyrosync.infrastructure.transformers.silver_firms_transformer import SilverFirmsTransformer
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer
from pyrosync.infrastructure.transformers.silver_masks_transformer import SilverMasksTransformer
from pyrosync.infrastructure.transformers.silver_weather_transformer import SilverWeatherTransformer

# Antimeridian seam pair: 709.4m apart across +/-180 deg and across Res-1 H3 shards.
SHARD_WEST = "819a7ffffffffff"
LAT_WEST, LON_WEST = -7.7780, 179.998
SHARD_EAST = "817fbffffffffff"
LAT_EAST, LON_EAST = -7.7730, -179.998


def _make_shard(shard_id: str) -> SpatialShardSpec:
    lat, lon = h3.cell_to_latlng(shard_id)
    neighbors = tuple(sorted(n for n in shard_halo_ids(shard_id, k=1) if n != shard_id))
    return SpatialShardSpec(
        shard_id=shard_id,
        shard_resolution=1,
        center_lat=float(lat),
        center_lon=float(lon),
        span=boundary_geo_span_from_h3(shard_id),
        neighbor_shard_ids=neighbors,
        intersecting_tile_ids=("h00v09",),
        is_land_bearing=True,
        is_polar_ice=False,
    )


def _sensors() -> list[SensorSpec]:
    ep = (SensorEpoch("13:30", False, date(2000, 1, 1)),)
    return [
        SensorSpec(
            sensor_code="VIIRS_NOAA20",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="NOAA-20",
            firms_sp_source="VIIRS_NOAA20_SP",
            firms_nrt_source="VIIRS_NOAA20_NRT",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=ep,
            cmr_gridded_short_name="VNP14A1",
        )
    ]


class _StaticTileResolver(SpatialTileResolverPort):
    def resolve_tiles(self, shard: SpatialShardSpec) -> Sequence[SpatialTile]:
        return (SpatialTile("h00v09", BoundingBox(170.0, -10.0, 180.0, 0.0), -5.0, 175.0),)

    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        return ("h00v09",)


class _MutableAvailability(DataAvailabilityPort):
    def __init__(self, sp_dates: dict[str, date]) -> None:
        self.sp_dates = sp_dates

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return dict(self.sp_dates)


class _AntimeridianExtractor(DataExtractorPort):
    """Emits controlled cross-shard detections across antimeridian shards S_W and S_E."""

    def __init__(self, api: SourceAPI) -> None:
        self._api = api
        self.events_by_shard_and_tier: dict[
            tuple[str, ProcessingTier], list[tuple[date, str, float, float, float]]
        ] = {}

    @property
    def source_api(self) -> SourceAPI:
        return self._api

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        part_key = f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        now = datetime(2025, 9, 15, 0, 0, tzinfo=UTC)
        audit = IngestionAudit(
            ingestion_id=f"{run_id}-{self._api.value}-{shard.shard_id}",
            ingested_at_utc=now,
            source_api=self._api,
            source_endpoint=f"stub://{self._api.value}",
            source_product=product,
            processing_tier=tier,
            partition_key=part_key,
            payload_checksum_sha256=f"chk-{self._api.value}-{shard.shard_id}-{window.start}",
            raw_blob_uri=None,
        )

        if self._api == SourceAPI.FIRMS:
            schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
            rows: list[dict[str, object]] = []
            for acq_d, acq_t, lat, lon, frp in self.events_by_shard_and_tier.get(
                (shard.shard_id, tier), []
            ):
                if not (window.start <= acq_d <= window.end):
                    continue
                rows.append(
                    {
                        "shard_id": shard.shard_id,
                        "year": acq_d.year,
                        "month": acq_d.month,
                        "latitude": lat,
                        "longitude": lon,
                        "bright_mir_raw_k": 345.0,
                        "bright_tir_raw_k": 295.0,
                        "scan": 0.4,
                        "track": 0.4,
                        "acq_date": acq_d.isoformat(),
                        "acq_time": acq_t,
                        "satellite": "NOAA-20",
                        "instrument": "VIIRS",
                        "confidence_raw": "h",
                        "version": "2.0NRT" if tier == ProcessingTier.NRT else "2.0SP",
                        "frp": frp,
                        "daynight": "D",
                        "type_raw": 0,
                        "ingestion_id": audit.ingestion_id,
                        "ingested_at_utc": now,
                        "source_api": "FIRMS",
                        "source_endpoint": audit.source_endpoint,
                        "source_product": product,
                        "processing_tier": tier.value,
                        "partition_key": part_key,
                        "payload_checksum_sha256": audit.payload_checksum_sha256,
                        "raw_blob_uri": None,
                    }
                )
            return pl.DataFrame(rows, schema=schema).lazy(), audit

        if self._api == SourceAPI.POWER:
            schema = arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
            return pl.DataFrame([], schema=schema).lazy(), audit

        schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
        return pl.DataFrame([], schema=schema).lazy(), audit


def test_stdbscan_mints_canonical_origin_shard_key_across_antimeridian_and_prior_cutoff() -> None:
    strategy = STDBSCANEventStrategy(eps_spatial_m=1500.0, eps_temporal_hours=24.0, min_samples=2)
    c6_west = h3.str_to_int(h3.latlng_to_cell(LAT_WEST, LON_WEST, 6))
    c6_east = h3.str_to_int(h3.latlng_to_cell(LAT_EAST, LON_EAST, 6))

    halo_lf = pl.DataFrame(
        {
            "detection_nk": [101, 202],
            "shard_id": [SHARD_EAST, SHARD_WEST],
            "h3_cell_sk": [c6_east, c6_west],
            "acq_datetime_utc": [
                datetime(2025, 9, 1, 6, 0, tzinfo=UTC),
                datetime(2025, 9, 1, 12, 0, tzinfo=UTC),
            ],
            "latitude": [LAT_EAST, LAT_WEST],
            "longitude": [LON_EAST, LON_WEST],
        },
        schema={
            "detection_nk": pl.UInt64,
            "shard_id": pl.Utf8,
            "h3_cell_sk": pl.UInt64,
            "acq_datetime_utc": pl.Datetime("us", "UTC"),
            "latitude": pl.Float64,
            "longitude": pl.Float64,
        },
    ).lazy()

    out_west, _ = strategy.cluster_events(
        halo_lf.filter(pl.col("shard_id") == SHARD_WEST),
        halo_lf,
        SHARD_WEST,
        2025,
        9,
    )
    out_east, _ = strategy.cluster_events(
        halo_lf.filter(pl.col("shard_id") == SHARD_EAST),
        halo_lf,
        SHARD_EAST,
        2025,
        9,
    )
    key_west = out_west.collect()["fire_event_key"].item()
    key_east = out_east.collect()["fire_event_key"].item()

    assert key_west == f"{SHARD_EAST}_20250901_101"
    assert key_east == key_west


@pytest.mark.asyncio
async def test_antimeridian_sp_backfill_reconciles_depth1_neighbor_events_and_retires_stale_keys(
    lakehouse_dirs: dict[str, Path],
) -> None:
    s_west = _make_shard(SHARD_WEST)
    s_east = _make_shard(SHARD_EAST)
    shards = [s_west, s_east]
    sensors = _sensors()

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    avail = _MutableAvailability({"VIIRS_NOAA20_SP": date(2025, 8, 31)})
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(_StaticTileResolver(), merra2_lag_days=1)

    firms_ext = _AntimeridianExtractor(SourceAPI.FIRMS)
    # Phase 1: NRT only in SHARD_WEST on 2025-09-02 (2 clustered points + 1 trailing NRT on 09-10)
    firms_ext.events_by_shard_and_tier[(SHARD_WEST, ProcessingTier.NRT)] = [
        (date(2025, 9, 2), "1200", LAT_WEST, LON_WEST, 42.0),
        (date(2025, 9, 2), "1210", LAT_WEST + 0.001, LON_WEST, 35.0),
        (date(2025, 9, 10), "1400", -7.50, 179.50, 20.0),
    ]
    # Phase 2 SP backfill delivers earlier detection in SHARD_EAST on 2025-09-01 (18h prior)
    firms_ext.events_by_shard_and_tier[(SHARD_EAST, ProcessingTier.SP)] = [
        (date(2025, 9, 1), "1800", LAT_EAST, LON_EAST, 88.0),
    ]

    extractors: dict[SourceAPI, DataExtractorPort] = {
        SourceAPI.FIRMS: firms_ext,
        SourceAPI.POWER: _AntimeridianExtractor(SourceAPI.POWER),
        SourceAPI.ORNL_MODIS: _AntimeridianExtractor(SourceAPI.ORNL_MODIS),
        SourceAPI.CMR_LPDAAC: _AntimeridianExtractor(SourceAPI.CMR_LPDAAC),
    }

    async with AsyncDispatcher(checkpoints, logger, metrics, max_concurrency=4) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors=extractors,
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=shards,
            sensors=sensors,
        )
        silver_uc = SilverCleaningUseCase(
            bronze_repo=bronze_repo,
            silver_repo=silver_repo,
            quarantine_sink=quarantine_sink,
            transformers={
                "firms": SilverFirmsTransformer(),
                "masks": SilverMasksTransformer(),
                "weather": SilverWeatherTransformer(),
                "land": SilverLandTransformer(),
            },
            logger=logger,
            metrics=metrics,
            shards=shards,
        )
        gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo)
        gold_harm = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
            clustering_strategy=STDBSCANEventStrategy(
                eps_spatial_m=1500.0, eps_temporal_hours=24.0, min_samples=2
            ),
        )
        runner = PipelineRunner(
            gold_dimensions=gold_dims,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_harmonization=gold_harm,
            watermark_service=watermarks,
            shards=shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )

        # Phase 1: NRT PipelineRunner across both shards (only SHARD_WEST has 2025-09 detections)
        report1 = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 10),
                include_static=False,
                run_id="anti-p1",
            ),
            today=date(2025, 9, 15),
        )
        assert report1.succeeded is True

        events_p1 = gold_repo.scan(
            "dim_fire_event",
            filters=pl.col("fire_event_key") != SENTINEL_STR_KEY,
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        ).collect()
        assert events_p1.height == 1
        old_west_key = events_p1["fire_event_key"].item()
        assert old_west_key.startswith(f"{SHARD_WEST}_20250902_")
        assert events_p1["detection_count"].item() == 2

        # Phase 2: SP availability advances to 2025-09-05 -> reconcile ONLY SHARD_EAST!
        avail.sp_dates["VIIRS_NOAA20_SP"] = date(2025, 9, 5)
        reconciler = SpBackfillReconcilerUseCase(
            watermark_service=watermarks,
            checkpoint_store=checkpoints,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_dimensions=gold_dims,
            gold_harmonization=gold_harm,
            shards=shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )
        rec = await reconciler.reconcile(
            ReconcileSPRequest(
                shard_ids=(SHARD_EAST,),
                lookback_days=30,
                as_of_date=None,
                run_id="anti-sp-bf",
            )
        )
        assert rec.units_failed == 0

        # Global assertions: old SHARD_WEST event key retired, SHARD_EAST owns merged 3-det event
        facts_final = gold_repo.scan(
            "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
        ).collect()
        events_all = gold_repo.scan(
            "dim_fire_event", expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
        ).collect()
        events_final = events_all.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)

        # Trailing NRT in SHARD_WEST (09-10) must survive neighbor depth-1 re-harmonization!
        assert (
            20250910 in facts_final.filter(pl.col("shard_id") == SHARD_WEST)["date_key"].to_list()
        )
        assert (
            facts_final.height == 4
        )  # 1 in SHARD_EAST (09-01) + 3 in SHARD_WEST (09-02 x2, 09-10)

        assert has_unique_primary_key(events_all, "fire_event_key")
        assert events_final.height == 1
        new_east_key = events_final["fire_event_key"].item()
        assert new_east_key.startswith(f"{SHARD_EAST}_20250901_")
        assert new_east_key != old_west_key
        assert events_final["shard_id"].item() == SHARD_EAST
        assert events_final["detection_count"].item() == 3

        orphans = find_orphaned_foreign_keys(
            facts_final.lazy(),
            events_all.lazy(),
            "fire_event_key",
            "fire_event_key",
        )
        assert orphans.height == 0

        # Verify bounded GoldBuildResult directly with propagate_neighbors=False
        res_prop = gold_harm.build_partition(
            SHARD_WEST,
            2025,
            9,
            {"VIIRS": date(2025, 9, 5)},
            date(2025, 9, 10),
            "check-dto",
            propagate_neighbors=False,
        )
        assert isinstance(res_prop, GoldBuildResult)
        assert res_prop.dirty_neighbor_shards == ()

        # Also test PipelineRunner depth-1 neighbor reconciliation across sequential shard runs:
        # Remove SHARD_EAST SP backfill date via an independent earlier NRT in Run 2 after NRT Run 1
        # already created a SHARD_WEST key; PipelineRunner Run 2 must reconcile SHARD_WEST.
        firms_ext.events_by_shard_and_tier[(SHARD_WEST, ProcessingTier.NRT)] = [
            (date(2025, 10, 5), "1200", LAT_WEST, LON_WEST, 42.0),
            (date(2025, 10, 5), "1210", LAT_WEST + 0.001, LON_WEST, 35.0),
        ]
        firms_ext.events_by_shard_and_tier[(SHARD_EAST, ProcessingTier.NRT)] = []
        run_seq_1 = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 10, 1),
                end_date=date(2025, 10, 6),
                shard_ids=(SHARD_WEST,),
                include_static=False,
                run_id="anti-seq-1",
            ),
            today=date(2025, 10, 15),
        )
        assert run_seq_1.succeeded is True
        oct_before = gold_repo.scan(
            "dim_fire_event",
            filters=(pl.col("month") == 10) & (pl.col("fire_event_key") != SENTINEL_STR_KEY),
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        ).collect()
        assert oct_before.height == 1
        assert oct_before["fire_event_key"].item().startswith(f"{SHARD_WEST}_20251005_")

        firms_ext.events_by_shard_and_tier[(SHARD_EAST, ProcessingTier.NRT)] = [
            (date(2025, 10, 4), "1600", LAT_EAST, LON_EAST, 77.0),
        ]
        run_seq_2 = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 10, 1),
                end_date=date(2025, 10, 6),
                shard_ids=(SHARD_EAST,),
                include_static=False,
                run_id="anti-seq-2",
            ),
            today=date(2025, 10, 15),
        )
        assert run_seq_2.succeeded is True
        oct_events = gold_repo.scan(
            "dim_fire_event",
            filters=(pl.col("month") == 10) & (pl.col("fire_event_key") != SENTINEL_STR_KEY),
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        ).collect()
        assert oct_events.height == 1
        assert oct_events["fire_event_key"].item().startswith(f"{SHARD_EAST}_20251004_")
        assert oct_events["detection_count"].item() == 3

        # Prior-month 2025-08-31 event in SHARD_WEST is inherited by 2025-09-01 in SHARD_EAST
        # ONLY because acq_date < 2025-09-01 (unlike same-month 2025-09-02 keys above).
        firms_ext.events_by_shard_and_tier[(SHARD_WEST, ProcessingTier.SP)] = [
            (date(2025, 8, 31), "2200", LAT_WEST, LON_WEST, 55.0),
            (date(2025, 8, 31), "2210", LAT_WEST + 0.001, LON_WEST, 45.0),
        ]
        firms_ext.events_by_shard_and_tier[(SHARD_EAST, ProcessingTier.NRT)] = []
        aug_run = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 8, 31),
                end_date=date(2025, 8, 31),
                shard_ids=(SHARD_WEST,),
                include_static=False,
                run_id="anti-aug-1",
            ),
            today=date(2025, 9, 15),
        )
        assert aug_run.succeeded is True
        aug_key = (
            gold_repo.scan(
                "dim_fire_event",
                filters=(pl.col("month") == 8) & (pl.col("fire_event_key") != SENTINEL_STR_KEY),
                expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            )
            .collect()["fire_event_key"]
            .item()
        )
        assert aug_key.startswith(f"{SHARD_WEST}_20250831_")

        # Rebuild 2025-09 on SHARD_EAST -> 09-01 inherits Aug 31 key & updates detection_count
        east_sep = gold_harm.build_partition(
            SHARD_EAST,
            2025,
            9,
            {"VIIRS": date(2025, 9, 5)},
            date(2025, 9, 10),
            "anti-sep-inherit",
            propagate_neighbors=True,
        )
        assert SHARD_WEST in east_sep.touched_owner_shards
        gold_harm.reconcile_event_owners(
            east_sep.touched_owner_shards, east_sep.affected_years, "anti-sep-own"
        )
        aug_after = gold_repo.scan(
            "dim_fire_event",
            filters=pl.col("fire_event_key") == aug_key,
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        ).collect()
        assert aug_after["detection_count"].item() >= 3

        all_facts = gold_repo.scan(
            "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
        ).collect()
        all_events = gold_repo.scan(
            "dim_fire_event", expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
        ).collect()
        assert has_unique_primary_key(all_events, "fire_event_key")
        assert (
            find_orphaned_foreign_keys(
                all_facts.lazy(),
                all_events.lazy(),
                "fire_event_key",
                "fire_event_key",
            ).height
            == 0
        )


def test_st_dbscan_inherited_key_tie_breaks_deterministically_on_equal_timestamp() -> None:
    strategy = STDBSCANEventStrategy(
        eps_spatial_m=1500.0,
        eps_temporal_hours=24.0,
        min_samples=2,
        shard_res=1,
    )
    halo_ts = datetime(2025, 8, 31, 23, 30, tzinfo=UTC)

    cell_west = h3.latlng_to_cell(LAT_WEST, LON_WEST, 6)
    cell_east = h3.latlng_to_cell(LAT_EAST, LON_EAST, 6)
    row_z = {
        "detection_nk": 100,
        "acq_datetime_utc": halo_ts,
        "latitude": LAT_WEST,
        "longitude": LON_WEST,
        "h3_cell_sk": h3.str_to_int(cell_west),
        "shard_id": SHARD_WEST,
    }
    row_a = {
        "detection_nk": 200,
        "acq_datetime_utc": halo_ts,
        "latitude": LAT_WEST + 0.0005,
        "longitude": LON_WEST,
        "h3_cell_sk": h3.str_to_int(cell_west),
        "shard_id": SHARD_WEST,
    }
    row_cur = {
        "detection_nk": 300,
        "acq_datetime_utc": datetime(2025, 9, 1, 0, 30, tzinfo=UTC),
        "latitude": LAT_EAST,
        "longitude": LON_EAST,
        "h3_cell_sk": h3.str_to_int(cell_east),
        "shard_id": SHARD_EAST,
    }
    det_lf = pl.DataFrame([row_cur]).lazy()
    prior_z_first = pl.DataFrame(
        [
            {"detection_nk": 100, "fire_event_key": "z_shard_20250831_999"},
            {"detection_nk": 200, "fire_event_key": "a_shard_20250831_001"},
        ]
    ).lazy()
    prior_a_first = pl.DataFrame(
        [
            {"detection_nk": 200, "fire_event_key": "a_shard_20250831_001"},
            {"detection_nk": 100, "fire_event_key": "z_shard_20250831_999"},
        ]
    ).lazy()

    out_fwd_lf, _ = strategy.cluster_events(
        det_lf,
        pl.DataFrame([row_z, row_a, row_cur]).lazy(),
        SHARD_EAST,
        2025,
        9,
        prior_committed_events_lf=prior_z_first,
    )
    out_rev_lf, _ = strategy.cluster_events(
        det_lf,
        pl.DataFrame([row_a, row_z, row_cur]).lazy(),
        SHARD_EAST,
        2025,
        9,
        prior_committed_events_lf=prior_a_first,
    )
    assert out_fwd_lf.collect()["fire_event_key"].to_list() == ["a_shard_20250831_001"]
    assert out_rev_lf.collect()["fire_event_key"].to_list() == ["a_shard_20250831_001"]
