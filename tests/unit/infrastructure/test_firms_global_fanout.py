"""TDD unit tests for Commit 8: GlobalShardPlanner, FirmsGlobalExtractor, and global fanout."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import h3
import httpx
import polars as pl
import pytest
import respx

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.global_shard_planner import (
    GLOBAL_LON_BANDS,
    GlobalShardPlanner,
)
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.pipeline_runner import PipelineRunner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import (
    IngestRequest,
    ReconcileSPRequest,
    RunPipelineRequest,
)
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.application.use_cases.sp_backfill_reconciler import SpBackfillReconcilerUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import AuthenticationError, ConfigurationError
from pyrosync.domain.models.entities import (
    AoiPresetSpec,
    GlobalWorkUnit,
    SensorEpoch,
    SensorSpec,
    SpatialShardSpec,
)
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, GeoSpan
from pyrosync.domain.ports.decoders import SpatialTileResolverPort
from pyrosync.domain.ports.extractors import DataAvailabilityPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.infrastructure.extractors.firms_global_extractor import (
    STATIC_24H_CSV_PATHS,
    FirmsGlobalExtractor,
)
from pyrosync.infrastructure.harmonization.empirical_frp_strategy import (
    EmpiricalPowerLawFrpStrategy,
)
from pyrosync.infrastructure.harmonization.h3_grid_strategy import H3HexGridStrategy
from pyrosync.infrastructure.harmonization.sp_nrt_watermark_strategy import (
    WatermarkSupersedingStrategy,
)
from pyrosync.infrastructure.harmonization.st_dbscan_strategy import STDBSCANEventStrategy
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
    format_hive_relpath,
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


async def _instant_sleep(_: float) -> None:
    return None


def _make_shard(lat: float, lon: float, tiles: tuple[str, ...] = ("h13v09",)) -> SpatialShardSpec:
    sid = str(h3.latlng_to_cell(lat, lon, 1))
    span = GeoSpan(
        west=max(-180.0, lon - 2.0),
        south=max(-90.0, lat - 2.0),
        east=min(180.0, lon + 2.0),
        north=min(90.0, lat + 2.0),
    )
    return SpatialShardSpec(
        shard_id=sid,
        shard_resolution=1,
        center_lat=lat,
        center_lon=lon,
        span=span,
        neighbor_shard_ids=(),
        intersecting_tile_ids=tiles,
        is_land_bearing=True,
        is_polar_ice=False,
    )


class _StubShardRegistry(ShardRegistryPort):
    def __init__(self, shards: list[SpatialShardSpec]) -> None:
        self._shards = {s.shard_id: s for s in shards}

    def all_land_shards(self) -> tuple[SpatialShardSpec, ...]:
        return tuple(self._shards.values())

    def get_shard(self, shard_id: str) -> SpatialShardSpec:
        if shard_id not in self._shards:
            raise ConfigurationError(f"Unknown shard_id: {shard_id}")
        return self._shards[shard_id]

    def shards_for_bbox(self, span: GeoSpan) -> tuple[SpatialShardSpec, ...]:
        out: list[SpatialShardSpec] = []
        for shard in self._shards.values():
            if not (
                shard.span.north < span.south
                or shard.span.south > span.north
                or shard.span.east < span.west
                or shard.span.west > span.east
            ):
                out.append(shard)
        return tuple(out)

    def shards_for_preset(self, preset: AoiPresetSpec) -> tuple[SpatialShardSpec, ...]:
        b = preset.bbox
        return self.shards_for_bbox(GeoSpan(west=b.west, south=b.south, east=b.east, north=b.north))

    def shards_with_halo(self, shard_ids: Sequence[str], k: int = 1) -> tuple[str, ...]:
        return tuple(sorted(set(shard_ids)))

    def tiles_for_shards(self, shard_ids: Sequence[str]) -> tuple[str, ...]:
        tiles: set[str] = set()
        for sid in shard_ids:
            tiles.update(self._shards[sid].intersecting_tile_ids)
        return tuple(sorted(tiles))

    def shards_for_tile(self, tile_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(s.shard_id for s in self._shards.values() if tile_id in s.intersecting_tile_ids)
        )


class _StubTileResolver(SpatialTileResolverPort):
    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        return shard.intersecting_tile_ids


def _sensors() -> list[SensorSpec]:
    ep = (SensorEpoch("13:30", False, date(2000, 1, 1)),)
    return [
        SensorSpec(
            sensor_code="VIIRS_SNPP",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="N",
            firms_sp_source="VIIRS_SNPP_SP",
            firms_nrt_source="VIIRS_SNPP_NRT",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=ep,
            ornl_product=None,
            cmr_gridded_short_name="VNP14A1",
            cmr_swath_short_name="VNP14",
            cmr_version="002",
        ),
        SensorSpec(
            sensor_code="MODIS_TERRA",
            sensor_family=SensorFamily.MODIS,
            instrument="MODIS",
            satellite="Terra",
            firms_sp_source="MODIS_SP",
            firms_nrt_source="MODIS_NRT",
            nadir_res_m=1000,
            nadir_area_km2=1.0,
            orbital_altitude_km=705.0,
            mir_band_name="Band21",
            tir_band_name="Band31",
            epochs=ep,
            ornl_product="MOD14A1",
            cmr_gridded_short_name="MOD14A1",
            cmr_version="061",
            mpc_stac_collection="modis-14A1-061",
        ),
    ]


def test_global_shard_planner_emits_4_lon_bands_and_deduplicates_tiles() -> None:
    s_west_us = _make_shard(38.0, -120.0, tiles=("h08v05",))
    s_cerrado = _make_shard(-9.0, -45.0, tiles=("h13v09", "h13v10"))
    s_cerrado_adj = _make_shard(-7.0, -43.0, tiles=("h13v09",))
    s_europe = _make_shard(42.0, 20.0, tiles=("h19v04",))
    s_aussie = _make_shard(-25.0, 135.0, tiles=("h30v11",))
    registry = _StubShardRegistry([s_west_us, s_cerrado, s_cerrado_adj, s_europe, s_aussie])

    planner = GlobalShardPlanner(registry, firms_band_days=1)
    plan = planner.build_plan(
        target_shards=[],
        sensors=_sensors(),
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 2),
        sp_cutoffs_by_family={
            SensorFamily.VIIRS: date(2025, 9, 1),
            SensorFamily.MODIS: date(2025, 9, 1),
        },
        source_apis=[SourceAPI.FIRMS, SourceAPI.CMR_LPDAAC],
        include_static=False,
    )

    firms_units = [u for u in plan.units if u.source_api == SourceAPI.FIRMS]
    band_ids = {u.tile_id for u in firms_units}
    assert band_ids == set(GLOBAL_LON_BANDS.keys())
    assert all(u.window.days == 1 for u in firms_units)
    # 2 sensor families x 2 days x 4 bands = 16 units
    assert len(firms_units) == 16

    cmr_units = [u for u in plan.units if u.source_api == SourceAPI.CMR_LPDAAC]
    # Deduplicated tile h13v09 appears only ONCE per product despite 2 overlapping shards
    h13v09_vnp = [u for u in cmr_units if u.tile_id == "h13v09" and u.product == "VNP14A1"]
    assert len(h13v09_vnp) == 1
    assert set(h13v09_vnp[0].target_shards) == {s_cerrado.shard_id, s_cerrado_adj.shard_id}

    # Sub-selecting Cerrado only schedules the (-90, 0) longitude band
    cerrado_only = planner.build_plan(
        target_shards=[s_cerrado.shard_id],
        sensors=_sensors()[:1],
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 1),
        sp_cutoffs_by_family={SensorFamily.VIIRS: date(2025, 9, 1)},
        source_apis=[SourceAPI.FIRMS],
        include_static=False,
    )
    assert {u.tile_id for u in cerrado_only.units} == {"band_w090_e000"}

    # Static 24h NRT mode collapses NRT band calls into single global_24h feed per family
    static_plan = GlobalShardPlanner(registry, static_24h_nrt=True).build_plan(
        target_shards=[],
        sensors=_sensors()[:1],
        start_date=date(2025, 9, 2),
        end_date=date(2025, 9, 2),
        sp_cutoffs_by_family={SensorFamily.VIIRS: date(2025, 8, 31)},
        source_apis=[SourceAPI.FIRMS],
        include_static=False,
        today=date(2025, 9, 2),
    )
    assert len(static_plan.units) == 1
    assert static_plan.units[0].tile_id == "global_24h"


@respx.mock
async def test_firms_global_extractor_area_bands_and_static_24h_feeds(
    lakehouse_dirs: dict[str, Path],
) -> None:
    s_cerrado = _make_shard(-9.0, -45.0)
    s_us = _make_shard(38.0, -120.0)
    s_antimeridian = _make_shard(5.0, -180.0)

    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    # Dynamic 90 deg band with 14-col NRT (missing type -> None) and lon=180 -> -180 shard wrap
    band_csv = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
        f"{s_cerrado.center_lat},{s_cerrado.center_lon},345.2,0.4,0.4,2025-09-12,430,N,VIIRS,n,2.0NRT,295.1,18.4,D\n"
        f"5.0,180.0,330.0,0.5,0.5,2025-09-12,1200,N,VIIRS,h,2.0NRT,290.0,22.0,D\n"
        "0.0,-140.0,320.0,0.4,0.4,2025-09-12,0100,N,VIIRS,l,2.0NRT,285.0,5.0,N\n"
    )
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_NRT/-90.0,-90.0,0.0,90.0/1/2025-09-12"
    ).mock(return_value=httpx.Response(200, text=band_csv))

    # All 4 static 24h CSV feeds
    modis_csv = (
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight\n"
        f"{s_cerrado.center_lat},{s_cerrado.center_lon},332.5,1.0,1.0,2025-09-12,1315,Terra,MODIS,85,6.1NRT,291.0,42.0,D\n"
    )
    viirs_row = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight,type\n"
        f"{s_us.center_lat},{s_us.center_lon},350.0,0.4,0.4,2025-09-12,2010,N,VIIRS,h,2.0NRT,298.0,60.0,D,0\n"
    )
    respx.get(f"https://firms.test{STATIC_24H_CSV_PATHS['MODIS_NRT']}").mock(
        return_value=httpx.Response(200, text=modis_csv)
    )
    for prod in ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"):
        respx.get(f"https://firms.test{STATIC_24H_CSV_PATHS[prod]}").mock(
            return_value=httpx.Response(200, text=viirs_row)
        )

    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_SP/90.0,-90.0,180.0,90.0/1/2025-09-10"
    ).mock(return_value=httpx.Response(200, text="Invalid MAP_KEY"))

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(
            raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
        ) as http_client,
    ):
        extractor = FirmsGlobalExtractor(
            http_client, blob_store, "key-secret", base_url="https://firms.test"
        )
        assert isinstance(extractor, GlobalBatchExtractorPort)
        assert isinstance(extractor, DataAvailabilityPort)

        unit = GlobalWorkUnit(
            unit_id="u-band",
            source_api=SourceAPI.FIRMS,
            product="VIIRS_SNPP_NRT",
            tier=ProcessingTier.NRT,
            window=DateWindow(date(2025, 9, 12), date(2025, 9, 12)),
            tile_id="band_w090_e000",
            target_shards=(s_cerrado.shard_id, s_antimeridian.shard_id),
        )
        lf, audit = await extractor.extract_global_batch(unit, "run-global-1")
        df = lf.collect()
        assert df.schema == arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        assert "key-secret" not in audit.source_endpoint
        # Open ocean point (0, -140) filtered out; cerrado + wrapped antimeridian kept
        assert set(df["shard_id"].to_list()) == {s_cerrado.shard_id, s_antimeridian.shard_id}
        assert df["type_raw"].null_count() == 2
        assert df["acq_time"].to_list() == ["0430", "1200"]

        # Verify all 4 static 24h CSV feeds normalize cleanly without pandas or type column
        for prod, expected_shard in (
            ("MODIS_NRT", s_cerrado.shard_id),
            ("VIIRS_SNPP_NRT", s_us.shard_id),
            ("VIIRS_NOAA20_NRT", s_us.shard_id),
            ("VIIRS_NOAA21_NRT", s_us.shard_id),
        ):
            s_unit = GlobalWorkUnit(
                unit_id=f"u-{prod}",
                source_api=SourceAPI.FIRMS,
                product=prod,
                tier=ProcessingTier.NRT,
                window=DateWindow(date(2025, 9, 12), date(2025, 9, 12)),
                tile_id="global_24h",
                target_shards=(s_cerrado.shard_id, s_us.shard_id),
            )
            s_lf, s_audit = await extractor.extract_global_batch(s_unit, "run-24h")
            s_df = s_lf.collect()
            assert s_df.schema == arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
            assert s_df["shard_id"].to_list() == [expected_shard]
            assert STATIC_24H_CSV_PATHS[prod] == s_audit.source_endpoint

        bad_unit = GlobalWorkUnit(
            unit_id="u-bad",
            source_api=SourceAPI.FIRMS,
            product="VIIRS_SNPP_SP",
            tier=ProcessingTier.SP,
            window=DateWindow(date(2025, 9, 10), date(2025, 9, 10)),
            tile_id="band_e090_e180",
            target_shards=(),
        )
        with pytest.raises(AuthenticationError):
            await extractor.extract_global_batch(bad_unit, "run-bad")

        too_long = GlobalWorkUnit(
            unit_id="u-long",
            source_api=SourceAPI.FIRMS,
            product="VIIRS_SNPP_SP",
            tier=ProcessingTier.SP,
            window=DateWindow(date(2025, 9, 1), date(2025, 9, 7)),
            tile_id="band_e090_e180",
            target_shards=(),
        )
        with pytest.raises(ConfigurationError, match="at most 5 days"):
            await extractor.extract_global_batch(too_long, "run-long")


@respx.mock
async def test_bronze_execute_global_fanout_partitionby_and_reconcile(
    lakehouse_dirs: dict[str, Path],
) -> None:
    s_cerrado = _make_shard(-9.0, -45.0, tiles=("h13v09",))
    s_europe = _make_shard(42.0, 20.0, tiles=("h19v04",))
    shards = [s_cerrado, s_europe]
    registry = _StubShardRegistry(shards)
    sensors = _sensors()[:1]  # VIIRS_SNPP

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    avail_csv = "data_id,min_date,max_date\nVIIRS_SNPP_SP,2020-01-01,2025-09-01\n"
    respx.get("https://firms.test/api/data_availability/csv/key-secret/all").mock(
        return_value=httpx.Response(200, text=avail_csv)
    )
    # Day 1 & Day 2 NRT across W90..0 (cerrado) and E0..90 (europe)
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_NRT/-90.0,-90.0,0.0,90.0/1/2025-09-02"
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
                f"{s_cerrado.center_lat},{s_cerrado.center_lon},340.0,0.4,0.4,2025-09-02,1300,N,VIIRS,n,2.0NRT,292.0,15.0,D\n"
            ),
        )
    )
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_NRT/0.0,-90.0,90.0,90.0/1/2025-09-02"
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
                f"{s_europe.center_lat},{s_europe.center_lon},355.0,0.4,0.4,2025-09-02,1100,N,VIIRS,h,2.0NRT,299.0,35.0,D\n"
            ),
        )
    )
    # Day 3 NRT incremental check
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_NRT/-90.0,-90.0,0.0,90.0/1/2025-09-03"
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
                f"{s_cerrado.center_lat},{s_cerrado.center_lon},342.0,0.4,0.4,2025-09-03,1315,N,VIIRS,n,2.0NRT,293.0,18.0,D\n"
            ),
        )
    )
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_NRT/0.0,-90.0,90.0,90.0/1/2025-09-03"
    ).mock(return_value=httpx.Response(200, text=""))
    # Later SP backfill for 2025-09-02 superseding NRT across both shards globally
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_SP/-90.0,-90.0,0.0,90.0/1/2025-09-02"
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight,type\n"
                f"{s_cerrado.center_lat},{s_cerrado.center_lon},348.0,0.4,0.4,2025-09-02,1300,N,VIIRS,h,2.0,295.0,20.0,D,0\n"
            ),
        )
    )
    respx.get(
        "https://firms.test/api/area/csv/key-secret/VIIRS_SNPP_SP/0.0,-90.0,90.0,90.0/1/2025-09-02"
    ).mock(
        return_value=httpx.Response(
            200,
            text=(
                "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight,type\n"
                f"{s_europe.center_lat},{s_europe.center_lon},360.0,0.4,0.4,2025-09-02,1100,N,VIIRS,h,2.0,300.0,45.0,D,0\n"
            ),
        )
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(
            raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
        ) as http_client,
        AsyncDispatcher(
            checkpoints, logger, metrics, max_concurrency=4, max_workers=2
        ) as dispatcher,
    ):
        global_firms = FirmsGlobalExtractor(
            http_client, blob_store, "key-secret", base_url="https://firms.test"
        )
        watermarks = WatermarkService(checkpoints, global_firms, sp_safety_lag_days=0)
        planner = PartitionPlanner(_StubTileResolver())
        global_planner = GlobalShardPlanner(registry)

        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=shards,
            sensors=sensors,
            global_extractors={SourceAPI.FIRMS: global_firms},
            global_planner=global_planner,
        )
        silver_uc = SilverCleaningUseCase(
            bronze_repo=bronze_repo,
            silver_repo=silver_repo,
            quarantine_sink=quarantine,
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
        gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo, grid_resolution=6)
        gold_harm = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
            clustering_strategy=STDBSCANEventStrategy(),
            h3_resolution=6,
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

        # 1. PipelineRunner with global_fanout=True ingests 2025-09-02 across both shards
        report = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 2),
                end_date=date(2025, 9, 2),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                global_fanout=True,
                run_id="run-fanout-1",
            )
        )
        assert report.errors == ()
        assert report.bronze.total_rows_written == 2
        for sid in (s_cerrado.shard_id, s_europe.shard_id):
            leaf = (
                lakehouse_dirs["bronze"]
                / "bronze_firms_hotspots"
                / format_hive_relpath(("shard_id", "year", "month"), (sid, 2025, 9))
            )
            assert any(leaf.glob("*.parquet"))

        # 2. Incremental Day 3 preserves Day 2 rows in Cerrado partition
        summary_d3 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                start_date=date(2025, 9, 3),
                end_date=date(2025, 9, 3),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                global_fanout=True,
                run_id="run-fanout-d3",
            )
        )
        assert summary_d3.errors == ()
        cerrado_rows = bronze_repo.scan(
            "bronze_firms_hotspots",
            filters=pl.col("shard_id") == s_cerrado.shard_id,
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        ).collect()
        assert sorted(cerrado_rows["acq_date"].to_list()) == ["2025-09-02", "2025-09-03"]

        # 3. ReconcileSPRequest(global_fanout=True) supersedes Day 2 NRT with SP across both shards
        respx.get("https://firms.test/api/data_availability/csv/key-secret/all").mock(
            return_value=httpx.Response(
                200,
                text="data_id,min_date,max_date\nVIIRS_SNPP_SP,2020-01-01,2025-09-02\n",
            )
        )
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
        # Seed initial finalized watermark at 2025-09-01 so 2025-09-02 triggers backfill
        checkpoints.upsert_watermark(
            _wm_for(SensorFamily.VIIRS, s_cerrado.shard_id, date(2025, 9, 1))
        )
        checkpoints.upsert_watermark(
            _wm_for(SensorFamily.VIIRS, s_europe.shard_id, date(2025, 9, 1))
        )
        rec_summary = await reconciler.reconcile(
            ReconcileSPRequest(global_fanout=True, run_id="rec-global-1")
        )
        assert rec_summary.errors == ()

        final_cerrado = (
            bronze_repo.scan(
                "bronze_firms_hotspots",
                filters=pl.col("shard_id") == s_cerrado.shard_id,
                expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            )
            .sort("acq_date")
            .collect()
        )
        assert final_cerrado["acq_date"].to_list() == ["2025-09-02", "2025-09-03"]
        assert final_cerrado["processing_tier"].to_list() == ["SP", "NRT"]
        assert float(final_cerrado["frp"][0]) == pytest.approx(20.0)


def _wm_for(fam: SensorFamily, shard_id: str, sp_date: date):  # type: ignore[no-untyped-def]
    from pyrosync.domain.models.entities import PartitionWatermark

    return PartitionWatermark(
        sensor_family=fam,
        shard_id=shard_id,
        sp_finalized_watermark=sp_date,
        nrt_watermark=date(2025, 9, 3),
        last_availability_max_sp=sp_date,
        updated_at_utc=datetime.now(UTC),
    )
