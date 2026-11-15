"""TDD contract tests for GlobalShardPlanner, DI container wiring, and product dispatch."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import h3
import httpx
import numpy as np
import polars as pl
import pytest
import rasterio
import respx
from pydantic import SecretStr
from rasterio.transform import from_origin

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.global_shard_planner import GlobalShardPlanner
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import IngestRequest
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
)
from pyrosync.domain.models.entities import (
    AoiPresetSpec,
    GlobalWorkUnit,
    SensorEpoch,
    SensorSpec,
    SpatialShardSpec,
)
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import GeoSpan, IngestionAudit
from pyrosync.domain.policies.global_sharding import CONTINENTAL_BBOXES
from pyrosync.domain.ports.decoders import SpatialTileResolverPort
from pyrosync.domain.ports.extractors import DataAvailabilityPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.modis_mask_decoder import ModisMaskDecoder
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    R_EARTH_M,
    SinusoidalH3LutStore,
    sinusoidal_tile_bounds_m,
)
from pyrosync.infrastructure.extractors.appeears_extractor import AppeearsExtractor
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import CmrGlobalMaskExtractor
from pyrosync.infrastructure.extractors.copernicus_dem_s3_extractor import (
    CopernicusDemS3Extractor,
    _parse_unit_tiles,
)
from pyrosync.infrastructure.extractors.firms_global_extractor import FirmsGlobalExtractor
from pyrosync.infrastructure.extractors.global_land_stac_extractor import GlobalLandStacExtractor
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import PowerS3ZarrExtractor
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
)
from pyrosync.infrastructure.transformers.silver_masks_transformer import SilverMasksTransformer


class _StubRegistry(ShardRegistryPort):
    def __init__(self, shards: Sequence[SpatialShardSpec]) -> None:
        self._shards = tuple(shards)
        self._by_id = {s.shard_id: s for s in self._shards}

    def all_land_shards(self) -> tuple[SpatialShardSpec, ...]:
        return self._shards

    def get_shard(self, shard_id: str) -> SpatialShardSpec:
        return self._by_id[shard_id]

    def shards_for_bbox(self, span: GeoSpan) -> tuple[SpatialShardSpec, ...]:
        out: list[SpatialShardSpec] = []
        for s in self._shards:
            for box in span.split_antimeridian():
                s_box = s.primary_bbox
                if not (
                    s_box.east < box.west
                    or s_box.west > box.east
                    or s_box.north < box.south
                    or s_box.south > box.north
                ):
                    out.append(s)
                    break
        return tuple(out)

    def shards_for_preset(self, preset: AoiPresetSpec) -> tuple[SpatialShardSpec, ...]:
        return self.shards_for_bbox(
            GeoSpan(preset.bbox.west, preset.bbox.south, preset.bbox.east, preset.bbox.north)
        )

    def shards_with_halo(self, shard_ids: Sequence[str], k: int = 1) -> tuple[str, ...]:
        return tuple(sorted(set(shard_ids)))

    def tiles_for_shards(self, shard_ids: Sequence[str]) -> tuple[str, ...]:
        tiles: set[str] = set()
        for sid in shard_ids:
            tiles.update(self._by_id[sid].intersecting_tile_ids)
        return tuple(sorted(tiles))

    def shards_for_tile(self, tile_id: str) -> tuple[str, ...]:
        return tuple(sorted(s.shard_id for s in self._shards if tile_id in s.intersecting_tile_ids))


def _sensors() -> list[SensorSpec]:
    ep = (SensorEpoch("10:30", False, date(2000, 1, 1)),)
    return [
        SensorSpec(
            sensor_code="MODIS_TERRA",
            sensor_family=SensorFamily.MODIS,
            instrument="MODIS",
            satellite="Terra",
            firms_sp_source="MODIS_SP",
            firms_nrt_source="MODIS_NRT",
            ornl_product="MOD14A1",
            composite_days=8,
            nadir_res_m=1000,
            nadir_area_km2=1.0,
            orbital_altitude_km=705.0,
            mir_band_name="B21",
            tir_band_name="B31",
            epochs=ep,
        ),
        SensorSpec(
            sensor_code="VIIRS_SNPP",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="Suomi-NPP",
            firms_sp_source="VIIRS_SNPP_SP",
            firms_nrt_source="VIIRS_SNPP_NRT",
            cmr_gridded_short_name="VNP14A1",
            cmr_swath_short_name="VNP14IMG",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=ep,
        ),
    ]


def _make_cerrado_shard() -> SpatialShardSpec:
    sid = h3.latlng_to_cell(-9.0, -45.5, 1)
    return SpatialShardSpec(
        shard_id=sid,
        shard_resolution=1,
        center_lat=-9.0,
        center_lon=-45.5,
        span=GeoSpan(west=-48.0, south=-12.0, east=-43.0, north=-6.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v09", "h13v10"),
        is_land_bearing=True,
        is_polar_ice=False,
    )


def test_global_shard_planner_emits_uniform_tile_contracts_across_modes() -> None:
    cerrado = _make_cerrado_shard()
    registry = _StubRegistry([cerrado])

    # 1. Default modes: land_source="mpc_cog" (tiles) + mod44b_source="appeears_annual" (SA)
    planner_default = GlobalShardPlanner(
        registry,
        land_source="mpc_cog",
        mod44b_source="appeears_annual",
        dem_batch_size=36,
    )
    plan_default = planner_default.build_plan(
        target_shards=(cerrado.shard_id,),
        sensors=_sensors(),
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 2),
        sp_cutoffs_by_family={
            SensorFamily.MODIS: date(2025, 9, 15),
            SensorFamily.VIIRS: date(2025, 9, 15),
        },
        include_static=True,
        today=date(2025, 9, 10),
    )

    appeears_units = [u for u in plan_default.units if u.source_api == SourceAPI.APPEEARS]
    dem_units = [u for u in appeears_units if u.product == "COPERNICUS_DEM_90M"]
    assert dem_units, "Expected COPERNICUS_DEM_90M units (never NASADEM_HGT.001)"
    assert not any(u.product == "NASADEM_HGT.001" for u in appeears_units)
    for du in dem_units:
        coords = _parse_unit_tiles(du.tile_id)
        assert coords, "DEM unit tile_id must parse cleanly via _parse_unit_tiles"
        assert (-12, -48) in coords or all(
            -12 <= lat <= -7 and -48 <= lon <= -44 for lat, lon in coords
        )

    lc_units = [u for u in appeears_units if u.product == "MCD12Q1.061"]
    vi_units = [u for u in appeears_units if u.product == "MOD13Q1.061"]
    m44b_units = [u for u in appeears_units if u.product == "MOD44B.061"]
    assert {u.tile_id for u in lc_units} == {"h13v09", "h13v10"}
    assert {u.tile_id for u in vi_units} == {"h13v09", "h13v10"}
    assert {u.tile_id for u in m44b_units} == {"SA"}

    # 2. Alternate modes: land_source="appeears" (SA) + mod44b_source="cmr_hdf4" (tiles)
    planner_alt = GlobalShardPlanner(
        registry,
        land_source="appeears",
        mod44b_source="cmr_hdf4",
    )
    plan_alt = planner_alt.build_plan(
        target_shards=(cerrado.shard_id,),
        sensors=_sensors(),
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 2),
        sp_cutoffs_by_family={
            SensorFamily.MODIS: date(2025, 9, 15),
            SensorFamily.VIIRS: date(2025, 9, 15),
        },
        include_static=True,
        today=date(2025, 9, 10),
    )
    alt_appeears = [u for u in plan_alt.units if u.source_api == SourceAPI.APPEEARS]
    assert {u.tile_id for u in alt_appeears if u.product == "MCD12Q1.061"} == {"SA"}
    assert {u.tile_id for u in alt_appeears if u.product == "MOD13Q1.061"} == {"SA"}
    assert {u.tile_id for u in alt_appeears if u.product == "MOD44B.061"} == {"h13v09", "h13v10"}


@pytest.mark.asyncio
async def test_container_wires_global_planner_land_registry_and_product_dispatch(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    config_dir = repo_root / "configs"
    container = build_container(
        settings=PyroSyncSettings(
            data_dir=tmp_path / "lake_di",
            config_dir=config_dir,
            firms_map_key=SecretStr("key-di-test"),
        ),
        require_credentials=False,
    )
    async with container:
        assert container.bronze_ingestion._global_planner is not None
        assert len(container.shard_registry.all_land_shards()) > 100

        # Pick real land shard overlapping Cerrado
        sa_shards = container.shard_registry.shards_for_bbox(
            GeoSpan(west=-48.5, south=-12.0, east=-42.5, north=-5.5)
        )
        assert sa_shards
        target_sid = sa_shards[0].shard_id

        plan = container.global_planner.build_plan(
            target_shards=(target_sid,),
            sensors=container.sensors,
            start_date=date(2025, 9, 2),
            end_date=date(2025, 9, 2),
            sp_cutoffs_by_family={
                SensorFamily.MODIS: date(2025, 9, 15),
                SensorFamily.VIIRS: date(2025, 9, 15),
            },
            include_static=True,
            today=date(2025, 9, 10),
        )
        expected_types: dict[tuple[SourceAPI, str], type[Any]] = {
            (SourceAPI.FIRMS, "MODIS_SP"): FirmsGlobalExtractor,
            (SourceAPI.FIRMS, "VIIRS_SNPP_SP"): FirmsGlobalExtractor,
            (SourceAPI.POWER, "POWER_MERRA2"): PowerS3ZarrExtractor,
            (SourceAPI.ORNL_MODIS, "MOD14A1"): CmrGlobalMaskExtractor,
            (SourceAPI.CMR_LPDAAC, "VNP14A1"): CmrGlobalMaskExtractor,
            (SourceAPI.APPEEARS, "COPERNICUS_DEM_90M"): CopernicusDemS3Extractor,
            (SourceAPI.APPEEARS, "MCD12Q1.061"): GlobalLandStacExtractor,
            (SourceAPI.APPEEARS, "MOD13Q1.061"): GlobalLandStacExtractor,
            (SourceAPI.APPEEARS, "MOD44B.061"): AppeearsExtractor,
        }
        for unit in plan.units:
            resolved = container.extractor_factory.create_global_for_product(
                unit.source_api, unit.product
            )
            key = (unit.source_api, unit.product)
            if key in expected_types:
                assert isinstance(resolved, expected_types[key])
            if unit.product == "COPERNICUS_DEM_90M":
                assert _parse_unit_tiles(unit.tile_id)
            elif unit.product == "MOD44B.061":
                assert unit.tile_id in CONTINENTAL_BBOXES

        # Execute live DI global fanout via container.bronze_ingestion (FIRMS only) with respx mock
        target_shard = container.shard_registry.get_shard(target_sid)
        with respx.mock(assert_all_called=False) as router:
            router.get(
                url__regex=r"https://firms(\.modaps\.eosdis)?\.nasa\.gov/api/data_availability/csv/.*"
            ).mock(
                return_value=httpx.Response(
                    200,
                    text="data_id,min_date,max_date\nVIIRS_SNPP_SP,2020-01-01,2025-09-15\nMODIS_SP,2020-01-01,2025-09-15\n",
                )
            )
            router.get(
                url__regex=r"https://firms(\.modaps\.eosdis)?\.nasa\.gov/api/area/csv/.*/VIIRS_.*"
            ).mock(
                return_value=httpx.Response(
                    200,
                    text=(
                        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight,type\n"
                        f"{target_shard.center_lat},{target_shard.center_lon},350.0,0.4,0.4,2025-09-02,1300,N,VIIRS,h,2.0,295.0,25.0,D,0\n"
                    ),
                )
            )
            router.get(
                url__regex=r"https://firms(\.modaps\.eosdis)?\.nasa\.gov/api/area/csv/.*"
            ).mock(return_value=httpx.Response(200, text=""))
            summary = await container.bronze_ingestion.execute_global_fanout(
                IngestRequest(
                    shard_ids=(target_sid,),
                    start_date=date(2025, 9, 2),
                    end_date=date(2025, 9, 2),
                    source_apis=(SourceAPI.FIRMS,),
                    include_static=False,
                    run_id="run-di-fanout",
                ),
                today=date(2025, 9, 10),
            )
            assert summary.errors == ()
            assert summary.units_succeeded > 0
            assert summary.total_rows_written > 0


class _StubTileResolver(SpatialTileResolverPort):
    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        return ()


class _StubAvailability(DataAvailabilityPort):
    def __init__(self, cutoff: date) -> None:
        self._cutoff = cutoff

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return {"VIIRS_SNPP_SP": self._cutoff, "MODIS_SP": self._cutoff}


def _make_audit(product: str, tier: ProcessingTier, part_key: str) -> IngestionAudit:
    return IngestionAudit(
        ingestion_id=f"ing-{uuid4().hex[:8]}",
        ingested_at_utc=datetime.now(UTC),
        source_api=SourceAPI.APPEEARS,
        source_endpoint=f"/test/{product}",
        source_product=product,
        processing_tier=tier,
        partition_key=part_key,
        payload_checksum_sha256="a" * 64,
        raw_blob_uri=None,
    )


def _land_row_lf(
    shard_id: str,
    cell_sk: int,
    year: int,
    obs_date: date,
    product_id: str,
    layer_name: str,
    val: float,
) -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "shard_id": [shard_id],
            "year": pl.Series([year], dtype=pl.Int16),
            "lc_source_year": pl.Series([year], dtype=pl.Int16),
            "h3_cell_sk": pl.Series([cell_sk], dtype=pl.UInt64),
            "h3_index": [h3.int_to_str(cell_sk)],
            "obs_date": pl.Series([obs_date], dtype=pl.Date),
            "product_id": [product_id],
            "layer_name": [layer_name],
            "value_raw": pl.Series([val], dtype=pl.Float32),
            "slope_deg_raw": pl.Series(
                [5.0 if layer_name == "COP30_DEM" else None], dtype=pl.Float32
            ),
            "aspect_deg_raw": pl.Series(
                [90.0 if layer_name == "COP30_DEM" else None], dtype=pl.Float32
            ),
            "ingestion_id": [f"ing-{layer_name}-{cell_sk}"],
            "ingested_at_utc": pl.Series([datetime.now(UTC)], dtype=pl.Datetime("us", "UTC")),
            "source_api": ["appeears"],
            "source_endpoint": [f"/{product_id}"],
            "source_product": [product_id],
            "processing_tier": ["STATIC"],
            "partition_key": [f"shard_id={shard_id}/year={year}"],
            "payload_checksum_sha256": ["b" * 64],
            "raw_blob_uri": pl.Series([None], dtype=pl.Utf8),
        }
    ).lazy()


@pytest.mark.asyncio
async def test_global_fanout_product_dispatch_and_static_sibling_retry_preservation(
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado = _make_cerrado_shard()
    registry = _StubRegistry([cerrado])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    cell_dem = h3.str_to_int(h3.latlng_to_cell(-9.0, -45.5, 6))
    cell_lc_h13v09 = h3.str_to_int(h3.latlng_to_cell(-9.1, -45.6, 6))
    cell_lc_h13v10 = h3.str_to_int(h3.latlng_to_cell(-10.5, -45.6, 6))

    fail_h13v10 = True

    class _DemExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.APPEEARS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            audit = _make_audit("COPERNICUS_DEM_90M", ProcessingTier.STATIC, "dem")
            return _land_row_lf(
                cerrado.shard_id,
                cell_dem,
                2000,
                date(2000, 2, 11),
                "COPERNICUS_DEM_90M",
                "COP30_DEM",
                500.0,
            ), audit

    class _LandExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.APPEEARS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            if unit.product == "MCD12Q1.061" and unit.tile_id == "h13v10" and fail_h13v10:
                raise RuntimeError("transient STAC timeout for h13v10")
            csk = cell_lc_h13v09 if unit.tile_id == "h13v09" else cell_lc_h13v10
            lyr = "LC_Type1" if unit.product == "MCD12Q1.061" else "_250m_16_days_NDVI"
            val = 4.0 if unit.product == "MCD12Q1.061" else 0.72
            return _land_row_lf(
                cerrado.shard_id,
                csk,
                unit.window.start.year,
                date(unit.window.start.year, 1, 1),
                unit.product,
                lyr,
                val,
            ), _make_audit(unit.product, ProcessingTier.STATIC, f"land/{unit.tile_id}")

    class _Mod44bExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.APPEEARS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            cell_tc = h3.str_to_int(h3.latlng_to_cell(-9.3, -45.7, 6))
            return _land_row_lf(
                cerrado.shard_id,
                cell_tc,
                unit.window.start.year,
                date(unit.window.start.year, 3, 6),
                "MOD44B.061",
                "Percent_Tree_Cover",
                48.0,
            ), _make_audit("MOD44B.061", ProcessingTier.STATIC, "m44b")

    planner = GlobalShardPlanner(
        registry, land_source="mpc_cog", mod44b_source="appeears_annual", dem_batch_size=64
    )
    async with AsyncDispatcher(
        checkpoints, logger, metrics, max_concurrency=4, max_workers=2
    ) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=PartitionPlanner(_StubTileResolver()),
            watermark_service=WatermarkService(checkpoints, _StubAvailability(date(2025, 9, 15))),
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[cerrado],
            sensors=_sensors(),
            global_extractors={SourceAPI.APPEEARS: _LandExtractor()},
            global_extractors_by_product={
                (SourceAPI.APPEEARS, "COPERNICUS_DEM_90M"): _DemExtractor(),
                (SourceAPI.APPEEARS, "MOD44B.061"): _Mod44bExtractor(),
            },
            global_planner=planner,
        )

        # Run 1: partial failure on MCD12Q1 h13v10 while h13v09 + DEM + NDVI + MOD44B succeed
        res1 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 1, 1),
                end_date=date(2025, 1, 1),
                source_apis=(SourceAPI.APPEEARS,),
                include_static=True,
                run_id="run-static-1",
            ),
            fail_fast=False,
        )
        assert res1.units_failed == 1
        dem_commits = [c for c in res1.commits if "year=2000" in c.partition_key]
        assert dem_commits and all(c.is_sp_finalized for c in dem_commits)

        # Run 2: retry failed h13v10 only -> MUST preserve completed h13v09, NDVI, and MOD44B!
        fail_h13v10 = False
        res2 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 1, 1),
                end_date=date(2025, 1, 1),
                source_apis=(SourceAPI.APPEEARS,),
                include_static=True,
                run_id="run-static-2",
            ),
            fail_fast=False,
        )
        assert res2.errors == ()

        yr2025 = bronze_repo.scan(
            "bronze_appeears_rasters",
            filters=(pl.col("shard_id") == cerrado.shard_id) & (pl.col("year") == 2025),
            expected_arrow_schema=BRONZE_APPEEARS_ARROW_SCHEMA,
        ).collect()
        cells_by_prod = yr2025.group_by("product_id").agg(pl.col("h3_cell_sk").sort())
        got = {r["product_id"]: set(r["h3_cell_sk"]) for r in cells_by_prod.iter_rows(named=True)}
        assert got["MCD12Q1.061"] == {cell_lc_h13v09, cell_lc_h13v10}
        assert "MOD44B.061" in got
        assert "MOD13Q1.061" in got


def _compact_mask_row(
    shard_id: str,
    tile_id: str,
    cell_sk: int,
    obs_date: date,
    product: str,
    sensor_code: str,
    *,
    clear_px: int,
    fire_px: int,
    processing_tier: str = "SP",
    ingested_at: datetime | None = None,
) -> pl.LazyFrame:
    total = clear_px + fire_px
    return pl.DataFrame(
        {
            "shard_id": [shard_id],
            "year": pl.Series([obs_date.year], dtype=pl.Int16),
            "month": pl.Series([obs_date.month], dtype=pl.Int8),
            "obs_date": pl.Series([obs_date], dtype=pl.Date),
            "tile_id": [tile_id],
            "h3_cell_sk": pl.Series([cell_sk], dtype=pl.UInt64),
            "sensor_code": [sensor_code],
            "clear_land_px": pl.Series([clear_px], dtype=pl.UInt32),
            "fire_px": pl.Series([fire_px], dtype=pl.UInt32),
            "cloud_px": pl.Series([0], dtype=pl.UInt32),
            "bowtie_px": pl.Series([0], dtype=pl.UInt32),
            "glint_px": pl.Series([0], dtype=pl.UInt32),
            "water_px": pl.Series([0], dtype=pl.UInt32),
            "unprocessed_px": pl.Series([0], dtype=pl.UInt32),
            "total_px": pl.Series([total], dtype=pl.UInt32),
            "qa_valid_px": pl.Series([total], dtype=pl.UInt32),
            "max_fire_mask_code": pl.Series([8 if fire_px else 5], dtype=pl.Int8),
            "max_frp_raw": pl.Series([15.0 if fire_px else None], dtype=pl.Float32),
            "ingestion_id": [f"ing-{tile_id}-{obs_date:%Y%m%d}"],
            "ingested_at_utc": pl.Series(
                [ingested_at or datetime.now(UTC)], dtype=pl.Datetime("us", "UTC")
            ),
            "source_api": ["ornl_modis"],
            "source_endpoint": [f"/{product}"],
            "source_product": [product],
            "processing_tier": [processing_tier],
            "partition_key": [f"shard_id={shard_id}/year={obs_date.year}/month={obs_date.month}"],
            "payload_checksum_sha256": ["c" * 64],
            "raw_blob_uri": pl.Series([None], dtype=pl.Utf8),
        }
    ).lazy()


@pytest.mark.asyncio
async def test_global_fanout_sibling_tile_preservation_and_8day_overlap_dedup(
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado = _make_cerrado_shard()
    registry = _StubRegistry([cerrado])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    cell_a = h3.str_to_int(h3.latlng_to_cell(-9.0, -45.5, 6))
    fail_h13v10 = True

    class _MaskTestExtractor(GlobalBatchExtractorPort):
        def __init__(self, api: SourceAPI) -> None:
            self._api = api

        @property
        def source_api(self) -> SourceAPI:
            return self._api

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            if unit.tile_id == "h13v10" and fail_h13v10:
                raise RuntimeError("transient download failure for h13v10")
            # 8-day MODIS composite spanning Sept 30 .. Oct 1 (crosses month boundary into month=10)
            lf_sep = _compact_mask_row(
                cerrado.shard_id,
                str(unit.tile_id),
                cell_a,
                date(2025, 9, 30),
                unit.product,
                "MODIS_TERRA",
                clear_px=6 if unit.tile_id == "h13v10" else 4,
                fire_px=1,
            )
            lf_oct = _compact_mask_row(
                cerrado.shard_id,
                str(unit.tile_id),
                cell_a,
                date(2025, 10, 1),
                unit.product,
                "MODIS_TERRA",
                clear_px=6 if unit.tile_id == "h13v10" else 4,
                fire_px=1,
            )
            return pl.concat([lf_sep, lf_oct], how="vertical"), _make_audit(
                unit.product, ProcessingTier.SP, f"mask/{unit.tile_id}"
            )

    planner = GlobalShardPlanner(registry)
    modis_only = [s for s in _sensors() if s.ornl_product == "MOD14A1"]
    async with AsyncDispatcher(
        checkpoints, logger, metrics, max_concurrency=4, max_workers=2
    ) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=PartitionPlanner(_StubTileResolver()),
            watermark_service=WatermarkService(checkpoints, _StubAvailability(date(2025, 10, 15))),
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[cerrado],
            sensors=modis_only,
            global_extractors={SourceAPI.ORNL_MODIS: _MaskTestExtractor(SourceAPI.ORNL_MODIS)},
            global_planner=planner,
        )

        # Run 1: h13v09 succeeds while h13v10 fails
        r1 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 30),
                source_apis=(SourceAPI.ORNL_MODIS,),
                include_static=False,
                run_id="mask-run-1",
            )
        )
        assert r1.units_failed == 1

        # Run 2: retry h13v10 -> completed sibling h13v09 MUST survive in BOTH month=9 & month=10!
        fail_h13v10 = False
        r2 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 30),
                source_apis=(SourceAPI.ORNL_MODIS,),
                include_static=False,
                run_id="mask-run-2",
            )
        )
        assert r2.errors == ()

        # Run 3: force re-run Sept (8-day boundary spilling into Oct 1) -> zero duplicate rows!
        r3 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 30),
                source_apis=(SourceAPI.ORNL_MODIS,),
                include_static=False,
                force_reingest_sp=True,
                run_id="mask-run-3",
            )
        )
        assert r3.errors == ()

        oct_df = bronze_repo.scan(
            "bronze_compact_mask_cells",
            filters=(pl.col("shard_id") == cerrado.shard_id) & (pl.col("month") == 10),
            expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
        ).collect()
        assert sorted(oct_df["tile_id"].to_list()) == ["h13v09", "h13v10"]

        # Verify SilverMasksTransformer deduplicates identical (tile_id, obs_date, h3_cell_sk) rows
        # while still summing distinct sibling tiles sharing a cell (6+1=7 + 4+1=5 => total_px=12)
        t_old = datetime(2025, 10, 2, 0, 0, tzinfo=UTC)
        t_new = datetime(2025, 10, 2, 1, 0, tzinfo=UTC)
        dup_row = _compact_mask_row(
            cerrado.shard_id,
            "h13v10",
            cell_a,
            date(2025, 10, 1),
            "MOD14A1",
            "MODIS_TERRA",
            clear_px=99,
            fire_px=1,
            ingested_at=t_old,
        )
        silver_lf, q_lf = SilverMasksTransformer(h3_res=6).transform(
            pl.concat(
                [
                    dup_row,
                    oct_df.with_columns(
                        pl.lit(t_new).cast(pl.Datetime("us", "UTC")).alias("ingested_at_utc")
                    ).lazy(),
                ],
                how="vertical",
            ),
            "silver-dedup",
        )
        assert q_lf.collect().is_empty()
        silver_df = silver_lf.collect()
        assert silver_df.height == 1
        assert int(silver_df["clear_land_px"][0]) == 10  # 6 (h13v10) + 4 (h13v09), NOT 99+6+4
        assert int(silver_df["fire_px"][0]) == 2
        assert int(silver_df["total_px"][0]) == 12


@pytest.mark.asyncio
async def test_global_fanout_sets_is_sp_finalized_per_cutoff_and_tier(
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado = _make_cerrado_shard()
    registry = _StubRegistry([cerrado])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    class _FirmsTierExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.FIRMS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            row = pl.DataFrame(
                {
                    "shard_id": [cerrado.shard_id],
                    "year": pl.Series([unit.window.start.year], dtype=pl.Int16),
                    "month": pl.Series([unit.window.start.month], dtype=pl.Int8),
                    "latitude": [cerrado.center_lat],
                    "longitude": [cerrado.center_lon],
                    "bright_mir_raw_k": pl.Series([340.0], dtype=pl.Float32),
                    "bright_tir_raw_k": pl.Series([295.0], dtype=pl.Float32),
                    "scan": pl.Series([0.4], dtype=pl.Float32),
                    "track": pl.Series([0.4], dtype=pl.Float32),
                    "acq_date": [unit.window.start.isoformat()],
                    "acq_time": ["1300"],
                    "satellite": ["N"],
                    "instrument": ["VIIRS"],
                    "confidence_raw": ["h"],
                    "version": ["2.0"],
                    "frp": pl.Series([22.0], dtype=pl.Float32),
                    "daynight": ["D"],
                    "type_raw": pl.Series([0], dtype=pl.Int8),
                    "ingestion_id": [f"ing-{unit.unit_id}"],
                    "ingested_at_utc": pl.Series(
                        [datetime.now(UTC)], dtype=pl.Datetime("us", "UTC")
                    ),
                    "source_api": ["firms"],
                    "source_endpoint": ["/firms"],
                    "source_product": [unit.product],
                    "processing_tier": [unit.tier.value],
                    "partition_key": [
                        f"shard_id={cerrado.shard_id}/year={unit.window.start.year}/month={unit.window.start.month}"
                    ],
                    "payload_checksum_sha256": ["d" * 64],
                    "raw_blob_uri": pl.Series([None], dtype=pl.Utf8),
                }
            )
            return row.lazy(), _make_audit(unit.product, unit.tier, "firms")

    viirs_only = [s for s in _sensors() if s.sensor_family == SensorFamily.VIIRS]
    planner = GlobalShardPlanner(registry, firms_band_days=5)
    async with AsyncDispatcher(
        checkpoints, logger, metrics, max_concurrency=4, max_workers=2
    ) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=PartitionPlanner(_StubTileResolver()),
            watermark_service=WatermarkService(
                checkpoints, _StubAvailability(date(2025, 9, 15)), sp_safety_lag_days=0
            ),
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[cerrado],
            sensors=viirs_only,
            global_extractors={SourceAPI.FIRMS: _FirmsTierExtractor()},
            global_planner=planner,
        )
        # Aug 2025 full SP month (<= cutoff 2025-09-15) -> True; Sept (1..20, NRT) -> False
        summary = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 8, 1),
                end_date=date(2025, 9, 20),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-sp-fin",
            ),
            today=date(2025, 9, 20),
        )
        assert summary.errors == ()
        by_part = {c.partition_key: c.is_sp_finalized for c in summary.commits}
        assert by_part[f"shard_id={cerrado.shard_id}/year=2025/month=8"] is True
        assert by_part[f"shard_id={cerrado.shard_id}/year=2025/month=9"] is False


@pytest.mark.asyncio
async def test_firms_meridian_straddling_partial_band_retry_preserves_sibling_band(
    lakehouse_dirs: dict[str, Path],
) -> None:
    meridian_sid = h3.latlng_to_cell(30.0, -90.0, 1)
    meridian_shard = SpatialShardSpec(
        shard_id=meridian_sid,
        shard_resolution=1,
        center_lat=30.0,
        center_lon=-90.0,
        span=GeoSpan(west=-92.5, south=27.5, east=-87.5, north=32.5),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h09v06",),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    registry = _StubRegistry([meridian_shard])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    fail_east_band = True

    def _firms_row(lon: float, acq_date: str, unit: GlobalWorkUnit) -> pl.LazyFrame:
        return pl.DataFrame(
            {
                "shard_id": [meridian_sid],
                "year": pl.Series([int(acq_date[:4])], dtype=pl.Int16),
                "month": pl.Series([int(acq_date[5:7])], dtype=pl.Int8),
                "latitude": [30.0],
                "longitude": [lon],
                "bright_mir_raw_k": pl.Series([340.0], dtype=pl.Float32),
                "bright_tir_raw_k": pl.Series([295.0], dtype=pl.Float32),
                "scan": pl.Series([0.4], dtype=pl.Float32),
                "track": pl.Series([0.4], dtype=pl.Float32),
                "acq_date": [acq_date],
                "acq_time": ["1300"],
                "satellite": ["N"],
                "instrument": ["VIIRS"],
                "confidence_raw": ["h"],
                "version": ["2.0"],
                "frp": pl.Series([20.0], dtype=pl.Float32),
                "daynight": ["D"],
                "type_raw": pl.Series([0], dtype=pl.Int8),
                "ingestion_id": [f"ing-{unit.unit_id}-{lon}"],
                "ingested_at_utc": pl.Series([datetime.now(UTC)], dtype=pl.Datetime("us", "UTC")),
                "source_api": ["firms"],
                "source_endpoint": ["/firms"],
                "source_product": [unit.product],
                "processing_tier": [unit.tier.value],
                "partition_key": [
                    f"shard_id={meridian_sid}/year={acq_date[:4]}/month={int(acq_date[5:7])}"
                ],
                "payload_checksum_sha256": ["e" * 64],
                "raw_blob_uri": pl.Series([None], dtype=pl.Utf8),
            }
        ).lazy()

    class _BandFirmsExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.FIRMS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            acq = unit.window.start.isoformat()
            if unit.tile_id == "band_w090_e000":
                if fail_east_band:
                    raise RuntimeError("transient outage on band_w090_e000")
                return _firms_row(-88.5, acq, unit), _make_audit(
                    unit.product, unit.tier, f"firms/{unit.tile_id}"
                )
            if unit.tile_id == "band_w180_w090":
                return _firms_row(-91.5, acq, unit), _make_audit(
                    unit.product, unit.tier, f"firms/{unit.tile_id}"
                )
            # global_24h spans across -90.0 unscoped
            both = pl.concat(
                [
                    _firms_row(-91.5, acq, unit),
                    _firms_row(-88.5, acq, unit),
                ],
                how="vertical",
            )
            return both, _make_audit(unit.product, unit.tier, f"firms/{unit.tile_id}")

    viirs_only = [s for s in _sensors() if s.sensor_family == SensorFamily.VIIRS]
    planner = GlobalShardPlanner(registry, firms_band_days=5)
    async with AsyncDispatcher(
        checkpoints, logger, metrics, max_concurrency=4, max_workers=2
    ) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=PartitionPlanner(_StubTileResolver()),
            watermark_service=WatermarkService(
                checkpoints, _StubAvailability(date(2025, 9, 10)), sp_safety_lag_days=0
            ),
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[meridian_shard],
            sensors=viirs_only,
            global_extractors={SourceAPI.FIRMS: _BandFirmsExtractor()},
            global_planner=planner,
        )
        # Run 1: band_w180_w090 succeeds (-91.5) while band_w090_e000 fails
        r1 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(meridian_sid,),
                start_date=date(2025, 9, 2),
                end_date=date(2025, 9, 2),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-meridian-1",
            ),
            today=date(2025, 9, 20),
            fail_fast=False,
        )
        assert r1.units_failed == 1

        # Run 2: retry band_w090_e000 (-88.5) -> sibling band hotspot (-91.5) MUST survive
        fail_east_band = False
        r2 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(meridian_sid,),
                start_date=date(2025, 9, 2),
                end_date=date(2025, 9, 2),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-meridian-2",
            ),
            today=date(2025, 9, 20),
            fail_fast=False,
        )
        assert r2.errors == ()

        # Run 3: NRT global_24h stays unscoped across longitudes (-91.5 & -88.5 on 2025-09-19)
        r3 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(meridian_sid,),
                start_date=date(2025, 9, 19),
                end_date=date(2025, 9, 20),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-meridian-nrt",
            ),
            today=date(2025, 9, 20),
        )
        assert r3.errors == ()

        df = bronze_repo.scan(
            "bronze_firms_hotspots",
            filters=pl.col("shard_id") == meridian_sid,
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        ).collect()
        sp_lons = sorted(df.filter(pl.col("acq_date") == "2025-09-02")["longitude"].to_list())
        nrt_lons = sorted(df.filter(pl.col("acq_date") == "2025-09-19")["longitude"].to_list())
        assert sp_lons == pytest.approx([-91.5, -88.5])
        assert nrt_lons == pytest.approx([-91.5, -88.5])


@pytest.mark.asyncio
async def test_global_fanout_sept_to_oct_8day_preserves_tail_and_force_reingest_sp_keeps_sp(
    tmp_path: Path,
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado_single_tile = SpatialShardSpec(
        shard_id=h3.latlng_to_cell(-9.0, -45.5, 1),
        shard_resolution=1,
        center_lat=-9.0,
        center_lon=-45.5,
        span=GeoSpan(west=-48.0, south=-12.0, east=-43.0, north=-6.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v09",),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    registry = _StubRegistry([cerrado_single_tile])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    async def _instant(_: float) -> None:
        return None

    limiter = TokenBucketRateLimiter(capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant)
    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(13, 9)
    px = (x_max - x_min) / 24
    crs_proj4 = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={R_EARTH_M} +units=m +no_defs"
    cog_path = tmp_path / "mask_8day.tif"
    with rasterio.open(
        cog_path,
        "w",
        driver="GTiff",
        height=24,
        width=24,
        count=8,
        dtype=np.uint8,
        crs=crs_proj4,
        transform=from_origin(x_min, y_max, px, px),
    ) as dst:
        dst.write(np.full((8, 24, 24), 5, dtype=np.uint8))
    cog_bytes = cog_path.read_bytes()

    def _fake_stac(query: dict[str, Any]) -> list[dict[str, Any]]:
        dt_range = str(query.get("datetime", ""))
        items = [
            {
                "id": "MOD14A1.A2025273.h13v09.061",
                "properties": {"datetime": "2025-09-30T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/sept30.tif"}},
            },
        ]
        if "2025-10" in dt_range:
            items.append(
                {
                    "id": "MOD14A1.A2025281.h13v09.061",
                    "properties": {"datetime": "2025-10-08T00:00:00Z"},
                    "assets": {"FireMask": {"href": "https://mpc.blob.test/oct08.tif"}},
                }
            )
        return items

    modis_only = [s for s in _sensors() if s.sensor_family == SensorFamily.MODIS]
    planner = GlobalShardPlanner(registry)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://mpc.blob.test/sept30.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )
        router.get("https://mpc.blob.test/oct08.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )

        async with (
            httpx.AsyncClient() as raw_http,
            ResilientHttpClient(
                raw_http,
                rate_limiter=limiter,
                min_wait_seconds=0.01,
                sleep_fn=_instant,
            ) as http_client,
            AsyncDispatcher(
                checkpoints, logger, metrics, max_concurrency=4, max_workers=2
            ) as dispatcher,
        ):
            cmr_ext = CmrGlobalMaskExtractor(
                search_client=http_client,
                download_client=http_client,
                public_download_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=_fake_stac,
            )
            bronze_uc = BronzeIngestionUseCase(
                extractors={},
                bronze_repo=bronze_repo,
                checkpoint_store=checkpoints,
                planner=PartitionPlanner(_StubTileResolver()),
                watermark_service=WatermarkService(
                    checkpoints, _StubAvailability(date(2025, 11, 15)), sp_safety_lag_days=0
                ),
                dispatcher=dispatcher,
                logger=logger,
                metrics=metrics,
                shards=[cerrado_single_tile],
                sensors=modis_only,
                global_extractors={SourceAPI.ORNL_MODIS: cmr_ext},
                global_planner=planner,
            )

            # Run 1: September (2025-09-30 8-day composite emits Sept 30 + Oct 1..7)
            r_sep = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_single_tile.shard_id,),
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 9, 30),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    run_id="run-sep",
                )
            )
            assert r_sep.errors == ()

            # Run 2: October (ledger skips Sept 30, emits Oct 8..15 -> Oct 1..7 MUST survive!)
            r_oct = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_single_tile.shard_id,),
                    start_date=date(2025, 10, 1),
                    end_date=date(2025, 10, 31),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    run_id="run-oct",
                )
            )
            assert r_oct.errors == ()

            oct_df = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_single_tile.shard_id)
                & (pl.col("month") == 10),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            expected_oct_dates = {date(2025, 10, d) for d in range(1, 16)}
            assert expected_oct_dates.issubset(set(oct_df["obs_date"].to_list()))

            # Seed stale NRT row in Sept, then force_reingest_sp=True where tile_granules skips all
            sep_existing = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_single_tile.shard_id)
                & (pl.col("month") == 9),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            sample_cell = int(sep_existing["h3_cell_sk"][0])
            stale_nrt = _compact_mask_row(
                cerrado_single_tile.shard_id,
                "h13v09",
                sample_cell,
                date(2025, 9, 5),
                "MOD14A1",
                "MODIS_TERRA",
                clear_px=1,
                fire_px=0,
                processing_tier="NRT",
            )
            bronze_repo.write_partitioned_atomic(
                pl.concat([sep_existing.lazy(), stale_nrt], how="vertical"),
                dataset_name="bronze_compact_mask_cells",
                partition_cols=["shard_id", "year", "month"],
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
                run_id="seed-stale-nrt",
                replace_partitions=True,
                target_partitions=[(cerrado_single_tile.shard_id, 2025, 9)],
            )

            # Run 3: force_reingest_sp=True -> sweeps stale NRT while preserving existing SP rows!
            r_force = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_single_tile.shard_id,),
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 9, 30),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    force_reingest_sp=True,
                    run_id="run-force-sp",
                )
            )
            assert r_force.errors == ()

            sep_after = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_single_tile.shard_id)
                & (pl.col("month") == 9),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            assert date(2025, 9, 30) in set(sep_after["obs_date"].to_list())
            assert set(sep_after["processing_tier"].to_list()) == {"SP"}
            assert date(2025, 9, 5) not in set(sep_after["obs_date"].to_list())


def _write_test_8day_cog(path: Path) -> bytes:
    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(13, 9)
    px = (x_max - x_min) / 24
    crs_proj4 = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={R_EARTH_M} +units=m +no_defs"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=24,
        width=24,
        count=8,
        dtype=np.uint8,
        crs=crs_proj4,
        transform=from_origin(x_min, y_max, px, px),
    ) as dst:
        dst.write(np.full((8, 24, 24), 5, dtype=np.uint8))
    return path.read_bytes()


@pytest.mark.asyncio
async def test_firms_middle_chunk_skip_preserves_completed_days(
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado = _make_cerrado_shard()
    registry = _StubRegistry([cerrado])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    fail_starts: set[date] = {date(2025, 9, 1), date(2025, 9, 11)}

    class _ChunkFirmsExtractor(GlobalBatchExtractorPort):
        @property
        def source_api(self) -> SourceAPI:
            return SourceAPI.FIRMS

        async def extract_global_batch(
            self, unit: GlobalWorkUnit, run_id: str
        ) -> tuple[pl.LazyFrame, IngestionAudit]:
            if unit.window.start in fail_starts:
                raise RuntimeError(f"outage on {unit.window.start}")
            acq = date(
                unit.window.start.year,
                unit.window.start.month,
                unit.window.start.day + 1,
            ).isoformat()
            row = pl.DataFrame(
                {
                    "shard_id": [cerrado.shard_id],
                    "year": pl.Series([2025], dtype=pl.Int16),
                    "month": pl.Series([9], dtype=pl.Int8),
                    "latitude": [cerrado.center_lat],
                    "longitude": [cerrado.center_lon],
                    "bright_mir_raw_k": pl.Series([340.0], dtype=pl.Float32),
                    "bright_tir_raw_k": pl.Series([295.0], dtype=pl.Float32),
                    "scan": pl.Series([0.4], dtype=pl.Float32),
                    "track": pl.Series([0.4], dtype=pl.Float32),
                    "acq_date": [acq],
                    "acq_time": ["1300"],
                    "satellite": ["N"],
                    "instrument": ["VIIRS"],
                    "confidence_raw": ["h"],
                    "version": ["2.0"],
                    "frp": pl.Series([20.0], dtype=pl.Float32),
                    "daynight": ["D"],
                    "type_raw": pl.Series([0], dtype=pl.Int8),
                    "ingestion_id": [f"ing-{unit.unit_id}"],
                    "ingested_at_utc": pl.Series(
                        [datetime.now(UTC)], dtype=pl.Datetime("us", "UTC")
                    ),
                    "source_api": ["firms"],
                    "source_endpoint": ["/firms"],
                    "source_product": [unit.product],
                    "processing_tier": [unit.tier.value],
                    "partition_key": [f"shard_id={cerrado.shard_id}/year=2025/month=9"],
                    "payload_checksum_sha256": ["f" * 64],
                    "raw_blob_uri": pl.Series([None], dtype=pl.Utf8),
                }
            ).lazy()
            return row, _make_audit(unit.product, unit.tier, f"firms/{acq}")

    viirs_only = [s for s in _sensors() if s.sensor_family == SensorFamily.VIIRS]
    planner = GlobalShardPlanner(registry, firms_band_days=5)
    async with AsyncDispatcher(
        checkpoints, logger, metrics, max_concurrency=4, max_workers=2
    ) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=PartitionPlanner(_StubTileResolver()),
            watermark_service=WatermarkService(
                checkpoints, _StubAvailability(date(2025, 9, 20)), sp_safety_lag_days=0
            ),
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[cerrado],
            sensors=viirs_only,
            global_extractors={SourceAPI.FIRMS: _ChunkFirmsExtractor()},
            global_planner=planner,
        )
        # Run 1: [01..05] and [11..15] fail; middle chunk [06..10] commits (2025-09-07)
        r1 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 15),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-mid-1",
            ),
            today=date(2025, 9, 25),
            fail_fast=False,
        )
        assert r1.units_failed == 2

        # Run 2: retry [01..05] (09-02) and [11..15] (09-12) while [06..10] is checkpoint-skipped
        fail_starts.clear()
        r2 = await bronze_uc.execute_global_fanout(
            IngestRequest(
                shard_ids=(cerrado.shard_id,),
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 15),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="run-mid-2",
            ),
            today=date(2025, 9, 25),
            fail_fast=False,
        )
        assert r2.errors == ()

        df = bronze_repo.scan(
            "bronze_firms_hotspots",
            filters=pl.col("shard_id") == cerrado.shard_id,
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        ).collect()
        assert sorted(df["acq_date"].to_list()) == ["2025-09-02", "2025-09-07", "2025-09-12"]


@pytest.mark.asyncio
async def test_mask_skipped_middle_tile_granules_preserved_on_wider_backfill(
    tmp_path: Path,
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado_tile = SpatialShardSpec(
        shard_id=h3.latlng_to_cell(-9.0, -45.5, 1),
        shard_resolution=1,
        center_lat=-9.0,
        center_lon=-45.5,
        span=GeoSpan(west=-48.0, south=-12.0, east=-43.0, north=-6.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v09",),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    registry = _StubRegistry([cerrado_tile])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    lut_store = SinusoidalH3LutStore(tmp_path / "luts_mid")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    async def _instant(_: float) -> None:
        return None

    limiter = TokenBucketRateLimiter(capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant)
    cog_bytes = _write_test_8day_cog(tmp_path / "mid_mask.tif")
    items_for_search: list[dict[str, Any]] = [
        {
            "id": "MOD14A1.A2025252.h13v09.061",
            "properties": {"datetime": "2025-09-09T00:00:00Z"},
            "assets": {"FireMask": {"href": "https://mpc.blob.test/sep09.tif"}},
        }
    ]
    modis_only = [s for s in _sensors() if s.sensor_family == SensorFamily.MODIS]
    planner = GlobalShardPlanner(registry)

    with respx.mock(assert_all_called=False) as router:
        for slug in ("sep01", "sep09", "sep17"):
            router.get(f"https://mpc.blob.test/{slug}.tif").mock(
                return_value=httpx.Response(200, content=cog_bytes)
            )

        async with (
            httpx.AsyncClient() as raw_http,
            ResilientHttpClient(
                raw_http,
                rate_limiter=limiter,
                min_wait_seconds=0.01,
                sleep_fn=_instant,
            ) as http_client,
            AsyncDispatcher(
                checkpoints, logger, metrics, max_concurrency=4, max_workers=2
            ) as dispatcher,
        ):
            cmr_ext = CmrGlobalMaskExtractor(
                search_client=http_client,
                download_client=http_client,
                public_download_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=lambda _q: list(items_for_search),
            )
            bronze_uc = BronzeIngestionUseCase(
                extractors={},
                bronze_repo=bronze_repo,
                checkpoint_store=checkpoints,
                planner=PartitionPlanner(_StubTileResolver()),
                watermark_service=WatermarkService(
                    checkpoints, _StubAvailability(date(2025, 10, 15)), sp_safety_lag_days=0
                ),
                dispatcher=dispatcher,
                logger=logger,
                metrics=metrics,
                shards=[cerrado_tile],
                sensors=modis_only,
                global_extractors={SourceAPI.ORNL_MODIS: cmr_ext},
                global_planner=planner,
            )

            # Run 1: ingest only middle granule (2025-09-09 .. 2025-09-16)
            r1 = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_tile.shard_id,),
                    start_date=date(2025, 9, 9),
                    end_date=date(2025, 9, 16),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    run_id="run-mask-mid-1",
                )
            )
            assert r1.errors == ()

            # Run 2: backfill full Sept -> tile_granules skips sep09; sep09..16 MUST survive!
            items_for_search.extend(
                [
                    {
                        "id": "MOD14A1.A2025244.h13v09.061",
                        "properties": {"datetime": "2025-09-01T00:00:00Z"},
                        "assets": {"FireMask": {"href": "https://mpc.blob.test/sep01.tif"}},
                    },
                    {
                        "id": "MOD14A1.A2025260.h13v09.061",
                        "properties": {"datetime": "2025-09-17T00:00:00Z"},
                        "assets": {"FireMask": {"href": "https://mpc.blob.test/sep17.tif"}},
                    },
                ]
            )
            r2 = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_tile.shard_id,),
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 9, 30),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    force_reingest_sp=True,
                    run_id="run-mask-mid-2",
                )
            )
            assert r2.errors == ()

            df = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_tile.shard_id) & (pl.col("month") == 9),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            expected_days = {date(2025, 9, d) for d in range(1, 25)}
            assert expected_days == set(df["obs_date"].to_list())


@pytest.mark.asyncio
async def test_mask_multimonth_force_reingest_sp_sweeps_sept_nrt_when_oct_has_rows(
    tmp_path: Path,
    lakehouse_dirs: dict[str, Path],
) -> None:
    cerrado_tile = SpatialShardSpec(
        shard_id=h3.latlng_to_cell(-9.0, -45.5, 1),
        shard_resolution=1,
        center_lat=-9.0,
        center_lon=-45.5,
        span=GeoSpan(west=-48.0, south=-12.0, east=-43.0, north=-6.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v09",),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    registry = _StubRegistry([cerrado_tile])
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    lut_store = SinusoidalH3LutStore(tmp_path / "luts_mm")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    async def _instant(_: float) -> None:
        return None

    limiter = TokenBucketRateLimiter(capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant)
    cog_bytes = _write_test_8day_cog(tmp_path / "mm_mask.tif")

    def _fake_stac(query: dict[str, Any]) -> list[dict[str, Any]]:
        dt_range = str(query.get("datetime", ""))
        items = [
            {
                "id": "MOD14A1.A2025273.h13v09.061",
                "properties": {"datetime": "2025-09-30T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/sep30.tif"}},
            }
        ]
        if "2025-10" in dt_range:
            items.append(
                {
                    "id": "MOD14A1.A2025281.h13v09.061",
                    "properties": {"datetime": "2025-10-08T00:00:00Z"},
                    "assets": {"FireMask": {"href": "https://mpc.blob.test/oct08.tif"}},
                }
            )
        return items

    modis_only = [s for s in _sensors() if s.sensor_family == SensorFamily.MODIS]
    planner = GlobalShardPlanner(registry)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://mpc.blob.test/sep30.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )
        router.get("https://mpc.blob.test/oct08.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )

        async with (
            httpx.AsyncClient() as raw_http,
            ResilientHttpClient(
                raw_http,
                rate_limiter=limiter,
                min_wait_seconds=0.01,
                sleep_fn=_instant,
            ) as http_client,
            AsyncDispatcher(
                checkpoints, logger, metrics, max_concurrency=4, max_workers=2
            ) as dispatcher,
        ):
            cmr_ext = CmrGlobalMaskExtractor(
                search_client=http_client,
                download_client=http_client,
                public_download_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=_fake_stac,
            )
            bronze_uc = BronzeIngestionUseCase(
                extractors={},
                bronze_repo=bronze_repo,
                checkpoint_store=checkpoints,
                planner=PartitionPlanner(_StubTileResolver()),
                watermark_service=WatermarkService(
                    checkpoints, _StubAvailability(date(2025, 11, 15)), sp_safety_lag_days=0
                ),
                dispatcher=dispatcher,
                logger=logger,
                metrics=metrics,
                shards=[cerrado_tile],
                sensors=modis_only,
                global_extractors={SourceAPI.ORNL_MODIS: cmr_ext},
                global_planner=planner,
            )

            # Run 1: Sept SP completes (2025-09-30 + Oct 1..7)
            r1 = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_tile.shard_id,),
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 9, 30),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    run_id="run-mm-1",
                )
            )
            assert r1.errors == ()

            # Seed stale NRT in Sept
            sep_cur = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_tile.shard_id) & (pl.col("month") == 9),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            stale_nrt = _compact_mask_row(
                cerrado_tile.shard_id,
                "h13v09",
                int(sep_cur["h3_cell_sk"][0]),
                date(2025, 9, 5),
                "MOD14A1",
                "MODIS_TERRA",
                clear_px=1,
                fire_px=0,
                processing_tier="NRT",
            )
            bronze_repo.write_partitioned_atomic(
                pl.concat([sep_cur.lazy(), stale_nrt], how="vertical"),
                dataset_name="bronze_compact_mask_cells",
                partition_cols=["shard_id", "year", "month"],
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
                run_id="seed-mm-nrt",
                replace_partitions=True,
                target_partitions=[(cerrado_tile.shard_id, 2025, 9)],
            )

            # Run 2: multi-month Sept..Oct force_reingest_sp=True -> Sept=0 rows, Oct=Oct 8..15
            # Sept stale NRT MUST be swept while Sept SP and Oct 1..15 SP survive!
            r2 = await bronze_uc.execute_global_fanout(
                IngestRequest(
                    shard_ids=(cerrado_tile.shard_id,),
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 10, 31),
                    source_apis=(SourceAPI.ORNL_MODIS,),
                    include_static=False,
                    force_reingest_sp=True,
                    run_id="run-mm-2",
                )
            )
            assert r2.errors == ()

            sep_after = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_tile.shard_id) & (pl.col("month") == 9),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            oct_after = bronze_repo.scan(
                "bronze_compact_mask_cells",
                filters=(pl.col("shard_id") == cerrado_tile.shard_id) & (pl.col("month") == 10),
                expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
            ).collect()
            assert set(sep_after["processing_tier"].to_list()) == {"SP"}
            assert date(2025, 9, 5) not in set(sep_after["obs_date"].to_list())
            assert date(2025, 9, 30) in set(sep_after["obs_date"].to_list())
            assert {date(2025, 10, d) for d in range(1, 16)}.issubset(
                set(oct_after["obs_date"].to_list())
            )
