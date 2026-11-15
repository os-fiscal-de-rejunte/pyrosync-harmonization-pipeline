"""Unit and DIP architecture tests for Phase 5 Medallion application use cases."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime
from pathlib import Path

import h3
import polars as pl
import pytest

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.pipeline_runner import PipelineRunner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import (
    CleanRequest,
    HarmonizeRequest,
    IngestRequest,
    ReconcileSPRequest,
    RunPipelineRequest,
)
from pyrosync.application.dto.results import LayerExecutionSummary
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.application.use_cases.sp_backfill_reconciler import SpBackfillReconcilerUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    SENTINEL_H3_SK,
    SENTINEL_INT_KEY,
    find_orphaned_foreign_keys,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import SensorEpoch, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import (
    DateWindow,
    GeoSpan,
    IngestionAudit,
    ShardScope,
    SpatialTile,
)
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


def _shard_fixture() -> SpatialShardSpec:
    return SpatialShardSpec(
        shard_id="test_cerrado",
        shard_resolution=1,
        center_lat=-10.25,
        center_lon=-45.25,
        span=GeoSpan(west=-45.35, south=-10.35, east=-45.15, north=-10.15),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v10",),
        is_land_bearing=True,
        is_polar_ice=False,
    )


def _sensors_fixture() -> list[SensorSpec]:
    ep = (SensorEpoch("13:30", False, date(2000, 1, 1)),)
    return [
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
        ),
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
        ),
    ]


class _StubTileResolver(SpatialTileResolverPort):
    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        return ("h13v10",)


class _StubAvailability(DataAvailabilityPort):
    def __init__(self, sp_dates: dict[str, date]) -> None:
        self.sp_dates = dict(sp_dates)

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return dict(self.sp_dates)


def _audit(
    api: SourceAPI, product: str, tier: ProcessingTier, part_key: str, checksum: str
) -> IngestionAudit:
    return IngestionAudit(
        ingestion_id=f"ing-{checksum[:8]}",
        ingested_at_utc=datetime(2025, 9, 10, 12, 0, tzinfo=UTC),
        source_api=api,
        source_endpoint=f"stub://{api.value.lower()}",
        source_product=product,
        processing_tier=tier,
        partition_key=part_key,
        payload_checksum_sha256=checksum,
    )


class _StubExtractor(DataExtractorPort):
    def __init__(self, api: SourceAPI) -> None:
        self._api = api
        self.calls: list[tuple[str, date, date, str, ProcessingTier]] = []
        self.suppress_firms_sp = False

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
        self.calls.append((shard.shard_id, window.start, window.end, product, tier))
        c_lat, c_lon = shard.primary_bbox.center
        part_key = f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        now = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)

        if self._api == SourceAPI.FIRMS:
            schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
            if self.suppress_firms_sp and tier == ProcessingTier.SP:
                rows: list[dict[str, object]] = []
            else:
                sat = "Terra" if "MODIS" in product else "NOAA-20"
                inst = "MODIS" if "MODIS" in product else "VIIRS"
                rows = [
                    {
                        "shard_id": shard.shard_id,
                        "year": window.start.year,
                        "month": window.start.month,
                        "latitude": c_lat,
                        "longitude": c_lon,
                        "bright_mir_raw_k": 340.0,
                        "bright_tir_raw_k": 295.0,
                        "scan": 1.0 if inst == "MODIS" else 0.4,
                        "track": 1.0 if inst == "MODIS" else 0.4,
                        "acq_date": window.start.isoformat(),
                        "acq_time": "1630",
                        "satellite": sat,
                        "instrument": inst,
                        "confidence_raw": "85",
                        "version": "6.1NRT" if tier == ProcessingTier.NRT else "6.1SP",
                        "frp": 32.0,
                        "daynight": "D",
                        "type_raw": 0,
                        "ingestion_id": f"{run_id}-firms",
                        "ingested_at_utc": now,
                        "source_api": "FIRMS",
                        "source_endpoint": "stub://firms",
                        "source_product": product,
                        "processing_tier": tier.value,
                        "partition_key": part_key,
                        "payload_checksum_sha256": f"chk-{product}-{window.start}",
                        "raw_blob_uri": None,
                    }
                ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                _audit(SourceAPI.FIRMS, product, tier, part_key, f"firms-{window.start}"),
            )

        if self._api == SourceAPI.POWER:
            schema = arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
            rows = [
                {
                    "shard_id": shard.shard_id,
                    "year": window.start.year,
                    "month": window.start.month,
                    "merra2_lat": -10.5,
                    "merra2_lon": -45.625,
                    "obs_date_yyyymmdd": window.start.strftime("%Y%m%d"),
                    "t2m_raw": 31.0,
                    "rh2m_raw": 28.0,
                    "ws10m_raw": 4.2,
                    "wd10m_raw": 110.0,
                    "prectotcorr_raw": 0.0,
                    "gwettop_raw": 0.25,
                    "gwetroot_raw": 0.30,
                    "ingestion_id": f"{run_id}-pwr",
                    "ingested_at_utc": now,
                    "source_api": "POWER",
                    "source_endpoint": "stub://power",
                    "source_product": product,
                    "processing_tier": tier.value,
                    "partition_key": part_key,
                    "payload_checksum_sha256": f"pwr-{window.start}",
                    "raw_blob_uri": None,
                }
            ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                _audit(SourceAPI.POWER, product, tier, part_key, f"pwr-{window.start}"),
            )

        if self._api in (SourceAPI.ORNL_MODIS, SourceAPI.CMR_LPDAAC):
            schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
            sensor_code = "MODIS_TERRA" if self._api == SourceAPI.ORNL_MODIS else "VIIRS_NOAA20"
            qa = 0b10 if self._api == SourceAPI.CMR_LPDAAC else 0b01
            rows = [
                {
                    "shard_id": shard.shard_id,
                    "year": window.start.year,
                    "month": window.start.month,
                    "obs_date": window.start,
                    "sensor_code": sensor_code,
                    "latitude": c_lat,
                    "longitude": c_lon,
                    "fire_mask_code": 8,
                    "qa_raw": qa,
                    "max_frp_raw": 30.0,
                    "ingestion_id": f"{run_id}-mask",
                    "ingested_at_utc": now,
                    "source_api": self._api.value,
                    "source_endpoint": f"stub://{self._api.value}",
                    "source_product": product,
                    "processing_tier": tier.value,
                    "partition_key": part_key,
                    "payload_checksum_sha256": f"msk-{self._api.value}-{window.start}",
                    "raw_blob_uri": None,
                }
            ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                _audit(self._api, product, tier, part_key, f"msk-{window.start}"),
            )

        # APPEEARS
        schema = arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
        cell_str = h3.latlng_to_cell(c_lat, c_lon, 6)
        cell_sk = int(h3.str_to_int(cell_str))
        app_part_key = f"shard_id={shard.shard_id}/year={window.start.year}"
        layer = (
            "NASADEM_HGT"
            if "NASADEM" in product
            else ("LC_Type1" if "MCD12Q1" in product else "NDVI")
        )
        val = 450.0 if "NASADEM" in product else (9.0 if "MCD12Q1" in product else 0.42)
        rows = [
            {
                "shard_id": shard.shard_id,
                "year": window.start.year,
                "lc_source_year": window.start.year,
                "h3_cell_sk": cell_sk,
                "h3_index": cell_str,
                "obs_date": window.start,
                "product_id": product,
                "layer_name": layer,
                "value_raw": val,
                "slope_deg_raw": 4.5 if "NASADEM" in product else None,
                "aspect_deg_raw": 180.0 if "NASADEM" in product else None,
                "ingestion_id": f"{run_id}-app",
                "ingested_at_utc": now,
                "source_api": "APPEEARS",
                "source_endpoint": "stub://appeears",
                "source_product": product,
                "processing_tier": ProcessingTier.STATIC.value,
                "partition_key": app_part_key,
                "payload_checksum_sha256": f"app-{product}-{window.start.year}",
                "raw_blob_uri": None,
            }
        ]
        return (
            pl.DataFrame(rows, schema=schema).lazy(),
            _audit(
                SourceAPI.APPEEARS, product, ProcessingTier.STATIC, app_part_key, f"app-{product}"
            ),
        )


def test_application_layer_has_zero_infrastructure_or_pandas_imports(repo_root: Path) -> None:
    app_dir = repo_root / "src" / "pyrosync" / "application"
    py_files = sorted(app_dir.rglob("*.py"))
    assert py_files
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyrosync.infrastructure"), py_path
                    assert alias.name != "pandas" and not alias.name.startswith("pandas."), py_path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyrosync.infrastructure"), py_path
                assert node.module != "pandas" and not node.module.startswith("pandas."), py_path


@pytest.mark.asyncio
async def test_bronze_ingestion_skips_finalized_sp_and_supports_force_reingest(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    avail = _StubAvailability(
        {
            "MODIS_SP": date(2025, 9, 25),
            "VIIRS_NOAA20_SP": date(2025, 9, 25),
        }
    )
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(_StubTileResolver(), merra2_lag_days=1)
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    firms_ext = _StubExtractor(SourceAPI.FIRMS)

    async with AsyncDispatcher(checkpoints, logger, metrics, max_concurrency=4) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={SourceAPI.FIRMS: firms_ext},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[shard],
            sensors=sensors,
        )

        req = IngestRequest(
            start_date=date(2025, 9, 1),
            end_date=date(2025, 9, 10),
            shard_ids=(shard.shard_id,),
            source_apis=(SourceAPI.FIRMS,),
            include_static=False,
            run_id="run-1",
        )
        summary1 = await bronze_uc.execute(req, today=date(2025, 9, 30))
        assert summary1.units_succeeded == 4  # 2 sensor families x 2 (5d) chunks
        assert summary1.total_rows_written == 4
        # Partial-month window with cutoff Sep 23 (< Sep 30) must NOT mark month manifest finalized
        assert not checkpoints.is_partition_finalized(
            "bronze", "bronze_firms_hotspots", ShardScope(shard.shard_id, 2025, 9)
        )
        wm = checkpoints.get_watermark(SensorFamily.MODIS, shard.shard_id)
        assert wm is not None and wm.sp_finalized_watermark == date(2025, 9, 10)

        # Second identical run over completed immutable SP units still skips extractor calls
        calls_before = len(firms_ext.calls)
        summary2 = await bronze_uc.execute(req, today=date(2025, 9, 30))
        assert summary2.units_skipped == 4
        assert len(firms_ext.calls) == calls_before

        # Full calendar month run once SP availability exceeds month end marks manifest finalized
        avail.sp_dates["MODIS_SP"] = date(2025, 10, 5)
        avail.sp_dates["VIIRS_NOAA20_SP"] = date(2025, 10, 5)
        req_full = IngestRequest(
            start_date=date(2025, 9, 1),
            end_date=date(2025, 9, 30),
            shard_ids=(shard.shard_id,),
            source_apis=(SourceAPI.FIRMS,),
            include_static=False,
            run_id="run-2b",
        )
        summary_full = await bronze_uc.execute(req_full, today=date(2025, 10, 6))
        assert summary_full.units_succeeded == 12
        assert checkpoints.is_partition_finalized(
            "bronze", "bronze_firms_hotspots", ShardScope(shard.shard_id, 2025, 9)
        )

        # Repeated full-month run skips at finalized partition-manifest level
        calls_before_fin = len(firms_ext.calls)
        summary_fin_skip = await bronze_uc.execute(req_full, today=date(2025, 10, 6))
        assert summary_fin_skip.units_skipped == 12
        assert len(firms_ext.calls) == calls_before_fin

        # force_reingest_sp=True overrides finalized skip while preserving Sep 11..30 rows
        summary3 = await bronze_uc.execute(
            IngestRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 10),
                shard_ids=(shard.shard_id,),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                force_reingest_sp=True,
                run_id="run-3",
            ),
            today=date(2025, 10, 6),
        )
        assert summary3.units_skipped == 0
        assert summary3.units_succeeded == 4
        preserved_dates = set(
            bronze_repo.scan(
                "bronze_firms_hotspots",
                expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            )
            .select("acq_date")
            .collect()["acq_date"]
            .to_list()
        )
        assert "2025-09-11" in preserved_dates

        with pytest.raises(ConfigurationError):
            await bronze_uc.execute(
                IngestRequest(
                    start_date=date(2025, 9, 1),
                    end_date=date(2025, 9, 5),
                    shard_ids=("missing_shard",),
                )
            )


def test_silver_cleaning_quarantines_bad_rows_merges_masks_and_broadcasts_nasadem(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    c_lat, c_lon = shard.primary_bbox.center
    cell_str = h3.latlng_to_cell(c_lat, c_lon, 6)
    cell_sk = int(h3.str_to_int(cell_str))
    now = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])

    # Seed Bronze FIRMS (1 valid + 1 invalid latitude=95.0)
    firms_rows = [
        {
            "shard_id": shard.shard_id,
            "year": 2025,
            "month": 9,
            "latitude": c_lat,
            "longitude": c_lon,
            "bright_mir_raw_k": 330.0,
            "bright_tir_raw_k": 295.0,
            "scan": 1.0,
            "track": 1.0,
            "acq_date": "2025-09-05",
            "acq_time": "1400",
            "satellite": "Terra",
            "instrument": "MODIS",
            "confidence_raw": "90",
            "version": "6.1SP",
            "frp": 40.0,
            "daynight": "D",
            "type_raw": 0,
            "ingestion_id": "i1",
            "ingested_at_utc": now,
            "source_api": "FIRMS",
            "source_endpoint": "stub://firms",
            "source_product": "MODIS_SP",
            "processing_tier": "SP",
            "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
            "payload_checksum_sha256": "c1",
            "raw_blob_uri": None,
        },
        {
            "shard_id": shard.shard_id,
            "year": 2025,
            "month": 9,
            "latitude": 95.0,
            "longitude": c_lon,
            "bright_mir_raw_k": 330.0,
            "bright_tir_raw_k": 295.0,
            "scan": 1.0,
            "track": 1.0,
            "acq_date": "2025-09-05",
            "acq_time": "1400",
            "satellite": "Terra",
            "instrument": "MODIS",
            "confidence_raw": "90",
            "version": "6.1SP",
            "frp": 40.0,
            "daynight": "D",
            "type_raw": 0,
            "ingestion_id": "i1",
            "ingested_at_utc": now,
            "source_api": "FIRMS",
            "source_endpoint": "stub://firms",
            "source_product": "MODIS_SP",
            "processing_tier": "SP",
            "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
            "payload_checksum_sha256": "c1",
            "raw_blob_uri": None,
        },
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(firms_rows, schema=arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)).lazy(),
        "bronze_firms_hotspots",
        ["shard_id", "year", "month"],
        BRONZE_FIRMS_ARROW_SCHEMA,
        "seed",
    )

    # Seed Bronze ORNL MODIS + CMR VIIRS masks
    mask_schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    base_mask = {
        "shard_id": shard.shard_id,
        "year": 2025,
        "month": 9,
        "obs_date": date(2025, 9, 5),
        "latitude": c_lat,
        "longitude": c_lon,
        "fire_mask_code": 5,
        "qa_raw": 0b10,
        "max_frp_raw": None,
        "ingestion_id": "i2",
        "ingested_at_utc": now,
        "processing_tier": "SP",
        "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
        "payload_checksum_sha256": "c2",
        "raw_blob_uri": None,
    }
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                {
                    **base_mask,
                    "sensor_code": "MODIS_TERRA",
                    "source_api": "ORNL_MODIS",
                    "source_endpoint": "stub://ornl",
                    "source_product": "MOD14A1",
                }
            ],
            schema=mask_schema,
        ).lazy(),
        "bronze_ornl_modis_subsets",
        ["shard_id", "year", "month"],
        BRONZE_MASK_PIXELS_ARROW_SCHEMA,
        "seed",
    )
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                {
                    **base_mask,
                    "sensor_code": "VIIRS_NOAA20",
                    "source_api": "CMR_LPDAAC",
                    "source_endpoint": "stub://cmr",
                    "source_product": "VNP14A1",
                }
            ],
            schema=mask_schema,
        ).lazy(),
        "bronze_cmr_viirs_granules",
        ["shard_id", "year", "month"],
        BRONZE_MASK_PIXELS_ARROW_SCHEMA,
        "seed",
    )

    # Seed Bronze POWER
    pwr_rows = [
        {
            "shard_id": shard.shard_id,
            "year": 2025,
            "month": 9,
            "merra2_lat": -10.5,
            "merra2_lon": -45.625,
            "obs_date_yyyymmdd": "20250905",
            "t2m_raw": 30.0,
            "rh2m_raw": 30.0,
            "ws10m_raw": 3.5,
            "wd10m_raw": 90.0,
            "prectotcorr_raw": 0.0,
            "gwettop_raw": 0.2,
            "gwetroot_raw": 0.3,
            "ingestion_id": "i3",
            "ingested_at_utc": now,
            "source_api": "POWER",
            "source_endpoint": "stub://power",
            "source_product": "POWER_MERRA2",
            "processing_tier": "REANALYSIS",
            "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
            "payload_checksum_sha256": "c3",
            "raw_blob_uri": None,
        }
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(pwr_rows, schema=arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)).lazy(),
        "bronze_power_daily",
        ["shard_id", "year", "month"],
        BRONZE_POWER_ARROW_SCHEMA,
        "seed",
    )

    # Seed Bronze AppEEARS (NASADEM in year=2000 + MCD12Q1/MOD13Q1 in year=2025)
    app_schema = arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    app_rows = [
        {
            "shard_id": shard.shard_id,
            "year": 2000,
            "lc_source_year": 2000,
            "h3_cell_sk": cell_sk,
            "h3_index": cell_str,
            "obs_date": date(2000, 2, 11),
            "product_id": "NASADEM_HGT.001",
            "layer_name": "NASADEM_HGT",
            "value_raw": 615.0,
            "slope_deg_raw": 6.2,
            "aspect_deg_raw": 120.0,
            "ingestion_id": "i4",
            "ingested_at_utc": now,
            "source_api": "APPEEARS",
            "source_endpoint": "stub://appeears",
            "source_product": "NASADEM_HGT.001",
            "processing_tier": "STATIC",
            "partition_key": f"shard_id={shard.shard_id}/year=2000",
            "payload_checksum_sha256": "c4",
            "raw_blob_uri": None,
        },
        {
            "shard_id": shard.shard_id,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_sk,
            "h3_index": cell_str,
            "obs_date": date(2025, 1, 1),
            "product_id": "MCD12Q1.061",
            "layer_name": "LC_Type1",
            "value_raw": 9.0,
            "slope_deg_raw": None,
            "aspect_deg_raw": None,
            "ingestion_id": "i4",
            "ingested_at_utc": now,
            "source_api": "APPEEARS",
            "source_endpoint": "stub://appeears",
            "source_product": "MCD12Q1.061",
            "processing_tier": "STATIC",
            "partition_key": f"shard_id={shard.shard_id}/year=2025",
            "payload_checksum_sha256": "c4",
            "raw_blob_uri": None,
        },
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(app_rows, schema=app_schema).lazy(),
        "bronze_appeears_rasters",
        ["shard_id", "year"],
        BRONZE_APPEEARS_ARROW_SCHEMA,
        "seed",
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
        logger=StructlogTelemetryLogger(),
        metrics=InMemoryMetricsCollector(),
        shards=[shard],
    )

    summary = silver_uc.execute(
        CleanRequest(
            start_date=date(2025, 9, 1),
            end_date=date(2025, 9, 10),
            shard_ids=(shard.shard_id,),
            run_id="clean-1",
        )
    )
    assert summary.total_quarantined_rows == 1
    assert summary.total_rows_written == 5  # 1 firms + 2 masks + 1 weather + 1 land

    masks_df = silver_repo.scan(
        "silver_observation_masks", expected_arrow_schema=SILVER_MASKS_ARROW_SCHEMA
    ).collect()
    assert sorted(masks_df["sensor_code"].to_list()) == ["MODIS_TERRA", "VIIRS_NOAA20"]

    land_df = silver_repo.scan(
        "silver_land_context", expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA
    ).collect()
    assert land_df.height == 1
    assert land_df["year"].item() == 2025
    assert land_df["elevation_m"].item() == pytest.approx(615.0)
    assert land_df["lc_type1_igbp_code"].item() == 9

    with pytest.raises(ConfigurationError):
        silver_uc.execute(
            CleanRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 2),
                datasets=("unknown_ds",),
            )
        )


def test_gold_dimension_builder_hash_parity_h3_dtype_and_full_year_veg(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])

    c_lat, c_lon = shard.primary_bbox.center
    cell_str = h3.latlng_to_cell(c_lat, c_lon, 6)
    cell_sk = int(h3.str_to_int(cell_str))
    now = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)

    # Seed Silver weather using SilverWeatherTransformer to verify exact merra2_cell_key parity
    bronze_pwr = pl.DataFrame(
        [
            {
                "shard_id": shard.shard_id,
                "year": 2025,
                "month": 9,
                "merra2_lat": -10.5,
                "merra2_lon": -45.625,
                "obs_date_yyyymmdd": "20250905",
                "t2m_raw": 30.0,
                "rh2m_raw": 30.0,
                "ws10m_raw": 3.0,
                "wd10m_raw": 120.0,
                "prectotcorr_raw": 0.0,
                "gwettop_raw": 0.2,
                "gwetroot_raw": 0.3,
                "ingestion_id": "w1",
                "ingested_at_utc": now,
                "source_api": "POWER",
                "source_endpoint": "stub://power",
                "source_product": "POWER_MERRA2",
                "processing_tier": "REANALYSIS",
                "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
                "payload_checksum_sha256": "pw1",
                "raw_blob_uri": None,
            },
            {
                # Outside initial bbox + 1-step border -> tests dynamic dim_merra2_grid upsert
                "shard_id": shard.shard_id,
                "year": 2025,
                "month": 9,
                "merra2_lat": -12.5,
                "merra2_lon": -47.5,
                "obs_date_yyyymmdd": "20250905",
                "t2m_raw": 28.0,
                "rh2m_raw": 35.0,
                "ws10m_raw": 2.5,
                "wd10m_raw": 100.0,
                "prectotcorr_raw": 0.0,
                "gwettop_raw": 0.2,
                "gwetroot_raw": 0.3,
                "ingestion_id": "w2",
                "ingested_at_utc": now,
                "source_api": "POWER",
                "source_endpoint": "stub://power",
                "source_product": "POWER_MERRA2",
                "processing_tier": "REANALYSIS",
                "partition_key": f"shard_id={shard.shard_id}/year=2025/month=9",
                "payload_checksum_sha256": "pw2",
                "raw_blob_uri": None,
            },
        ],
        schema=arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA),
    ).lazy()
    valid_w, _ = SilverWeatherTransformer().transform(bronze_pwr, "r1")
    silver_repo.write_partitioned_atomic(
        valid_w,
        "silver_meteorology_daily",
        ["shard_id", "year", "month"],
        SILVER_WEATHER_ARROW_SCHEMA,
        "r1",
    )

    # Seed multi-date Silver land intervals across Feb and Sep 2025
    land_schema = arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
    land_df = pl.DataFrame(
        [
            {
                "h3_cell_sk": cell_sk,
                "h3_index": cell_str,
                "shard_id": shard.shard_id,
                "year": 2025,
                "lc_source_year": 2024,
                "valid_from_date": date(2025, 2, 1),
                "valid_to_date": date(2025, 9, 1),
                "lc_type1_igbp_code": 9,
                "ndvi_16d": 0.55,
                "evi_16d": 0.35,
                "percent_tree_cover": 25.0,
                "percent_non_tree_veg": 45.0,
                "elevation_m": 500.0,
                "slope_deg": 3.0,
                "aspect_deg": 90.0,
                "static_water_mask": False,
                "ingestion_id": "l1",
                "ingested_at_utc": now,
            },
            {
                "h3_cell_sk": cell_sk,
                "h3_index": cell_str,
                "shard_id": shard.shard_id,
                "year": 2025,
                "lc_source_year": 2025,
                "valid_from_date": date(2025, 9, 1),
                "valid_to_date": date(9999, 12, 31),
                "lc_type1_igbp_code": 9,
                "ndvi_16d": 0.30,
                "evi_16d": 0.20,
                "percent_tree_cover": 25.0,
                "percent_non_tree_veg": 45.0,
                "elevation_m": 500.0,
                "slope_deg": 3.0,
                "aspect_deg": 90.0,
                "static_water_mask": False,
                "ingestion_id": "l2",
                "ingested_at_utc": now,
            },
        ],
        schema=land_schema,
    )
    silver_repo.write_partitioned_atomic(
        land_df.lazy(),
        "silver_land_context",
        ["shard_id", "year"],
        SILVER_LAND_ARROW_SCHEMA,
        "r1",
    )

    builder = GoldDimensionBuilderUseCase(silver_repo, gold_repo)
    builder.seed_conformed_dimensions([shard], sensors, 2025, 2025, "run-seed-1")
    builder.seed_conformed_dimensions([shard], sensors, 2025, 2025, "run-seed-2")
    builder.build_partition_dimensions(shard.shard_id, 2025, 9, "run-part-1")

    h3_df = gold_repo.scan(
        "dim_h3_cell", expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA
    ).collect()
    assert h3_df.schema["h3_cell_sk"] == pl.UInt64
    assert h3_df.filter(pl.col("h3_cell_sk") == SENTINEL_H3_SK).height == 1

    merra_df = gold_repo.scan(
        "dim_merra2_grid", expected_arrow_schema=GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA
    ).collect()
    assert merra_df.filter(pl.col("merra2_cell_key") == SENTINEL_INT_KEY).height == 1

    silver_w_df = valid_w.select(["merra2_lat", "merra2_lon", "merra2_cell_key"]).collect()
    silver_key = silver_w_df.filter(pl.col("merra2_lat") == -10.5)["merra2_cell_key"].item()
    matched = merra_df.filter((pl.col("grid_lat") == -10.5) & (pl.col("grid_lon") == -45.625))[
        "merra2_cell_key"
    ].item()
    assert matched == silver_key

    out_bbox_key = silver_w_df.filter(pl.col("merra2_lat") == -12.5)["merra2_cell_key"].item()
    assert merra_df.filter(pl.col("merra2_cell_key") == out_bbox_key).height == 1

    dim_w_lf = gold_repo.scan("dim_weather", expected_arrow_schema=GOLD_DIM_WEATHER_ARROW_SCHEMA)
    assert find_orphaned_foreign_keys(
        dim_w_lf, merra_df.lazy(), "merra2_cell_key", "merra2_cell_key"
    ).is_empty()

    veg_df = gold_repo.scan(
        "dim_vegetation_land", expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA
    ).collect()
    assert veg_df.filter(pl.col("veg_land_key") == SENTINEL_INT_KEY).height == 1
    reg_veg = veg_df.filter(pl.col("shard_id") == shard.shard_id).sort("valid_from_date")
    assert reg_veg["valid_from_date"].to_list() == [date(2025, 2, 1), date(2025, 9, 1)]
    assert reg_veg["lc_source_year"].to_list() == [2024, 2025]


@pytest.mark.asyncio
async def test_pipeline_runner_and_sp_backfill_reconciler_end_to_end(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    avail = _StubAvailability(
        {
            "MODIS_SP": date(2025, 9, 4),
            "VIIRS_NOAA20_SP": date(2025, 9, 4),
        }
    )
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(
        _StubTileResolver(),
        merra2_lag_days=1,
        appeears_products=("MCD12Q1.061",),
    )

    extractors: dict[SourceAPI, DataExtractorPort] = {
        SourceAPI.FIRMS: _StubExtractor(SourceAPI.FIRMS),
        SourceAPI.POWER: _StubExtractor(SourceAPI.POWER),
        SourceAPI.ORNL_MODIS: _StubExtractor(SourceAPI.ORNL_MODIS),
        SourceAPI.CMR_LPDAAC: _StubExtractor(SourceAPI.CMR_LPDAAC),
        SourceAPI.APPEEARS: _StubExtractor(SourceAPI.APPEEARS),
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
            shards=[shard],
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
            shards=[shard],
        )
        gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo)
        gold_harm = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
            clustering_strategy=STDBSCANEventStrategy(),
        )
        runner = PipelineRunner(
            gold_dimensions=gold_dims,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_harmonization=gold_harm,
            watermark_service=watermarks,
            shards=[shard],
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )

        report = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 5),
                shard_ids=(shard.shard_id,),
                run_id="e2e-run-1",
            ),
            today=date(2025, 9, 10),
        )
        assert report.succeeded is True
        assert report.bronze.total_rows_written > 0
        assert report.silver.total_rows_written > 0
        assert report.gold.total_rows_written > 0

        # Advance SP availability past end of period -> reconcile SP backfill
        avail.sp_dates["MODIS_SP"] = date(2025, 9, 8)
        avail.sp_dates["VIIRS_NOAA20_SP"] = date(2025, 9, 8)
        reconciler = SpBackfillReconcilerUseCase(
            watermark_service=watermarks,
            checkpoint_store=checkpoints,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_dimensions=gold_dims,
            gold_harmonization=gold_harm,
            shards=[shard],
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )
        rec1 = await reconciler.reconcile(
            ReconcileSPRequest(
                shard_ids=(shard.shard_id,),
                lookback_days=30,
                as_of_date=date(2025, 9, 6),
                run_id="reconcile-1",
            )
        )
        assert rec1.units_succeeded == 1
        assert rec1.total_rows_written > 0
        wm_after = checkpoints.get_watermark(SensorFamily.VIIRS, shard.shard_id)
        assert wm_after is not None and wm_after.sp_finalized_watermark == date(2025, 9, 6)

        # Unchanged availability skips reconciliation completely
        rec2 = await reconciler.reconcile(
            ReconcileSPRequest(shard_ids=(shard.shard_id,), run_id="reconcile-2")
        )
        assert rec2.units_skipped == 1
        assert rec2.total_rows_written == 0


class _FailingFirmsExtractor(_StubExtractor):
    def __init__(self, fail_from_date: date) -> None:
        super().__init__(SourceAPI.FIRMS)
        self._fail_from_date = fail_from_date

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        if window.start >= self._fail_from_date:
            raise RuntimeError(f"Simulated FIRMS failure on {window.start}")
        return await super().extract_partition(shard, window, tile, product, tier, run_id)


@pytest.mark.asyncio
async def test_bronze_partial_group_failure_aborts_partition_and_watermarks(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    avail = _StubAvailability({"MODIS_SP": date(2025, 9, 2), "VIIRS_NOAA20_SP": date(2025, 9, 2)})
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(_StubTileResolver(), merra2_lag_days=1)
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()

    async with AsyncDispatcher(checkpoints, logger, metrics, max_concurrency=2) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={SourceAPI.FIRMS: _FailingFirmsExtractor(date(2025, 9, 6))},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[shard],
            sensors=sensors,
        )
        summary = await bronze_uc.execute(
            IngestRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 10),
                shard_ids=(shard.shard_id,),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="partial-fail",
            ),
            fail_fast=False,
            today=date(2025, 9, 12),
        )
        assert summary.units_failed >= 1
        committed = bronze_repo.scan(
            "bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA
        ).collect()
        assert committed.height == 0
        assert checkpoints.get_watermark(SensorFamily.MODIS, shard.shard_id) is None
        assert checkpoints.get_watermark(SensorFamily.VIIRS, shard.shard_id) is None


@pytest.mark.asyncio
async def test_bronze_unfinalized_mask_partition_reingests_until_sp_confirmed(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    avail = _StubAvailability({"MODIS_SP": date(2025, 9, 20), "VIIRS_NOAA20_SP": date(2025, 9, 20)})
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(_StubTileResolver(), merra2_lag_days=1)
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    ornl_ext = _StubExtractor(SourceAPI.ORNL_MODIS)
    cmr_ext = _StubExtractor(SourceAPI.CMR_LPDAAC)

    async with AsyncDispatcher(checkpoints, logger, metrics, max_concurrency=2) as dispatcher:
        bronze_uc = BronzeIngestionUseCase(
            extractors={SourceAPI.ORNL_MODIS: ornl_ext, SourceAPI.CMR_LPDAAC: cmr_ext},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=[shard],
            sensors=sensors,
        )
        req = IngestRequest(
            start_date=date(2025, 9, 1),
            end_date=date(2025, 9, 30),
            shard_ids=(shard.shard_id,),
            source_apis=(SourceAPI.ORNL_MODIS, SourceAPI.CMR_LPDAAC),
            include_static=False,
        )
        s1 = await bronze_uc.execute(req, today=date(2025, 10, 6))
        assert s1.units_succeeded == 2
        assert not checkpoints.is_partition_finalized(
            "bronze", "bronze_ornl_modis_subsets", ShardScope(shard.shard_id, 2025, 9)
        )

        # Unfinalized SP mask partition MUST re-ingest instead of skipping completed work units
        calls_1 = len(ornl_ext.calls)
        s2 = await bronze_uc.execute(req, today=date(2025, 10, 6))
        assert s2.units_skipped == 0
        assert len(ornl_ext.calls) > calls_1

        # Once SP availability advances past month end, masks finalize and subsequently skip
        avail.sp_dates["MODIS_SP"] = date(2025, 10, 5)
        avail.sp_dates["VIIRS_NOAA20_SP"] = date(2025, 10, 5)
        s3 = await bronze_uc.execute(req, today=date(2025, 10, 6))
        assert s3.units_succeeded == 2
        assert checkpoints.is_partition_finalized(
            "bronze", "bronze_ornl_modis_subsets", ShardScope(shard.shard_id, 2025, 9)
        )
        calls_3 = len(ornl_ext.calls)
        s4 = await bronze_uc.execute(req, today=date(2025, 10, 6))
        assert s4.units_skipped == 2
        assert len(ornl_ext.calls) == calls_3


def test_silver_multi_year_deduplicates_nasadem_quarantine(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    c_lat, c_lon = shard.primary_bbox.center
    cell_valid = h3.latlng_to_cell(c_lat, c_lon, 6)
    cell_invalid = h3.latlng_to_cell(c_lat + 0.03, c_lon + 0.03, 6)
    now = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])

    def _app_row(
        year: int, cell: str, prod: str, layer: str, val: float, obs_dt: date | None = None
    ) -> dict[str, object]:
        return {
            "shard_id": shard.shard_id,
            "year": year,
            "lc_source_year": year,
            "h3_cell_sk": int(h3.str_to_int(cell)),
            "h3_index": cell,
            "obs_date": obs_dt or (date(year, 2, 15) if year == 2000 else date(year, 1, 1)),
            "product_id": prod,
            "layer_name": layer,
            "value_raw": val,
            "slope_deg_raw": 2.0,
            "aspect_deg_raw": 90.0,
            "ingestion_id": f"app-{year}-{prod}",
            "ingested_at_utc": now,
            "source_api": "APPEEARS",
            "source_endpoint": "stub://appeears",
            "source_product": prod,
            "processing_tier": "STATIC",
            "partition_key": f"shard_id={shard.shard_id}/year={year}",
            "payload_checksum_sha256": f"chk-{year}-{prod}",
            "raw_blob_uri": None,
        }

    app_rows = [
        _app_row(2000, cell_valid, "NASADEM_HGT.001", "NASADEM_HGT", 500.0),
        _app_row(
            2000,
            cell_invalid,
            "NASADEM_HGT.001",
            "NASADEM_HGT",
            300.0,
            obs_dt=date(9999, 12, 31),
        ),
        _app_row(2024, cell_valid, "MCD12Q1.061", "LC_Type1", 9.0),
        _app_row(2025, cell_valid, "MCD12Q1.061", "LC_Type1", 9.0),
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(app_rows, schema=arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)).lazy(),
        "bronze_appeears_rasters",
        ["shard_id", "year"],
        BRONZE_APPEEARS_ARROW_SCHEMA,
        "seed-app",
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
        logger=StructlogTelemetryLogger(),
        metrics=InMemoryMetricsCollector(),
        shards=[shard],
    )
    summary = silver_uc.execute(
        CleanRequest(
            start_date=date(2024, 1, 1),
            end_date=date(2025, 12, 31),
            shard_ids=(shard.shard_id,),
            datasets=("land",),
            run_id="clean-multi-yr",
        )
    )
    assert summary.units_succeeded == 2
    assert summary.total_quarantined_rows == 1
    land_years = set(
        silver_repo.scan("silver_land_context", expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA)
        .select("year")
        .collect()["year"]
        .to_list()
    )
    assert land_years == {2024, 2025}

    q_files = list(
        (lakehouse_dirs["quarantine"] / "dataset=silver_land_context").rglob("*.parquet")
    )
    assert len(q_files) == 1
    q_df = pl.read_parquet(q_files[0])
    assert q_df.height == 1
    assert q_df["year"].item() == 2000


class _FailingSilverUseCase(SilverCleaningUseCase):
    def execute(self, request: CleanRequest) -> LayerExecutionSummary:
        return LayerExecutionSummary(
            layer="silver",
            units_succeeded=0,
            units_failed=1,
            units_skipped=0,
            total_rows_written=0,
            duration_seconds=0.0,
            errors=("simulated silver error",),
        )


@pytest.mark.asyncio
async def test_reconciler_failure_does_not_advance_sp_watermark_and_runner_handles_partial_failure(
    lakehouse_dirs: dict[str, Path],
) -> None:
    with pytest.raises(ValueError):
        HarmonizeRequest(start_date=date(2025, 9, 10), end_date=date(2025, 9, 1))

    shard = _shard_fixture()
    sensors = _sensors_fixture()
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    avail = _StubAvailability({"MODIS_SP": date(2025, 9, 4), "VIIRS_NOAA20_SP": date(2025, 9, 4)})
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    planner = PartitionPlanner(
        _StubTileResolver(), merra2_lag_days=1, appeears_products=("MCD12Q1.061",)
    )
    extractors: dict[SourceAPI, DataExtractorPort] = {
        SourceAPI.FIRMS: _FailingFirmsExtractor(date(2025, 9, 6)),
        SourceAPI.POWER: _StubExtractor(SourceAPI.POWER),
        SourceAPI.ORNL_MODIS: _StubExtractor(SourceAPI.ORNL_MODIS),
        SourceAPI.CMR_LPDAAC: _StubExtractor(SourceAPI.CMR_LPDAAC),
        SourceAPI.APPEEARS: _StubExtractor(SourceAPI.APPEEARS),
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
            shards=[shard],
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
            shards=[shard],
        )
        gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo)
        gold_harm = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
            clustering_strategy=STDBSCANEventStrategy(),
        )
        runner = PipelineRunner(
            gold_dimensions=gold_dims,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_harmonization=gold_harm,
            watermark_service=watermarks,
            shards=[shard],
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )
        # 1. Partial failure inside PipelineRunner (fail_fast=False) returns succeeded=False
        partial_report = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 10),
                shard_ids=(shard.shard_id,),
                run_id="runner-partial",
            ),
            today=date(2025, 9, 12),
        )
        assert partial_report.succeeded is False
        assert partial_report.bronze.units_failed >= 1

        # 2. Succeed on 09-01..05, verify cutoff date filtering, then fail Silver in reconciler
        ok_report = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 1),
                end_date=date(2025, 9, 5),
                shard_ids=(shard.shard_id,),
                run_id="runner-ok",
            ),
            today=date(2025, 9, 10),
        )
        assert ok_report.succeeded is True
        wm_ok = checkpoints.get_watermark(SensorFamily.VIIRS, shard.shard_id)
        assert wm_ok is not None and wm_ok.sp_finalized_watermark == date(2025, 9, 2)

        # Cutoff before NRT detections excludes 2025-09-03..05 from Gold facts
        det_rows = gold_harm.build_partition(
            shard.shard_id,
            2025,
            9,
            {"MODIS": date(2025, 9, 2), "VIIRS": date(2025, 9, 2)},
            date(2025, 9, 2),
            "cutoff-check",
        ).det_rows
        gold_det_dates = (
            gold_repo.scan(
                "fact_fire_detections",
                expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
            )
            .select("date_key")
            .collect()["date_key"]
            .to_list()
        )
        assert det_rows >= 0
        assert all(dk <= 20250902 for dk in gold_det_dates)

        # Fail Silver inside SpBackfillReconciler -> SP watermark must stay at 2025-09-02
        avail.sp_dates["MODIS_SP"] = date(2025, 9, 8)
        avail.sp_dates["VIIRS_NOAA20_SP"] = date(2025, 9, 8)
        failing_silver = _FailingSilverUseCase(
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
            shards=[shard],
        )
        reconciler = SpBackfillReconcilerUseCase(
            watermark_service=watermarks,
            checkpoint_store=checkpoints,
            bronze_ingestion=bronze_uc,
            silver_cleaning=failing_silver,
            gold_dimensions=gold_dims,
            gold_harmonization=gold_harm,
            shards=[shard],
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )
        rec_fail = await reconciler.reconcile(
            ReconcileSPRequest(
                shard_ids=(shard.shard_id,),
                lookback_days=30,
                as_of_date=date(2025, 9, 6),
                run_id="rec-abort",
            )
        )
        assert rec_fail.units_failed == 1
        wm_after_abort = checkpoints.get_watermark(SensorFamily.VIIRS, shard.shard_id)
        assert wm_after_abort is not None and wm_after_abort.sp_finalized_watermark == date(
            2025, 9, 2
        )


def test_gold_dimension_builder_guards_res5_parent_expressions(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _shard_fixture()
    sensors = _sensors_fixture()
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])

    builder = GoldDimensionBuilderUseCase(silver_repo, gold_repo, grid_resolution=5)
    builder.seed_conformed_dimensions([shard], sensors, 2025, 2025, "run-seed-res5")

    h3_df = gold_repo.scan(
        "dim_h3_cell", expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA
    ).collect()
    assert h3_df.height >= 2
    assert h3_df.filter(pl.col("h3_cell_sk") == SENTINEL_H3_SK).height == 1

    valid_rows = h3_df.filter(pl.col("h3_cell_sk") != SENTINEL_H3_SK)
    assert valid_rows.height >= 1
    assert set(valid_rows["grid_resolution"].to_list()) == {5}
    assert set(valid_rows["h3_index_res6_parent"].to_list()) == {"0"}
    assert valid_rows["h3_index_res5_parent"].to_list() == valid_rows["h3_index"].to_list()
