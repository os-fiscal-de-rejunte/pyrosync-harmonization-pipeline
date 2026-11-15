"""End-to-end Gold Star/Snowflake schema, PK/FK, cross-year, and SP backfill contract tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import h3
import polars as pl
import pytest

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import CleanRequest, ReconcileSPRequest
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.application.use_cases.sp_backfill_reconciler import SpBackfillReconcilerUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    GOLD_DIMENSION_PKS,
    SENTINEL_END_DATE,
    SENTINEL_H3_SK,
    SENTINEL_INT_KEY,
    SENTINEL_SHARD_ID,
    SENTINEL_STR_KEY,
    find_orphaned_foreign_keys,
    has_unique_primary_key,
)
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

_GOLD_DIM_SCHEMAS = {
    "dim_date": GOLD_DIM_DATE_ARROW_SCHEMA,
    "dim_h3_cell": GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    "dim_merra2_grid": GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    "dim_sensor": GOLD_DIM_SENSOR_ARROW_SCHEMA,
    "dim_observation_mask": GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    "dim_weather": GOLD_DIM_WEATHER_ARROW_SCHEMA,
    "dim_vegetation_land": GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    "dim_fire_event": GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
}


def _contract_shards() -> list[SpatialShardSpec]:
    return [
        SpatialShardSpec(
            shard_id="shard_north",
            shard_resolution=1,
            center_lat=-8.11,
            center_lon=-46.11,
            span=GeoSpan(west=-46.20, south=-8.20, east=-46.02, north=-8.02),
            neighbor_shard_ids=(),
            intersecting_tile_ids=("h13v09",),
            is_land_bearing=True,
            is_polar_ice=False,
        ),
        SpatialShardSpec(
            shard_id="shard_south",
            shard_resolution=1,
            center_lat=-14.11,
            center_lon=-48.11,
            span=GeoSpan(west=-48.20, south=-14.20, east=-48.02, north=-14.02),
            neighbor_shard_ids=(),
            intersecting_tile_ids=("h13v10",),
            is_land_bearing=True,
            is_polar_ice=False,
        ),
    ]


def _contract_sensors() -> list[SensorSpec]:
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
            epochs=(SensorEpoch("10:30", False, date(2000, 1, 1)),),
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
            epochs=(SensorEpoch("13:30", False, date(2017, 11, 18)),),
            cmr_gridded_short_name="VNP14A1",
        ),
    ]


def _firms_bronze_row(
    shard: SpatialShardSpec,
    lat: float,
    lon: float,
    acq_date: date,
    acq_time: str,
    satellite: str,
    instrument: str,
    tier: ProcessingTier,
    frp: float,
) -> dict[str, object]:
    prod = f"MODIS_{tier.value}" if instrument == "MODIS" else f"VIIRS_NOAA20_{tier.value}"
    return {
        "shard_id": shard.shard_id,
        "year": acq_date.year,
        "month": acq_date.month,
        "latitude": lat,
        "longitude": lon,
        "bright_mir_raw_k": 342.0,
        "bright_tir_raw_k": 296.0,
        "scan": 1.0 if instrument == "MODIS" else 0.4,
        "track": 1.0 if instrument == "MODIS" else 0.4,
        "acq_date": acq_date.isoformat(),
        "acq_time": acq_time,
        "satellite": satellite,
        "instrument": instrument,
        "confidence_raw": "88",
        "version": f"6.1{tier.value}",
        "frp": frp,
        "daynight": "N" if int(acq_time) < 600 or int(acq_time) > 1900 else "D",
        "type_raw": 0,
        "ingestion_id": f"seed-{acq_date}-{acq_time}-{tier.value}",
        "ingested_at_utc": datetime(2025, 1, 5, 0, 0, tzinfo=UTC)
        + timedelta(days=1 if tier == ProcessingTier.SP else 0),
        "source_api": "FIRMS",
        "source_endpoint": "seed://firms",
        "source_product": prod,
        "processing_tier": tier.value,
        "partition_key": (f"shard_id={shard.shard_id}/year={acq_date.year}/month={acq_date.month}"),
        "payload_checksum_sha256": f"chk-{shard.shard_id}-{acq_date}-{acq_time}",
        "raw_blob_uri": None,
    }


def _assert_all_gold_contracts(gold_repo: AtomicPartitionedParquetRepository) -> None:
    # 1. Global PK uniqueness + single-copy sentinel across ALL 8 Gold dimensions
    expected_sentinels: dict[str, tuple[str, object]] = {
        "dim_date": ("date_key", SENTINEL_INT_KEY),
        "dim_h3_cell": ("h3_cell_sk", SENTINEL_H3_SK),
        "dim_merra2_grid": ("merra2_cell_key", SENTINEL_INT_KEY),
        "dim_sensor": ("sensor_key", SENTINEL_INT_KEY),
        "dim_observation_mask": ("obs_mask_key", SENTINEL_INT_KEY),
        "dim_weather": ("weather_key", SENTINEL_INT_KEY),
        "dim_vegetation_land": ("veg_land_key", SENTINEL_INT_KEY),
        "dim_fire_event": ("fire_event_key", SENTINEL_STR_KEY),
    }

    dim_lfs: dict[str, pl.LazyFrame] = {}
    for dim_name, pk_col in GOLD_DIMENSION_PKS.items():
        lf = gold_repo.scan(dim_name, expected_arrow_schema=_GOLD_DIM_SCHEMAS[dim_name])
        dim_lfs[dim_name] = lf
        df = lf.collect()
        assert has_unique_primary_key(df, pk_col), f"Duplicate PK in {dim_name}.{pk_col}"
        s_col, s_val = expected_sentinels[dim_name]
        assert df.filter(pl.col(s_col) == s_val).height == 1, f"Sentinel count != 1 in {dim_name}"

    fact_det_lf = gold_repo.scan(
        "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
    )
    fact_grid_lf = gold_repo.scan(
        "fact_grid_daily_fire_state", expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA
    )

    # 2. Zero orphaned FKs across all 7 FKs on fact_fire_detections
    det_fk_checks = [
        ("date_key", "dim_date", "date_key"),
        ("h3_cell_sk", "dim_h3_cell", "h3_cell_sk"),
        ("sensor_key", "dim_sensor", "sensor_key"),
        ("obs_mask_key", "dim_observation_mask", "obs_mask_key"),
        ("weather_key", "dim_weather", "weather_key"),
        ("veg_land_key", "dim_vegetation_land", "veg_land_key"),
        ("fire_event_key", "dim_fire_event", "fire_event_key"),
    ]
    for fk_col, dim_name, pk_col in det_fk_checks:
        orphans = find_orphaned_foreign_keys(fact_det_lf, dim_lfs[dim_name], fk_col, pk_col)
        assert orphans.height == 0, f"Orphaned {fk_col} -> {dim_name}.{pk_col}: {orphans}"

    # 3. Zero orphaned FKs across all 5 FKs on fact_grid_daily_fire_state
    grid_fk_checks = [
        ("date_key", "dim_date", "date_key"),
        ("h3_cell_sk", "dim_h3_cell", "h3_cell_sk"),
        ("dominant_obs_mask_key", "dim_observation_mask", "obs_mask_key"),
        ("weather_key", "dim_weather", "weather_key"),
        ("veg_land_key", "dim_vegetation_land", "veg_land_key"),
    ]
    for fk_col, dim_name, pk_col in grid_fk_checks:
        orphans = find_orphaned_foreign_keys(fact_grid_lf, dim_lfs[dim_name], fk_col, pk_col)
        assert orphans.height == 0, f"Orphaned {fk_col} -> {dim_name}.{pk_col}: {orphans}"

    # 4. Snowflake integrity (dim_h3_cell -> dim_merra2_grid, dim_weather -> dim_merra2_grid)
    assert (
        find_orphaned_foreign_keys(
            dim_lfs["dim_h3_cell"], dim_lfs["dim_merra2_grid"], "merra2_cell_key", "merra2_cell_key"
        ).height
        == 0
    )
    assert (
        find_orphaned_foreign_keys(
            dim_lfs["dim_weather"], dim_lfs["dim_merra2_grid"], "merra2_cell_key", "merra2_cell_key"
        ).height
        == 0
    )
    assert (
        find_orphaned_foreign_keys(
            dim_lfs["dim_vegetation_land"], dim_lfs["dim_h3_cell"], "h3_cell_sk", "h3_cell_sk"
        ).height
        == 0
    )


class _BackfillTileResolver(SpatialTileResolverPort):
    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        return ("h13v10",)


class _BackfillAvailability(DataAvailabilityPort):
    def __init__(self, sp_dates: dict[str, date]) -> None:
        self.sp_dates = dict(sp_dates)

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return dict(self.sp_dates)


class _BackfillExtractor(DataExtractorPort):
    """Returns 0 detections on FIRMS SP backfill for Jan 2025 so stale NRT rows retire."""

    def __init__(self, api: SourceAPI, shards: list[SpatialShardSpec]) -> None:
        self._api = api
        self._shards_by_id = {s.shard_id: s for s in shards}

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
        now = datetime(2025, 1, 10, 0, 0, tzinfo=UTC)
        c_lat, c_lon = shard.primary_bbox.center

        if self._api == SourceAPI.FIRMS:
            # All 2025-01 FIRMS detections turn out to be NRT false alarms -> 0 SP rows!
            schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
            rows: list[dict[str, object]] = []
            if window.start.year == 2024:
                rows = [
                    _firms_bronze_row(
                        shard,
                        c_lat,
                        c_lon,
                        date(2024, 12, 31),
                        "2200",
                        "NOAA-20",
                        "VIIRS",
                        ProcessingTier.SP,
                        42.0,
                    )
                ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                IngestionAudit(
                    "bf-f", now, SourceAPI.FIRMS, "seed://bf", product, tier, part_key, "h1"
                ),
            )

        if self._api == SourceAPI.POWER:
            schema = arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
            g_lat = round(c_lat / 0.5) * 0.5
            g_lon = round(c_lon / 0.625) * 0.625
            rows = [
                {
                    "shard_id": shard.shard_id,
                    "year": window.start.year,
                    "month": window.start.month,
                    "merra2_lat": g_lat,
                    "merra2_lon": g_lon,
                    "obs_date_yyyymmdd": window.start.strftime("%Y%m%d"),
                    "t2m_raw": 29.0,
                    "rh2m_raw": 35.0,
                    "ws10m_raw": 3.0,
                    "wd10m_raw": 100.0,
                    "prectotcorr_raw": 0.0,
                    "gwettop_raw": 0.25,
                    "gwetroot_raw": 0.30,
                    "ingestion_id": "bf-p",
                    "ingested_at_utc": now,
                    "source_api": "POWER",
                    "source_endpoint": "seed://bf",
                    "source_product": product,
                    "processing_tier": tier.value,
                    "partition_key": part_key,
                    "payload_checksum_sha256": "h2",
                    "raw_blob_uri": None,
                }
            ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                IngestionAudit(
                    "bf-p", now, SourceAPI.POWER, "seed://bf", product, tier, part_key, "h2"
                ),
            )

        schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
        sensor_code = "MODIS_TERRA" if self._api == SourceAPI.ORNL_MODIS else "VIIRS_NOAA20"
        rows = [
            {
                "shard_id": shard.shard_id,
                "year": window.start.year,
                "month": window.start.month,
                "obs_date": window.start,
                "sensor_code": sensor_code,
                "latitude": c_lat,
                "longitude": c_lon,
                "fire_mask_code": 5,
                "qa_raw": 0b10 if self._api == SourceAPI.CMR_LPDAAC else 0b01,
                "max_frp_raw": None,
                "ingestion_id": "bf-m",
                "ingested_at_utc": now,
                "source_api": self._api.value,
                "source_endpoint": "seed://bf",
                "source_product": product,
                "processing_tier": tier.value,
                "partition_key": part_key,
                "payload_checksum_sha256": "h3",
                "raw_blob_uri": None,
            }
        ]
        return (
            pl.DataFrame(rows, schema=schema).lazy(),
            IngestionAudit("bf-m", now, self._api, "seed://bf", product, tier, part_key, "h3"),
        )


@pytest.mark.asyncio
async def test_gold_star_snowflake_multi_shard_cross_year_and_zero_row_sp_backfill(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shards = _contract_shards()
    sensors = _contract_sensors()
    s_north, s_south = shards
    now = datetime(2025, 1, 5, 12, 0, tzinfo=UTC)

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")

    silver_firms = SilverFirmsTransformer()
    silver_masks = SilverMasksTransformer()
    silver_weather = SilverWeatherTransformer()

    # Seed Silver FIRMS across TWO shards, TWO months, and cross-year boundary (2024-12 -> 2025-01)
    n_lat, n_lon = s_north.primary_bbox.center
    s_lat, s_lon = s_south.primary_bbox.center
    firms_bronze_rows = [
        # s_north 2024-12 SP cluster (2 detections within 1h) + 1 isolated singleton
        _firms_bronze_row(
            s_north,
            n_lat,
            n_lon,
            date(2024, 12, 31),
            "2200",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.SP,
            42.0,
        ),
        _firms_bronze_row(
            s_north,
            n_lat + 0.002,
            n_lon + 0.002,
            date(2024, 12, 31),
            "2230",
            "Terra",
            "MODIS",
            ProcessingTier.SP,
            65.0,
        ),
        _firms_bronze_row(
            s_north,
            n_lat,
            n_lon,
            date(2024, 12, 10),
            "1400",
            "Terra",
            "MODIS",
            ProcessingTier.SP,
            20.0,
        ),
        # s_north 2025-01 NRT continuation within 24h halo of 2024-12-31 cluster
        _firms_bronze_row(
            s_north,
            n_lat + 0.001,
            n_lon + 0.001,
            date(2025, 1, 1),
            "0200",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.NRT,
            51.0,
        ),
        # s_south 2025-01 NRT-only false-alarm cluster (2 detections on 2025-01-02)
        _firms_bronze_row(
            s_south,
            s_lat,
            s_lon,
            date(2025, 1, 2),
            "1300",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.NRT,
            30.0,
        ),
        _firms_bronze_row(
            s_south,
            s_lat + 0.002,
            s_lon + 0.002,
            date(2025, 1, 2),
            "1330",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.NRT,
            35.0,
        ),
    ]
    bronze_firms_lf = pl.DataFrame(
        firms_bronze_rows, schema=arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
    ).lazy()
    valid_firms, _ = silver_firms.transform(bronze_firms_lf, "init")
    silver_repo.write_partitioned_atomic(
        valid_firms,
        "silver_firms_detections",
        ["shard_id", "year", "month"],
        SILVER_FIRMS_ARROW_SCHEMA,
        "init",
        replace_partitions=True,
        target_partitions=[
            ("shard_north", 2024, 12),
            ("shard_north", 2025, 1),
            ("shard_south", 2024, 12),
            ("shard_south", 2025, 1),
        ],
    )

    # Seed Silver masks (clear land + cloud) across shards/months
    mask_schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    mask_rows = []
    for shard in shards:
        c_lat, c_lon = shard.primary_bbox.center
        for obs_dt, fmask in [
            (date(2024, 12, 31), 8),
            (date(2025, 1, 1), 5),
            (date(2025, 1, 2), 4),
        ]:
            mask_rows.append(
                {
                    "shard_id": shard.shard_id,
                    "year": obs_dt.year,
                    "month": obs_dt.month,
                    "obs_date": obs_dt,
                    "sensor_code": "VIIRS_NOAA20",
                    "latitude": c_lat,
                    "longitude": c_lon,
                    "fire_mask_code": fmask,
                    "qa_raw": 0b10 if fmask != 4 else 0b10 | (1 << 20),
                    "max_frp_raw": 40.0 if fmask == 8 else None,
                    "ingestion_id": "m1",
                    "ingested_at_utc": now,
                    "source_api": "CMR_LPDAAC",
                    "source_endpoint": "seed://cmr",
                    "source_product": "VNP14A1",
                    "processing_tier": "SP",
                    "partition_key": (
                        f"shard_id={shard.shard_id}/year={obs_dt.year}/month={obs_dt.month}"
                    ),
                    "payload_checksum_sha256": "cm",
                    "raw_blob_uri": None,
                }
            )
    valid_masks, _ = silver_masks.transform(
        pl.DataFrame(mask_rows, schema=mask_schema).lazy(), "init"
    )
    silver_repo.write_partitioned_atomic(
        valid_masks,
        "silver_observation_masks",
        ["shard_id", "year", "month"],
        SILVER_MASKS_ARROW_SCHEMA,
        "init",
    )

    # Seed Silver weather across shards & months
    pwr_rows = []
    for shard in shards:
        c_lat, c_lon = shard.primary_bbox.center
        g_lat = round(c_lat / 0.5) * 0.5
        g_lon = round(c_lon / 0.625) * 0.625
        for obs_dt in [date(2024, 12, 31), date(2025, 1, 1), date(2025, 1, 2)]:
            pwr_rows.append(
                {
                    "shard_id": shard.shard_id,
                    "year": obs_dt.year,
                    "month": obs_dt.month,
                    "merra2_lat": g_lat,
                    "merra2_lon": g_lon,
                    "obs_date_yyyymmdd": obs_dt.strftime("%Y%m%d"),
                    "t2m_raw": 32.0,
                    "rh2m_raw": 25.0,
                    "ws10m_raw": 5.0,
                    "wd10m_raw": 100.0,
                    "prectotcorr_raw": 0.0,
                    "gwettop_raw": 0.2,
                    "gwetroot_raw": 0.3,
                    "ingestion_id": "p1",
                    "ingested_at_utc": now,
                    "source_api": "POWER",
                    "source_endpoint": "seed://power",
                    "source_product": "POWER_MERRA2",
                    "processing_tier": "REANALYSIS",
                    "partition_key": (
                        f"shard_id={shard.shard_id}/year={obs_dt.year}/month={obs_dt.month}"
                    ),
                    "payload_checksum_sha256": "cp",
                    "raw_blob_uri": None,
                }
            )
    valid_pwr, _ = silver_weather.transform(
        pl.DataFrame(pwr_rows, schema=arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)).lazy(),
        "init",
    )
    silver_repo.write_partitioned_atomic(
        valid_pwr,
        "silver_meteorology_daily",
        ["shard_id", "year", "month"],
        SILVER_WEATHER_ARROW_SCHEMA,
        "init",
    )

    # Seed full-year Silver land SCD2 (2024 Feb + Nov intervals, and 2025 Jan)
    land_schema = arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
    land_rows = []
    for shard in shards:
        c_lat, c_lon = shard.primary_bbox.center
        cell_str = h3.latlng_to_cell(c_lat, c_lon, 6)
        cell_sk = int(h3.str_to_int(cell_str))
        land_rows.extend(
            [
                {
                    "h3_cell_sk": cell_sk,
                    "h3_index": cell_str,
                    "shard_id": shard.shard_id,
                    "year": 2024,
                    "lc_source_year": 2024,
                    "valid_from_date": date(2024, 2, 1),
                    "valid_to_date": date(2024, 11, 1),
                    "lc_type1_igbp_code": 9,
                    "ndvi_16d": 0.60,
                    "evi_16d": 0.40,
                    "percent_tree_cover": 20.0,
                    "percent_non_tree_veg": 50.0,
                    "elevation_m": 400.0,
                    "slope_deg": 2.0,
                    "aspect_deg": 100.0,
                    "static_water_mask": False,
                    "ingestion_id": "l1",
                    "ingested_at_utc": now,
                },
                {
                    "h3_cell_sk": cell_sk,
                    "h3_index": cell_str,
                    "shard_id": shard.shard_id,
                    "year": 2024,
                    "lc_source_year": 2024,
                    "valid_from_date": date(2024, 11, 1),
                    "valid_to_date": SENTINEL_END_DATE,
                    "lc_type1_igbp_code": 9,
                    "ndvi_16d": 0.35,
                    "evi_16d": 0.22,
                    "percent_tree_cover": 20.0,
                    "percent_non_tree_veg": 50.0,
                    "elevation_m": 400.0,
                    "slope_deg": 2.0,
                    "aspect_deg": 100.0,
                    "static_water_mask": False,
                    "ingestion_id": "l2",
                    "ingested_at_utc": now,
                },
                {
                    "h3_cell_sk": cell_sk,
                    "h3_index": cell_str,
                    "shard_id": shard.shard_id,
                    "year": 2025,
                    "lc_source_year": 2025,
                    "valid_from_date": date(2025, 1, 1),
                    "valid_to_date": SENTINEL_END_DATE,
                    "lc_type1_igbp_code": 8,
                    "ndvi_16d": 0.50,
                    "evi_16d": 0.30,
                    "percent_tree_cover": 35.0,
                    "percent_non_tree_veg": 40.0,
                    "elevation_m": 400.0,
                    "slope_deg": 2.0,
                    "aspect_deg": 100.0,
                    "static_water_mask": False,
                    "ingestion_id": "l3",
                    "ingested_at_utc": now,
                },
            ]
        )
    silver_repo.write_partitioned_atomic(
        pl.DataFrame(land_rows, schema=land_schema).lazy(),
        "silver_land_context",
        ["shard_id", "year"],
        SILVER_LAND_ARROW_SCHEMA,
        "init",
    )

    gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo)
    gold_dims.seed_conformed_dimensions(shards, sensors, 2024, 2025, "seed-1")
    # Deliberately repeat seeding to guarantee idempotent single-copy sentinels across runs
    gold_dims.seed_conformed_dimensions(shards, sensors, 2024, 2025, "seed-2")

    gold_harm = GoldHarmonizationUseCase(
        silver_repo=silver_repo,
        gold_repo=gold_repo,
        temporal_strategy=WatermarkSupersedingStrategy(),
        spatial_grid_strategy=H3HexGridStrategy(),
        frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
        clustering_strategy=STDBSCANEventStrategy(
            eps_spatial_m=10_000.0, eps_temporal_hours=24.0, min_samples=2
        ),
    )

    sp_cutoffs_phase1 = {"MODIS": date(2024, 12, 31), "VIIRS": date(2024, 12, 31)}
    for shard in shards:
        for yr, mo in [(2024, 12), (2025, 1)]:
            gold_dims.build_partition_dimensions(shard.shard_id, yr, mo, "build-1")
            gold_harm.build_partition(
                shard.shard_id, yr, mo, sp_cutoffs_phase1, date(2025, 1, 3), "build-1"
            )

    _assert_all_gold_contracts(gold_repo)

    # Verify full-year dim_vegetation_land retained Feb 2024 row when Dec 2024 ran
    veg_2024 = (
        gold_repo.scan(
            "dim_vegetation_land",
            filters=(pl.col("shard_id") == "shard_north") & (pl.col("year") == 2024),
            expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        )
        .sort("valid_from_date")
        .collect()
    )
    assert veg_2024["valid_from_date"].to_list() == [date(2024, 2, 1), date(2024, 11, 1)]

    # Verify cross-year dim_fire_event inheritance: 2025-01-01 joins the 2024 event
    det_north = (
        gold_repo.scan(
            "fact_fire_detections",
            filters=pl.col("shard_id") == "shard_north",
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        )
        .select(["year", "fire_event_key"])
        .collect()
    )
    dec_events = det_north.filter(
        (pl.col("year") == 2024) & (pl.col("fire_event_key") != SENTINEL_STR_KEY)
    )["fire_event_key"].to_list()
    jan_events = det_north.filter(pl.col("year") == 2025)["fire_event_key"].to_list()
    assert len(set(dec_events)) == 1
    assert jan_events == [dec_events[0]]
    # Singleton 2024-12-10 detection maps to sentinel "-1"
    assert SENTINEL_STR_KEY in det_north.filter(pl.col("year") == 2024)["fire_event_key"].to_list()

    events_north = (
        gold_repo.scan(
            "dim_fire_event",
            filters=pl.col("shard_id") == "shard_north",
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        )
        .select(
            ["fire_event_key", "year", "detection_count", "observed_by_modis", "observed_by_viirs"]
        )
        .collect()
    )
    assert events_north.height == 1
    assert events_north["year"].item() == 2024
    assert events_north["detection_count"].item() == 3  # 2 in Dec + 1 in Jan
    assert events_north["observed_by_modis"].item() is True
    assert events_north["observed_by_viirs"].item() is True

    # Confirm s_south initially has the NRT-only event in 2025
    assert (
        gold_repo.scan(
            "dim_fire_event",
            filters=pl.col("shard_id") == "shard_south",
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        )
        .collect()
        .height
        == 1
    )

    # Seed watermarks as of 2024-12-31, then advance SP to 2025-01-03 with 0 SP detections
    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
    avail = _BackfillAvailability(
        {"MODIS_SP": date(2025, 1, 5), "VIIRS_NOAA20_SP": date(2025, 1, 5)}
    )
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    for shard in shards:
        for fam in (SensorFamily.MODIS, SensorFamily.VIIRS):
            watermarks.advance_watermark(fam, shard.shard_id, sp_finalized=date(2024, 12, 31))

    extractors: dict[SourceAPI, DataExtractorPort] = {
        SourceAPI.FIRMS: _BackfillExtractor(SourceAPI.FIRMS, shards),
        SourceAPI.POWER: _BackfillExtractor(SourceAPI.POWER, shards),
        SourceAPI.ORNL_MODIS: _BackfillExtractor(SourceAPI.ORNL_MODIS, shards),
        SourceAPI.CMR_LPDAAC: _BackfillExtractor(SourceAPI.CMR_LPDAAC, shards),
    }
    planner = PartitionPlanner(_BackfillTileResolver(), merra2_lag_days=1)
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
                "firms": silver_firms,
                "masks": silver_masks,
                "weather": silver_weather,
                "land": SilverLandTransformer(),
            },
            logger=logger,
            metrics=metrics,
            shards=shards,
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
        rec_summary = await reconciler.reconcile(
            ReconcileSPRequest(as_of_date=date(2025, 1, 3), run_id="reconcile-zero-sp")
        )
        assert rec_summary.units_succeeded == 2

    # 1. Stale NRT detections for 2025-01 in BOTH shards must be cleanly retired (0 rows)
    det_2025 = gold_repo.scan(
        "fact_fire_detections",
        filters=pl.col("year") == 2025,
        expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    ).collect()
    assert det_2025.height == 0

    # 2. Ghost NRT-only event in s_south must be completely retired from dim_fire_event!
    south_events = gold_repo.scan(
        "dim_fire_event",
        filters=pl.col("shard_id") == "shard_south",
        expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    ).collect()
    assert south_events.height == 0

    # 3. s_north cross-year event shrinks cleanly back to its 2 surviving 2024-12 detections
    north_events_after = (
        gold_repo.scan(
            "dim_fire_event",
            filters=pl.col("shard_id") == "shard_north",
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        )
        .select(["fire_event_key", "detection_count"])
        .collect()
    )
    assert north_events_after["detection_count"].item() == 2

    # 4. Global sentinel row survives untouched & all 8 PKs + all 7/5 fact FKs remain 100% valid
    sentinel_events = gold_repo.scan(
        "dim_fire_event",
        filters=pl.col("shard_id") == SENTINEL_SHARD_ID,
        expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    ).collect()
    assert sentinel_events.height == 1
    _assert_all_gold_contracts(gold_repo)


class _SubMonthBackfillExtractor(DataExtractorPort):
    """Returns deterministic SP backfill rows ONLY inside the requested 2025-01-06..12 window."""

    def __init__(
        self,
        api: SourceAPI,
        shard: SpatialShardSpec,
        lat_a: float,
        lon_a: float,
        lat_b: float,
        lon_b: float,
    ) -> None:
        self._api = api
        self._shard = shard
        self._lat_a = lat_a
        self._lon_a = lon_a
        self._lat_b = lat_b
        self._lon_b = lon_b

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
        now = datetime(2025, 1, 14, 12, 0, tzinfo=UTC)
        if self._api == SourceAPI.FIRMS:
            schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
            rows: list[dict[str, object]] = []
            if window.start <= date(2025, 1, 9) <= window.end:
                if "MODIS" in product:
                    rows.append(
                        _firms_bronze_row(
                            shard,
                            self._lat_b,
                            self._lon_b,
                            date(2025, 1, 9),
                            "1330",
                            "Terra",
                            "MODIS",
                            ProcessingTier.SP,
                            55.0,
                        )
                    )
                else:
                    rows.append(
                        _firms_bronze_row(
                            shard,
                            self._lat_a,
                            self._lon_a,
                            date(2025, 1, 9),
                            "1600",
                            "NOAA-20",
                            "VIIRS",
                            ProcessingTier.SP,
                            38.0,
                        )
                    )
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                IngestionAudit(
                    "sm-f", now, SourceAPI.FIRMS, "seed://sm", product, tier, part_key, "s1"
                ),
            )

        if self._api == SourceAPI.POWER:
            schema = arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
            g_lat = round(self._lat_a / 0.5) * 0.5
            g_lon = round(self._lon_a / 0.625) * 0.625
            rows = [
                {
                    "shard_id": shard.shard_id,
                    "year": window.start.year,
                    "month": window.start.month,
                    "merra2_lat": g_lat,
                    "merra2_lon": g_lon,
                    "obs_date_yyyymmdd": date(2025, 1, 9).strftime("%Y%m%d"),
                    "t2m_raw": 33.0,
                    "rh2m_raw": 24.0,
                    "ws10m_raw": 5.5,
                    "wd10m_raw": 115.0,
                    "prectotcorr_raw": 0.0,
                    "gwettop_raw": 0.2,
                    "gwetroot_raw": 0.3,
                    "ingestion_id": "sm-p",
                    "ingested_at_utc": now,
                    "source_api": "POWER",
                    "source_endpoint": "seed://sm",
                    "source_product": product,
                    "processing_tier": tier.value,
                    "partition_key": part_key,
                    "payload_checksum_sha256": "s2",
                    "raw_blob_uri": None,
                }
            ]
            return (
                pl.DataFrame(rows, schema=schema).lazy(),
                IngestionAudit(
                    "sm-p", now, SourceAPI.POWER, "seed://sm", product, tier, part_key, "s2"
                ),
            )

        schema = arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
        sensor_code = "MODIS_TERRA" if self._api == SourceAPI.ORNL_MODIS else "VIIRS_NOAA20"
        rows = [
            {
                "shard_id": shard.shard_id,
                "year": window.start.year,
                "month": window.start.month,
                "obs_date": date(2025, 1, 9),
                "sensor_code": sensor_code,
                "latitude": self._lat_a,
                "longitude": self._lon_a,
                "fire_mask_code": 8,
                "qa_raw": 0b10 if self._api == SourceAPI.CMR_LPDAAC else 0b01,
                "max_frp_raw": 38.0,
                "ingestion_id": "sm-m",
                "ingested_at_utc": now,
                "source_api": self._api.value,
                "source_endpoint": "seed://sm",
                "source_product": product,
                "processing_tier": tier.value,
                "partition_key": part_key,
                "payload_checksum_sha256": "s3",
                "raw_blob_uri": None,
            }
        ]
        return (
            pl.DataFrame(rows, schema=schema).lazy(),
            IngestionAudit("sm-m", now, self._api, "seed://sm", product, tier, part_key, "s3"),
        )


@pytest.mark.asyncio
async def test_gold_submonth_sp_backfill_preserves_siblings_and_multi_epoch_cell_asof(
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _contract_shards()[0]
    sensors = [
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
            epochs=(
                SensorEpoch("10:30", False, date(2000, 2, 24), date(2022, 3, 31)),
                SensorEpoch("10:30", True, date(2022, 4, 1), None),
            ),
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
            epochs=(SensorEpoch("13:30", False, date(2017, 11, 18)),),
            cmr_gridded_short_name="VNP14A1",
        ),
    ]

    lat_a, lon_a = shard.primary_bbox.center
    lat_b, lon_b = lat_a + 0.06, lon_a + 0.06
    cell_a = h3.latlng_to_cell(lat_a, lon_a, 6)
    cell_b = h3.latlng_to_cell(lat_b, lon_b, 6)
    assert cell_a != cell_b
    sk_a, sk_b = int(h3.str_to_int(cell_a)), int(h3.str_to_int(cell_b))
    now = datetime(2025, 1, 18, 12, 0, tzinfo=UTC)
    part_key = f"shard_id={shard.shard_id}/year=2025/month=1"

    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    quarantine_sink = QuarantineSink(lakehouse_dirs["quarantine"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")

    # Seed Bronze FIRMS across 3 slices: 01-03 (SP), 01-08 (NRT to backfill), 01-16 (trailing NRT)
    bronze_firms = [
        _firms_bronze_row(
            shard,
            lat_a,
            lon_a,
            date(2025, 1, 3),
            "1600",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.SP,
            40.0,
        ),
        _firms_bronze_row(
            shard,
            lat_a,
            lon_a,
            date(2025, 1, 8),
            "1600",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.NRT,
            35.0,
        ),
        _firms_bronze_row(
            shard,
            lat_b,
            lon_b,
            date(2025, 1, 8),
            "1330",
            "Terra",
            "MODIS",
            ProcessingTier.NRT,
            52.0,
        ),
        _firms_bronze_row(
            shard,
            lat_b,
            lon_b,
            date(2025, 1, 16),
            "1600",
            "NOAA-20",
            "VIIRS",
            ProcessingTier.NRT,
            44.0,
        ),
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(bronze_firms, schema=arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)).lazy(),
        "bronze_firms_hotspots",
        ["shard_id", "year", "month"],
        BRONZE_FIRMS_ARROW_SCHEMA,
        "seed-sm",
    )

    # Seed Bronze POWER & Masks covering 01-03, 01-08, 01-16
    g_lat = round(lat_a / 0.5) * 0.5
    g_lon = round(lon_a / 0.625) * 0.625
    pwr_rows = [
        {
            "shard_id": shard.shard_id,
            "year": 2025,
            "month": 1,
            "merra2_lat": g_lat,
            "merra2_lon": g_lon,
            "obs_date_yyyymmdd": dt.strftime("%Y%m%d"),
            "t2m_raw": 31.0,
            "rh2m_raw": 25.0,
            "ws10m_raw": 4.0,
            "wd10m_raw": 110.0,
            "prectotcorr_raw": 0.0,
            "gwettop_raw": 0.2,
            "gwetroot_raw": 0.3,
            "ingestion_id": "seed-p",
            "ingested_at_utc": now,
            "source_api": "POWER",
            "source_endpoint": "seed://sm",
            "source_product": "POWER_MERRA2",
            "processing_tier": "REANALYSIS",
            "partition_key": part_key,
            "payload_checksum_sha256": "cp",
            "raw_blob_uri": None,
        }
        for dt in (date(2025, 1, 3), date(2025, 1, 8), date(2025, 1, 16))
    ]
    bronze_repo.write_partitioned_atomic(
        pl.DataFrame(pwr_rows, schema=arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)).lazy(),
        "bronze_power_daily",
        ["shard_id", "year", "month"],
        BRONZE_POWER_ARROW_SCHEMA,
        "seed-sm",
    )

    for api, ds_name, prod, sensor_code, qa in [
        (SourceAPI.ORNL_MODIS, "bronze_ornl_modis_subsets", "MOD14A1", "MODIS_TERRA", 0b01),
        (SourceAPI.CMR_LPDAAC, "bronze_cmr_viirs_granules", "VNP14A1", "VIIRS_NOAA20", 0b10),
    ]:
        m_rows = [
            {
                "shard_id": shard.shard_id,
                "year": 2025,
                "month": 1,
                "obs_date": dt,
                "sensor_code": sensor_code,
                "latitude": lat_a,
                "longitude": lon_a,
                "fire_mask_code": 8,
                "qa_raw": qa,
                "max_frp_raw": 35.0,
                "ingestion_id": "seed-m",
                "ingested_at_utc": now,
                "source_api": api.value,
                "source_endpoint": "seed://sm",
                "source_product": prod,
                "processing_tier": "SP",
                "partition_key": part_key,
                "payload_checksum_sha256": "cm",
                "raw_blob_uri": None,
            }
            for dt in (date(2025, 1, 3), date(2025, 1, 8), date(2025, 1, 16))
        ]
        bronze_repo.write_partitioned_atomic(
            pl.DataFrame(
                m_rows, schema=arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
            ).lazy(),
            ds_name,
            ["shard_id", "year", "month"],
            BRONZE_MASK_PIXELS_ARROW_SCHEMA,
            "seed-sm",
        )

    # Seed multi-cell Silver land SCD2 rows directly
    land_rows = [
        {
            "h3_cell_sk": sk_a,
            "h3_index": cell_a,
            "shard_id": shard.shard_id,
            "year": 2025,
            "lc_source_year": 2025,
            "valid_from_date": date(2025, 1, 1),
            "valid_to_date": SENTINEL_END_DATE,
            "lc_type1_igbp_code": 9,
            "ndvi_16d": 0.41,
            "evi_16d": 0.25,
            "percent_tree_cover": 20.0,
            "percent_non_tree_veg": 45.0,
            "elevation_m": 400.0,
            "slope_deg": 2.0,
            "aspect_deg": 100.0,
            "static_water_mask": False,
            "ingestion_id": "l-a",
            "ingested_at_utc": now,
        },
        {
            "h3_cell_sk": sk_b,
            "h3_index": cell_b,
            "shard_id": shard.shard_id,
            "year": 2025,
            "lc_source_year": 2025,
            "valid_from_date": date(2025, 1, 1),
            "valid_to_date": date(2025, 1, 10),
            "lc_type1_igbp_code": 8,
            "ndvi_16d": 0.77,
            "evi_16d": 0.50,
            "percent_tree_cover": 40.0,
            "percent_non_tree_veg": 35.0,
            "elevation_m": 420.0,
            "slope_deg": 3.0,
            "aspect_deg": 120.0,
            "static_water_mask": False,
            "ingestion_id": "l-b1",
            "ingested_at_utc": now,
        },
        {
            "h3_cell_sk": sk_b,
            "h3_index": cell_b,
            "shard_id": shard.shard_id,
            "year": 2025,
            "lc_source_year": 2025,
            "valid_from_date": date(2025, 1, 10),
            "valid_to_date": SENTINEL_END_DATE,
            "lc_type1_igbp_code": 8,
            "ndvi_16d": 0.63,
            "evi_16d": 0.42,
            "percent_tree_cover": 40.0,
            "percent_non_tree_veg": 35.0,
            "elevation_m": 420.0,
            "slope_deg": 3.0,
            "aspect_deg": 120.0,
            "static_water_mask": False,
            "ingestion_id": "l-b2",
            "ingested_at_utc": now,
        },
    ]
    silver_repo.write_partitioned_atomic(
        pl.DataFrame(land_rows, schema=arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)).lazy(),
        "silver_land_context",
        ["shard_id", "year"],
        SILVER_LAND_ARROW_SCHEMA,
        "seed-sm",
    )

    logger = StructlogTelemetryLogger()
    metrics = InMemoryMetricsCollector()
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
        clustering_strategy=STDBSCANEventStrategy(
            eps_spatial_m=10_000.0, eps_temporal_hours=24.0, min_samples=2
        ),
    )

    silver_uc.execute(
        CleanRequest(
            start_date=date(2025, 1, 1),
            end_date=date(2025, 1, 20),
            shard_ids=(shard.shard_id,),
            datasets=("firms", "masks", "weather"),
            run_id="init-clean",
        )
    )
    gold_dims.seed_conformed_dimensions([shard], sensors, 2025, 2025, "init-seed")
    gold_dims.build_partition_dimensions(shard.shard_id, 2025, 1, "init-dims")
    gold_harm.build_partition(
        shard.shard_id,
        2025,
        1,
        {"MODIS": date(2025, 1, 5), "VIIRS": date(2025, 1, 5)},
        date(2025, 1, 20),
        "init-harm",
    )

    # Verify multi-cell dim_vegetation_land + multi-epoch dim_sensor ASOF joins before backfill
    veg_dim = gold_repo.scan(
        "dim_vegetation_land", expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA
    ).collect()
    veg_a_key = veg_dim.filter(pl.col("h3_cell_sk") == sk_a)["veg_land_key"].item()
    veg_b_pre = veg_dim.filter(
        (pl.col("h3_cell_sk") == sk_b) & (pl.col("valid_from_date") == date(2025, 1, 1))
    )["veg_land_key"].item()
    veg_b_post = veg_dim.filter(
        (pl.col("h3_cell_sk") == sk_b) & (pl.col("valid_from_date") == date(2025, 1, 10))
    )["veg_land_key"].item()

    sensor_dim = gold_repo.scan(
        "dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA
    ).collect()
    modis_epoch2_key = sensor_dim.filter(
        (pl.col("sensor_code") == "MODIS_TERRA") & pl.col("orbital_drift_flag")
    )["sensor_key"].item()

    det_before = (
        gold_repo.scan(
            "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
        )
        .select(["date_key", "h3_cell_sk", "sensor_key", "veg_land_key", "processing_tier"])
        .collect()
    )
    assert (
        det_before.filter((pl.col("date_key") == 20250108) & (pl.col("h3_cell_sk") == sk_b))[
            "veg_land_key"
        ].item()
        == veg_b_pre
    )
    assert (
        det_before.filter((pl.col("date_key") == 20250108) & (pl.col("h3_cell_sk") == sk_b))[
            "sensor_key"
        ].item()
        == modis_epoch2_key
    )
    assert det_before.filter(pl.col("date_key") == 20250103)["veg_land_key"].item() == veg_a_key
    assert det_before.filter(pl.col("date_key") == 20250116)["veg_land_key"].item() == veg_b_post

    # Seed watermarks and run sub-month SP backfill (as_of_date=None!) for 2025-01-06..12
    avail = _BackfillAvailability(
        {"MODIS_SP": date(2025, 1, 14), "VIIRS_NOAA20_SP": date(2025, 1, 14)}
    )
    watermarks = WatermarkService(checkpoints, avail, sp_safety_lag_days=2)
    for fam in (SensorFamily.MODIS, SensorFamily.VIIRS):
        watermarks.advance_watermark(
            fam, shard.shard_id, sp_finalized=date(2025, 1, 5), nrt_end=date(2025, 1, 20)
        )

    extractors: dict[SourceAPI, DataExtractorPort] = {
        SourceAPI.FIRMS: _SubMonthBackfillExtractor(
            SourceAPI.FIRMS, shard, lat_a, lon_a, lat_b, lon_b
        ),
        SourceAPI.POWER: _SubMonthBackfillExtractor(
            SourceAPI.POWER, shard, lat_a, lon_a, lat_b, lon_b
        ),
        SourceAPI.ORNL_MODIS: _SubMonthBackfillExtractor(
            SourceAPI.ORNL_MODIS, shard, lat_a, lon_a, lat_b, lon_b
        ),
        SourceAPI.CMR_LPDAAC: _SubMonthBackfillExtractor(
            SourceAPI.CMR_LPDAAC, shard, lat_a, lon_a, lat_b, lon_b
        ),
    }
    planner = PartitionPlanner(_BackfillTileResolver(), merra2_lag_days=1)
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
        rec = await reconciler.reconcile(
            ReconcileSPRequest(shard_ids=(shard.shard_id,), as_of_date=None, run_id="sm-bf-run")
        )
        assert rec.units_succeeded == 1
        assert rec.units_failed == 0

    # Assert earlier SP (01-03), backfilled SP (01-09), AND trailing NRT (01-16) all survive
    bronze_dates = (
        bronze_repo.scan("bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA)
        .select(["acq_date", "processing_tier"])
        .sort("acq_date")
        .collect()
    )
    assert bronze_dates["acq_date"].to_list() == [
        "2025-01-03",
        "2025-01-09",
        "2025-01-09",
        "2025-01-16",
    ]
    assert bronze_dates["processing_tier"].to_list() == ["SP", "SP", "SP", "NRT"]

    silver_dates = (
        silver_repo.scan("silver_firms_detections", expected_arrow_schema=SILVER_FIRMS_ARROW_SCHEMA)
        .select(["acq_date", "processing_tier"])
        .sort("acq_date")
        .collect()
    )
    assert silver_dates["acq_date"].to_list() == [
        date(2025, 1, 3),
        date(2025, 1, 9),
        date(2025, 1, 9),
        date(2025, 1, 16),
    ]
    assert silver_dates["processing_tier"].to_list() == ["SP", "SP", "SP", "NRT"]

    gold_det_after = (
        gold_repo.scan(
            "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
        )
        .select(["date_key", "processing_tier", "sensor_key", "veg_land_key"])
        .sort("date_key")
        .collect()
    )
    assert gold_det_after["date_key"].to_list() == [20250103, 20250109, 20250109, 20250116]
    assert gold_det_after["processing_tier"].to_list() == ["SP", "SP", "SP", "NRT"]

    grid_after = (
        gold_repo.scan(
            "fact_grid_daily_fire_state", expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA
        )
        .group_by("date_key")
        .agg(pl.col("total_detections_raw").sum().alias("fires"))
        .sort("date_key")
        .collect()
    )
    fires_by_date = dict(
        zip(grid_after["date_key"].to_list(), grid_after["fires"].to_list(), strict=True)
    )
    assert fires_by_date[20250103] == 1
    assert fires_by_date[20250108] == 0
    assert fires_by_date[20250109] == 2
    assert fires_by_date[20250116] == 1

    # Neither Bronze nor Gold month manifest may finalize early while trailing NRT remains
    jan_scope = ShardScope(shard.shard_id, 2025, 1)
    assert not checkpoints.is_partition_finalized("bronze", "bronze_firms_hotspots", jan_scope)
    assert not checkpoints.is_partition_finalized("gold", "fact_fire_detections", jan_scope)

    _assert_all_gold_contracts(gold_repo)

    # Verify out-of-epoch detection falls back cleanly to sentinel sensor_key (-1)
    pre_epoch_row = _firms_bronze_row(
        shard, lat_a, lon_a, date(1999, 1, 1), "1400", "Terra", "MODIS", ProcessingTier.SP, 25.0
    )
    pre_silver, _ = SilverFirmsTransformer().transform(
        pl.DataFrame(
            [pre_epoch_row], schema=arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        ).lazy(),
        "pre-ep",
    )
    silver_repo.write_partitioned_atomic(
        pre_silver,
        "silver_firms_detections",
        ["shard_id", "year", "month"],
        SILVER_FIRMS_ARROW_SCHEMA,
        "pre-ep",
    )
    gold_harm.build_partition(
        shard.shard_id,
        1999,
        1,
        {"MODIS": date(1999, 1, 31)},
        date(1999, 1, 31),
        "pre-ep",
    )
    pre_key = (
        gold_repo.scan(
            "fact_fire_detections",
            filters=pl.col("year") == 1999,
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        )
        .select("sensor_key")
        .collect()["sensor_key"]
        .item()
    )
    assert pre_key == SENTINEL_INT_KEY
