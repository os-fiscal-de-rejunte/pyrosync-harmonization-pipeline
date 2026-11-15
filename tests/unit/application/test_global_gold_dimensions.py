"""Unit tests for Task 7 two-stage streaming Gold dimensions and MERRA-2 lon wrap."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import h3
import polars as pl

from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    SENTINEL_H3_SK,
    SENTINEL_INT_KEY,
    SENTINEL_SHARD_ID,
)
from pyrosync.domain.models.entities import SensorEpoch, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import SensorFamily
from pyrosync.domain.policies.global_sharding import boundary_geo_span_from_h3
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer
from pyrosync.infrastructure.transformers.silver_weather_transformer import (
    SilverWeatherTransformer,
)


def _h3_shard(lat: float, lon: float, *, tile_id: str = "h13v10") -> SpatialShardSpec:
    shard_id = str(h3.latlng_to_cell(lat, lon, 1))
    c_lat, c_lon = h3.cell_to_latlng(shard_id)
    return SpatialShardSpec(
        shard_id=shard_id,
        shard_resolution=1,
        center_lat=float(c_lat),
        center_lon=float(c_lon),
        span=boundary_geo_span_from_h3(shard_id),
        neighbor_shard_ids=(),
        intersecting_tile_ids=(tile_id,),
        is_land_bearing=True,
        is_polar_ice=abs(float(c_lat)) >= 70.0,
    )


def _sensor() -> list[SensorSpec]:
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
        )
    ]


def test_global_merra2_lattice_and_antimeridian_lon_wrap_hash_parity(tmp_path: Path) -> None:
    silver_repo = AtomicPartitionedParquetRepository(tmp_path / "silver")
    gold_repo = AtomicPartitionedParquetRepository(tmp_path / "gold")
    fiji_shard = _h3_shard(-17.8, 179.9, tile_id="h35v10")

    builder = GoldDimensionBuilderUseCase(silver_repo, gold_repo, grid_resolution=6)
    builder.seed_conformed_dimensions([fiji_shard], _sensor(), 2025, 2025, "seed-global")

    merra_df = gold_repo.scan(
        "dim_merra2_grid", expected_arrow_schema=GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA
    ).collect()
    assert merra_df.filter(pl.col("merra2_cell_key") != SENTINEL_INT_KEY).height == 361 * 576
    assert merra_df.filter(pl.col("merra2_cell_key") == SENTINEL_INT_KEY).height == 1
    assert merra_df.filter(pl.col("grid_lon") > 179.375).is_empty()

    # SilverWeatherTransformer must wrap lon=179.9 identically to -180.0 with exact key match
    now = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)
    bronze_pwr_schema = arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
    bronze_pwr = pl.DataFrame(
        [
            {
                "shard_id": fiji_shard.shard_id,
                "year": 2025,
                "month": 9,
                "merra2_lat": -18.0,
                "merra2_lon": 179.9,
                "obs_date_yyyymmdd": "20250905",
                "t2m_raw": 27.5,
                "rh2m_raw": 65.0,
                "ws10m_raw": 4.2,
                "wd10m_raw": 110.0,
                "prectotcorr_raw": 0.0,
                "gwettop_raw": 0.4,
                "gwetroot_raw": 0.5,
                "ingestion_id": "pw-wrap",
                "ingested_at_utc": now,
                "source_api": "POWER",
                "source_endpoint": "s3://power",
                "source_product": "POWER_MERRA2",
                "processing_tier": "REANALYSIS",
                "partition_key": f"shard_id={fiji_shard.shard_id}/year=2025/month=9",
                "payload_checksum_sha256": "abc",
                "raw_blob_uri": None,
            }
        ],
        schema=bronze_pwr_schema,
    ).lazy()

    valid_w, bad_w = SilverWeatherTransformer().transform(bronze_pwr, "run-wrap")
    assert bad_w.collect().is_empty()
    w_row = valid_w.collect()
    assert w_row["merra2_lon"].item() == -180.0
    silver_key = int(w_row["merra2_cell_key"].item())

    matched = merra_df.filter((pl.col("grid_lat") == -18.0) & (pl.col("grid_lon") == -180.0))[
        "merra2_cell_key"
    ].item()
    assert matched == silver_key


def test_two_stage_h3_cell_biome_refresh_and_causal_lc_source_year_propagation(
    tmp_path: Path,
) -> None:
    silver_repo = AtomicPartitionedParquetRepository(tmp_path / "silver")
    gold_repo = AtomicPartitionedParquetRepository(tmp_path / "gold")
    cerrado_shard = _h3_shard(-8.75, -45.5, tile_id="h13v09")

    builder = GoldDimensionBuilderUseCase(silver_repo, gold_repo, grid_resolution=6)
    builder.seed_conformed_dimensions([cerrado_shard], _sensor(), 2024, 2025, "stage1-seed")

    # Stage 1 checks: sentinel defaults + UNKNOWN biomes on active cells + 1970 veg sentinel
    h3_stage1 = gold_repo.scan(
        "dim_h3_cell", expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA
    ).collect()
    sentinel_h3 = h3_stage1.filter(pl.col("h3_cell_sk") == SENTINEL_H3_SK)
    assert sentinel_h3["shard_id"].item() == SENTINEL_SHARD_ID
    assert sentinel_h3["h3_index"].item() == "0"
    assert sentinel_h3["grid_resolution"].item() == 6
    assert sentinel_h3["biome_group"].item() == "UNKNOWN"
    assert sentinel_h3["is_polar_ice"].item() is False

    valid_stage1 = h3_stage1.filter(pl.col("shard_id") == cerrado_shard.shard_id)
    assert valid_stage1.height == 7**5
    assert set(valid_stage1["biome_group"].to_list()) == {"UNKNOWN"}

    veg_sentinel = gold_repo.scan(
        "dim_vegetation_land",
        filters=pl.col("shard_id") == SENTINEL_SHARD_ID,
        expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    ).collect()
    assert veg_sentinel["lc_source_year"].item() == 1970

    # Pick two Res-6 child cells inside cerrado_shard
    child_cells = sorted(str(c) for c in h3.cell_to_children(cerrado_shard.shard_id, 6))
    cell_forest = child_cells[0]
    cell_water = child_cells[1]
    cell_unmapped = child_cells[2]

    # Seed Bronze AppEEARS rows with MOD12Q1 lc_source_year=2024 alongside 2025 NDVI
    now = datetime(2025, 2, 1, 12, 0, tzinfo=UTC)
    bronze_app_schema = arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    bronze_app = pl.DataFrame(
        [
            {
                "shard_id": cerrado_shard.shard_id,
                "year": 2025,
                "h3_cell_sk": int(h3.str_to_int(cell_forest)),
                "h3_index": cell_forest,
                "obs_date": date(2025, 1, 1),
                "lc_source_year": 2024,
                "product_id": "MCD12Q1.061",
                "layer_name": "LC_Type1",
                "value_raw": 2.0,
                "slope_deg_raw": None,
                "aspect_deg_raw": None,
                "ingestion_id": "app-lc-f",
                "ingested_at_utc": now,
                "source_api": "APPEEARS",
                "source_endpoint": "mpc://mod12q1",
                "source_product": "MCD12Q1.061",
                "processing_tier": "STANDARD",
                "partition_key": f"shard_id={cerrado_shard.shard_id}/year=2025",
                "payload_checksum_sha256": "c1",
                "raw_blob_uri": None,
            },
            {
                "shard_id": cerrado_shard.shard_id,
                "year": 2025,
                "h3_cell_sk": int(h3.str_to_int(cell_forest)),
                "h3_index": cell_forest,
                "obs_date": date(2025, 2, 1),
                "lc_source_year": 2025,
                "product_id": "MOD13Q1.061",
                "layer_name": "250m_16_days_NDVI",
                "value_raw": 0.65,
                "slope_deg_raw": None,
                "aspect_deg_raw": None,
                "ingestion_id": "app-ndvi-f",
                "ingested_at_utc": now,
                "source_api": "APPEEARS",
                "source_endpoint": "mpc://mod13q1",
                "source_product": "MOD13Q1.061",
                "processing_tier": "STANDARD",
                "partition_key": f"shard_id={cerrado_shard.shard_id}/year=2025",
                "payload_checksum_sha256": "c2",
                "raw_blob_uri": None,
            },
            {
                "shard_id": cerrado_shard.shard_id,
                "year": 2025,
                "h3_cell_sk": int(h3.str_to_int(cell_water)),
                "h3_index": cell_water,
                "obs_date": date(2025, 1, 1),
                "lc_source_year": 2024,
                "product_id": "MCD12Q1.061",
                "layer_name": "LC_Type1",
                "value_raw": 17.0,
                "slope_deg_raw": None,
                "aspect_deg_raw": None,
                "ingestion_id": "app-lc-w",
                "ingested_at_utc": now,
                "source_api": "APPEEARS",
                "source_endpoint": "mpc://mod12q1",
                "source_product": "MCD12Q1.061",
                "processing_tier": "STANDARD",
                "partition_key": f"shard_id={cerrado_shard.shard_id}/year=2025",
                "payload_checksum_sha256": "c3",
                "raw_blob_uri": None,
            },
        ],
        schema=bronze_app_schema,
    ).lazy()

    silver_land, land_bad = SilverLandTransformer().transform(bronze_app, "run-land")
    assert land_bad.collect().is_empty()
    silver_land_df = silver_land.collect()
    # Both the Jan LC_Type1 row and Feb NDVI-only row inherit 2024 from the LC_Type1 observation
    assert set(
        silver_land_df.filter(pl.col("h3_index") == cell_forest)["lc_source_year"].to_list()
    ) == {2024}

    # Add a 2024 Silver land row too so [year - 1, year] build_partition_dimensions is exercised
    silver_schema = arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
    prior_year_df = pl.DataFrame(
        [
            {
                "h3_cell_sk": int(h3.str_to_int(cell_forest)),
                "h3_index": cell_forest,
                "shard_id": cerrado_shard.shard_id,
                "year": 2024,
                "lc_source_year": 2023,
                "valid_from_date": date(2024, 11, 1),
                "valid_to_date": date(9999, 12, 31),
                "lc_type1_igbp_code": 2,
                "ndvi_16d": 0.60,
                "evi_16d": None,
                "percent_tree_cover": 70.0,
                "percent_non_tree_veg": 30.0,
                "elevation_m": 400.0,
                "slope_deg": 2.0,
                "aspect_deg": 45.0,
                "static_water_mask": False,
                "ingestion_id": "prior-2024",
                "ingested_at_utc": now,
            }
        ],
        schema=silver_schema,
    )
    silver_repo.write_partitioned_atomic(
        pl.concat([silver_land_df.lazy(), prior_year_df.lazy()], how="vertical"),
        "silver_land_context",
        ["shard_id", "year"],
        SILVER_LAND_ARROW_SCHEMA,
        "write-land",
    )

    # Stage 2: refresh_h3_cell_biomes enriches mapped cells cleanly and leaves unmapped UNKNOWN
    updated_shards = builder.refresh_h3_cell_biomes([cerrado_shard.shard_id], "stage2-biome")
    assert updated_shards == 1

    h3_stage2 = gold_repo.scan(
        "dim_h3_cell",
        filters=pl.col("shard_id") == cerrado_shard.shard_id,
        expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    ).collect()
    assert h3_stage2.height == 7**5
    forest_row = h3_stage2.filter(pl.col("h3_index") == cell_forest)
    water_row = h3_stage2.filter(pl.col("h3_index") == cell_water)
    unmapped_row = h3_stage2.filter(pl.col("h3_index") == cell_unmapped)
    assert forest_row["biome_group"].item() == "FOREST"
    assert forest_row["static_water_mask"].item() is False
    assert water_row["biome_group"].item() == "WATER"
    assert water_row["static_water_mask"].item() is True
    assert unmapped_row["biome_group"].item() == "UNKNOWN"

    # build_partition_dimensions for 2025 carries [2024, 2025] intervals & lc_source_year
    builder.build_partition_dimensions(cerrado_shard.shard_id, 2025, 2, "veg-2025")
    veg_2025 = (
        gold_repo.scan(
            "dim_vegetation_land",
            filters=(pl.col("shard_id") == cerrado_shard.shard_id)
            & (pl.col("year") == 2025)
            & (pl.col("h3_cell_sk") == int(h3.str_to_int(cell_forest))),
            expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        )
        .sort("valid_from_date")
        .collect()
    )
    assert veg_2025["valid_from_date"].to_list() == [
        date(2024, 11, 1),
        date(2025, 1, 1),
        date(2025, 2, 1),
    ]
    assert veg_2025["valid_to_date"].to_list() == [
        date(2025, 1, 1),
        date(2025, 2, 1),
        date(9999, 12, 31),
    ]
    assert veg_2025["lc_source_year"].to_list() == [2023, 2024, 2024]
