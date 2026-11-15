"""Unit tests for planetary Arrow/Polars/Gold/Hot/ML schemas and shard_id cutover."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from pyrosync.domain import contracts, models, policies
from pyrosync.domain.contracts import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    DATASET_SCHEMAS,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA,
    GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    SENTINEL_SHARD_ID,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.infrastructure import config as infra_config
from pyrosync.infrastructure.persistence.postgres_sink import (
    HOT_MEDALLION_DATASET_SPECS,
    MEDALLION_DATASET_SPECS,
)

EXPECTED_23_DATASETS = {
    "bronze_firms_hotspots",
    "bronze_power_daily",
    "bronze_ornl_modis_subsets",
    "bronze_cmr_viirs_granules",
    "bronze_compact_mask_cells",
    "bronze_appeears_rasters",
    "silver_firms_detections",
    "silver_observation_masks",
    "silver_meteorology_daily",
    "silver_land_context",
    "fact_fire_detections",
    "fact_grid_daily_fire_state",
    "dim_date",
    "dim_h3_cell",
    "dim_merra2_grid",
    "dim_sensor",
    "dim_observation_mask",
    "dim_weather",
    "dim_vegetation_land",
    "dim_fire_event",
    "ml_grid_daily_features",
    "ml_training_samples",
    "ml_hotspot_forecasts",
}


def test_all_23_datasets_registered_and_on_shard_id() -> None:
    assert set(DATASET_SCHEMAS.keys()) == EXPECTED_23_DATASETS
    assert len(DATASET_SCHEMAS) == 23
    assert set(MEDALLION_DATASET_SPECS.keys()) == EXPECTED_23_DATASETS
    assert SENTINEL_SHARD_ID == "__sentinel__"

    for name, schema in DATASET_SCHEMAS.items():
        field_names = {f.name for f in schema}
        assert "region_id" not in field_names, f"{name} still contains region_id"
        pl_schema = arrow_schema_to_polars(schema)
        assert len(pl_schema) == len(schema)

    for name, spec in MEDALLION_DATASET_SPECS.items():
        assert "region_id" not in spec.partition_cols, f"{name} spec still partitions on region_id"
        assert "region_id" not in spec.unique_key, f"{name} spec unique_key uses region_id"
        assert "region_id" not in {f.name for f in spec.arrow_schema}


def test_land_and_dim_h3_schemas_use_conformed_res6_h3_index_and_lc_source_year() -> None:
    for schema in (BRONZE_APPEEARS_ARROW_SCHEMA, SILVER_LAND_ARROW_SCHEMA):
        assert schema.field("h3_index").type == pa.string()
        assert not schema.field("h3_index").nullable
        assert "h3_index_res7" not in schema.names
        assert schema.field("lc_source_year").type == pa.int16()
        assert not schema.field("lc_source_year").nullable
        assert "shard_id" in schema.names

    assert GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA.field("lc_source_year").type == pa.int16()
    assert not GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA.field("lc_source_year").nullable
    assert "shard_id" in GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA.names

    assert GOLD_DIM_H3_CELL_ARROW_SCHEMA.field("h3_index").type == pa.string()
    assert not GOLD_DIM_H3_CELL_ARROW_SCHEMA.field("h3_index").nullable
    assert "h3_index_res7" not in GOLD_DIM_H3_CELL_ARROW_SCHEMA.names
    assert GOLD_DIM_H3_CELL_ARROW_SCHEMA.field("grid_resolution").type == pa.int8()
    assert GOLD_DIM_H3_CELL_ARROW_SCHEMA.field("biome_group").type == pa.string()
    assert GOLD_DIM_H3_CELL_ARROW_SCHEMA.field("is_polar_ice").type == pa.bool_()
    for retained in (
        "h3_index_res5_parent",
        "h3_index_res6_parent",
        "centroid_lat",
        "centroid_lon",
        "cell_area_km2",
        "merra2_cell_key",
        "static_water_mask",
    ):
        assert retained in GOLD_DIM_H3_CELL_ARROW_SCHEMA.names

    for fine_schema in (SILVER_FIRMS_ARROW_SCHEMA, GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA):
        assert "h3_index_res7" in fine_schema.names
        assert "h3_index_res8" in fine_schema.names
        assert fine_schema.field("h3_cell_sk").type == pa.uint64()


def test_compact_masks_and_ml_arrow_schemas() -> None:
    expected_compact = {
        "shard_id",
        "year",
        "month",
        "obs_date",
        "tile_id",
        "h3_cell_sk",
        "sensor_code",
        "clear_land_px",
        "fire_px",
        "cloud_px",
        "bowtie_px",
        "glint_px",
        "water_px",
        "unprocessed_px",
        "total_px",
        "qa_valid_px",
        "max_fire_mask_code",
        "max_frp_raw",
    }
    assert expected_compact.issubset(set(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA.names))

    ml_names = set(GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA.names)
    for col in (
        "h3_cell_sk",
        "date_key",
        "shard_id",
        "year",
        "month",
        "has_fire_label",
        "has_modis_equiv_fire_label",
        "frp_harmonized_mw_label",
        "is_sp_finalized",
        "train_eligible",
        "sample_weight",
        "vpd_kpa_lag1",
        "consec_dry_days",
        "neighbor_ring1_fire_cells_t1",
        "neighbor_ring1_max_frp_t1",
        "neighbor_ring2_fire_cells_t3",
        "igbp_code",
        "lc_source_year",
        "fuel_group",
        "ndvi_16d_shifted_lag",
        "ndvi_biome_zscore",
        "percent_tree_cover",
        "elevation_m",
        "slope_deg",
        "aspect_sin",
        "aspect_cos",
        "doy_sin",
        "doy_cos",
        "abs_latitude",
        "solar_declination_cos",
        "valid_sensor_passes_t1",
        "clear_land_fraction_t1",
        "feature_spec_version",
    ):
        assert col in ml_names

    assert GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA.field("consec_dry_days").type == pa.int16()
    assert GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA.field("lc_source_year").type == pa.int16()
    assert (
        GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA.field("neighbor_ring1_fire_cells_t1").type
        == pa.uint16()
    )
    assert (
        GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA.field("neighbor_ring2_fire_cells_t3").type
        == pa.uint16()
    )

    sample_extra = set(GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA.names) - ml_names
    assert sample_extra == {
        "sampling_stratum",
        "sampling_prob",
        "is_positive_event",
        "population_base_rate",
    }

    assert set(GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA.names) == {
        "h3_cell_sk",
        "shard_id",
        "forecast_issue_date",
        "target_date",
        "horizon_days",
        "fire_prob_calibrated",
        "expected_frp_mw",
        "risk_tier",
        "model_version",
        "processing_tier_input",
    }


def test_hot_tier_specs_match_neon_projection() -> None:
    assert HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA.names == [
        "h3_cell_sk",
        "shard_id",
        "h3_index",
        "grid_resolution",
        "centroid_lat",
        "centroid_lon",
        "biome_group",
        "is_polar_ice",
        "static_water_mask",
    ]
    assert arrow_schema_to_polars(HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    assert set(HOT_MEDALLION_DATASET_SPECS.keys()) == {
        "fact_fire_detections",
        "fact_grid_daily_fire_state",
        "dim_date",
        "dim_h3_cell",
        "dim_sensor",
        "dim_observation_mask",
        "dim_fire_event",
        "ml_hotspot_forecasts",
    }
    assert (
        HOT_MEDALLION_DATASET_SPECS["dim_h3_cell"].arrow_schema == HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA
    )


def test_legacy_region_artifacts_are_retired() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    assert not (repo_root / "configs" / "regions.yaml").exists()
    assert not hasattr(contracts, "SENTINEL_REGION_ID")
    assert not hasattr(models, "PartitionScope")
    assert not hasattr(models, "RegionSpec")
    assert not hasattr(policies, "_region_to_h3_poly")
    assert not hasattr(infra_config, "load_regions")
    assert not hasattr(infra_config, "RegionsManifest")
    assert not hasattr(infra_config, "RegionConfig")
