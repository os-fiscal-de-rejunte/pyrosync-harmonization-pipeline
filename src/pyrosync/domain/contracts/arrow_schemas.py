"""Authoritative PyArrow contracts and Polars conversion utilities."""

from __future__ import annotations

import polars as pl
import pyarrow as pa

_MAX_POS_INT64 = (1 << 63) - 1


def safe_positive_int64_hash(expr: pl.Expr, seed: int = 2026) -> pl.Expr:
    """Maps a UInt64 Polars hash into positive Int64 [1, 2^63 - 1] with zero overflow."""
    return (expr.hash(seed=seed) % _MAX_POS_INT64).cast(pl.Int64) + 1


def arrow_schema_to_polars(arrow_schema: pa.Schema) -> pl.Schema:
    """Safely derives a Polars Schema from a PyArrow Schema across Polars 1.x versions."""
    empty_df = pl.from_arrow(arrow_schema.empty_table())
    if not isinstance(empty_df, pl.DataFrame):
        raise TypeError(f"Expected polars.DataFrame from empty_table, got {type(empty_df)}")
    return empty_df.schema


def assert_non_nullable_expressions(arrow_schema: pa.Schema) -> list[pl.Expr]:
    """Returns Polars non-null boolean invariants for every nullable=False Arrow field."""
    return [pl.col(f.name).is_not_null() for f in arrow_schema if not f.nullable]


# ---------------------------------------------------------------------------
# BRONZE SCHEMAS (9 mandatory audit columns + lossless source attributes)
# ---------------------------------------------------------------------------
_BRONZE_AUDIT_FIELDS: list[pa.Field] = [
    pa.field("ingestion_id", pa.string(), nullable=False),
    pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("source_api", pa.string(), nullable=False),
    pa.field("source_endpoint", pa.string(), nullable=False),
    pa.field("source_product", pa.string(), nullable=False),
    pa.field("processing_tier", pa.string(), nullable=False),
    pa.field("partition_key", pa.string(), nullable=False),
    pa.field("payload_checksum_sha256", pa.string(), nullable=False),
    pa.field("raw_blob_uri", pa.string(), nullable=True),
]

BRONZE_FIRMS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("bright_mir_raw_k", pa.float32(), nullable=False),
        pa.field("bright_tir_raw_k", pa.float32(), nullable=False),
        pa.field("scan", pa.float32(), nullable=False),
        pa.field("track", pa.float32(), nullable=False),
        pa.field("acq_date", pa.string(), nullable=False),
        pa.field("acq_time", pa.string(), nullable=False),
        pa.field("satellite", pa.string(), nullable=False),
        pa.field("instrument", pa.string(), nullable=False),
        pa.field("confidence_raw", pa.string(), nullable=False),
        pa.field("version", pa.string(), nullable=False),
        pa.field("frp", pa.float32(), nullable=False),
        pa.field("daynight", pa.string(), nullable=False),
        pa.field("type_raw", pa.int8(), nullable=True),
        *_BRONZE_AUDIT_FIELDS,
    ]
)

BRONZE_POWER_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("merra2_lat", pa.float64(), nullable=False),
        pa.field("merra2_lon", pa.float64(), nullable=False),
        pa.field("obs_date_yyyymmdd", pa.string(), nullable=False),
        pa.field("t2m_raw", pa.float32(), nullable=True),
        pa.field("rh2m_raw", pa.float32(), nullable=True),
        pa.field("ws10m_raw", pa.float32(), nullable=True),
        pa.field("wd10m_raw", pa.float32(), nullable=True),
        pa.field("prectotcorr_raw", pa.float32(), nullable=True),
        pa.field("gwettop_raw", pa.float32(), nullable=True),
        pa.field("gwetroot_raw", pa.float32(), nullable=True),
        *_BRONZE_AUDIT_FIELDS,
    ]
)

BRONZE_MASK_PIXELS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("obs_date", pa.date32(), nullable=False),
        pa.field("sensor_code", pa.string(), nullable=False),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("fire_mask_code", pa.uint8(), nullable=False),
        pa.field("qa_raw", pa.uint32(), nullable=False),
        pa.field("max_frp_raw", pa.float32(), nullable=True),
        *_BRONZE_AUDIT_FIELDS,
    ]
)

BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("obs_date", pa.date32(), nullable=False),
        pa.field("tile_id", pa.string(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("sensor_code", pa.string(), nullable=False),
        pa.field("clear_land_px", pa.uint32(), nullable=False),
        pa.field("fire_px", pa.uint32(), nullable=False),
        pa.field("cloud_px", pa.uint32(), nullable=False),
        pa.field("bowtie_px", pa.uint32(), nullable=False),
        pa.field("glint_px", pa.uint32(), nullable=False),
        pa.field("water_px", pa.uint32(), nullable=False),
        pa.field("unprocessed_px", pa.uint32(), nullable=False),
        pa.field("total_px", pa.uint32(), nullable=False),
        pa.field("qa_valid_px", pa.uint32(), nullable=False),
        pa.field("max_fire_mask_code", pa.int8(), nullable=False),
        pa.field("max_frp_raw", pa.float32(), nullable=True),
        *_BRONZE_AUDIT_FIELDS,
    ]
)

BRONZE_APPEEARS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("lc_source_year", pa.int16(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("h3_index", pa.string(), nullable=False),
        pa.field("obs_date", pa.date32(), nullable=False),
        pa.field("product_id", pa.string(), nullable=False),
        pa.field("layer_name", pa.string(), nullable=False),
        pa.field("value_raw", pa.float32(), nullable=True),
        pa.field("slope_deg_raw", pa.float32(), nullable=True),
        pa.field("aspect_deg_raw", pa.float32(), nullable=True),
        *_BRONZE_AUDIT_FIELDS,
    ]
)

# ---------------------------------------------------------------------------
# SILVER SCHEMAS
# ---------------------------------------------------------------------------
SILVER_FIRMS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("detection_nk", pa.uint64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("acq_date", pa.date32(), nullable=False),
        pa.field("acq_datetime_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("local_solar_hour", pa.float32(), nullable=False),
        pa.field("diurnal_window", pa.string(), nullable=False),
        pa.field("sensor_family", pa.string(), nullable=False),
        pa.field("sensor_code", pa.string(), nullable=False),
        pa.field("instrument", pa.string(), nullable=False),
        pa.field("satellite", pa.string(), nullable=False),
        pa.field("source_product", pa.string(), nullable=False),
        pa.field("processing_tier", pa.string(), nullable=False),
        pa.field("is_provisional", pa.bool_(), nullable=False),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("h3_index_res7", pa.string(), nullable=False),
        pa.field("h3_index_res8", pa.string(), nullable=False),
        pa.field("bright_mir_k", pa.float32(), nullable=False),
        pa.field("bright_tir_k", pa.float32(), nullable=False),
        pa.field("scan_km", pa.float32(), nullable=False),
        pa.field("track_km", pa.float32(), nullable=False),
        pa.field("pixel_area_km2", pa.float32(), nullable=False),
        pa.field("est_scan_angle_deg", pa.float32(), nullable=False),
        pa.field("frp_mw", pa.float32(), nullable=False),
        pa.field("frp_density_mw_km2", pa.float32(), nullable=False),
        pa.field("confidence_pct", pa.uint8(), nullable=False),
        pa.field("confidence_tier", pa.string(), nullable=False),
        pa.field("thermal_anomaly_type", pa.int8(), nullable=False),
        pa.field("daynight", pa.string(), nullable=False),
        pa.field("ingestion_id", pa.string(), nullable=False),
        pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("payload_checksum_sha256", pa.string(), nullable=False),
    ]
)

SILVER_MASKS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("obs_date", pa.date32(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("h3_index_res7", pa.string(), nullable=False),
        pa.field("sensor_code", pa.string(), nullable=False),
        pa.field("sensor_family", pa.string(), nullable=False),
        pa.field("processing_tier", pa.string(), nullable=False),
        pa.field("clear_land_px", pa.uint32(), nullable=False),
        pa.field("fire_px", pa.uint32(), nullable=False),
        pa.field("cloud_px", pa.uint32(), nullable=False),
        pa.field("bowtie_px", pa.uint32(), nullable=False),
        pa.field("glint_px", pa.uint32(), nullable=False),
        pa.field("water_px", pa.uint32(), nullable=False),
        pa.field("unprocessed_px", pa.uint32(), nullable=False),
        pa.field("total_px", pa.uint32(), nullable=False),
        pa.field("clear_land_fraction", pa.float32(), nullable=False),
        pa.field("qa_valid_fraction", pa.float32(), nullable=False),
        pa.field("max_fire_mask_code", pa.int8(), nullable=False),
        pa.field("ingestion_id", pa.string(), nullable=False),
        pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)

SILVER_WEATHER_ARROW_SCHEMA = pa.schema(
    [
        pa.field("merra2_cell_key", pa.int64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("obs_date", pa.date32(), nullable=False),
        pa.field("merra2_lat", pa.float64(), nullable=False),
        pa.field("merra2_lon", pa.float64(), nullable=False),
        pa.field("t2m_c", pa.float32(), nullable=True),
        pa.field("rh2m_pct", pa.float32(), nullable=True),
        pa.field("ws10m_ms", pa.float32(), nullable=True),
        pa.field("wd10m_deg", pa.float32(), nullable=True),
        pa.field("prectotcorr_mm_day", pa.float32(), nullable=True),
        pa.field("gwettop_frac", pa.float32(), nullable=True),
        pa.field("gwetroot_frac", pa.float32(), nullable=True),
        pa.field("vpd_kpa", pa.float32(), nullable=True),
        pa.field("dryness_index_composite", pa.float32(), nullable=True),
        pa.field("processing_tier", pa.string(), nullable=False),
        pa.field("ingestion_id", pa.string(), nullable=False),
        pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)

SILVER_LAND_ARROW_SCHEMA = pa.schema(
    [
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("h3_index", pa.string(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("lc_source_year", pa.int16(), nullable=False),
        pa.field("valid_from_date", pa.date32(), nullable=False),
        pa.field("valid_to_date", pa.date32(), nullable=False),
        pa.field("lc_type1_igbp_code", pa.int8(), nullable=False),
        pa.field("ndvi_16d", pa.float32(), nullable=True),
        pa.field("evi_16d", pa.float32(), nullable=True),
        pa.field("percent_tree_cover", pa.float32(), nullable=True),
        pa.field("percent_non_tree_veg", pa.float32(), nullable=True),
        pa.field("elevation_m", pa.float32(), nullable=True),
        pa.field("slope_deg", pa.float32(), nullable=True),
        pa.field("aspect_deg", pa.float32(), nullable=True),
        pa.field("static_water_mask", pa.bool_(), nullable=False),
        pa.field("ingestion_id", pa.string(), nullable=False),
        pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)

# ---------------------------------------------------------------------------
# GOLD STAR / SNOWFLAKE DATA MART SCHEMAS (2 Facts + 8 Dimensions + 3 ML)
# ---------------------------------------------------------------------------
GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("detection_sk", pa.uint64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("date_key", pa.int32(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("sensor_key", pa.int16(), nullable=False),
        pa.field("obs_mask_key", pa.int16(), nullable=False),
        pa.field("weather_key", pa.int64(), nullable=False),
        pa.field("veg_land_key", pa.int64(), nullable=False),
        pa.field("fire_event_key", pa.string(), nullable=False),
        pa.field("acq_datetime_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("local_solar_hour", pa.float32(), nullable=False),
        pa.field("diurnal_window", pa.string(), nullable=False),
        pa.field("h3_index_res7", pa.string(), nullable=False),
        pa.field("h3_index_res8", pa.string(), nullable=False),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("source_product", pa.string(), nullable=False),
        pa.field("processing_tier", pa.string(), nullable=False),
        pa.field("is_provisional", pa.bool_(), nullable=False),
        pa.field("thermal_anomaly_type", pa.int8(), nullable=False),
        pa.field("confidence_pct", pa.uint8(), nullable=False),
        pa.field("confidence_tier", pa.string(), nullable=False),
        pa.field("bright_mir_k", pa.float32(), nullable=False),
        pa.field("bright_tir_k", pa.float32(), nullable=False),
        pa.field("scan_km", pa.float32(), nullable=False),
        pa.field("track_km", pa.float32(), nullable=False),
        pa.field("pixel_area_km2", pa.float32(), nullable=False),
        pa.field("est_scan_angle_deg", pa.float32(), nullable=False),
        pa.field("frp_raw_mw", pa.float32(), nullable=False),
        pa.field("frp_harmonized_mw", pa.float32(), nullable=False),
        pa.field("frp_density_mw_km2", pa.float32(), nullable=False),
        pa.field("above_modis_equiv_mdl", pa.bool_(), nullable=False),
        pa.field("clear_land_fraction", pa.float32(), nullable=False),
        pa.field("detection_opportunity_weight", pa.float32(), nullable=False),
        pa.field("ingestion_id", pa.string(), nullable=False),
        pa.field("ingested_at_utc", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)

GOLD_FACT_GRID_DAILY_ARROW_SCHEMA = pa.schema(
    [
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("date_key", pa.int32(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("dominant_obs_mask_key", pa.int16(), nullable=False),
        pa.field("weather_key", pa.int64(), nullable=False),
        pa.field("veg_land_key", pa.int64(), nullable=False),
        pa.field("observation_status_code", pa.string(), nullable=False),
        pa.field("is_valid_zero_fire", pa.bool_(), nullable=False),
        pa.field("is_censored_unobserved", pa.bool_(), nullable=False),
        pa.field("is_sp_finalized", pa.bool_(), nullable=False),
        pa.field("total_detections_raw", pa.uint32(), nullable=False),
        pa.field("modis_detections", pa.uint32(), nullable=False),
        pa.field("viirs_detections", pa.uint32(), nullable=False),
        pa.field("valid_sensor_passes", pa.uint8(), nullable=False),
        pa.field("clear_land_fraction", pa.float32(), nullable=False),
        pa.field("cloud_fraction", pa.float32(), nullable=False),
        pa.field("bowtie_glint_fraction", pa.float32(), nullable=False),
        pa.field("sum_frp_raw_mw", pa.float32(), nullable=False),
        pa.field("sum_frp_harmonized_mw", pa.float32(), nullable=False),
        pa.field("bias_corrected_frp_mw", pa.float32(), nullable=False),
        pa.field("pass_normalized_frp_mw", pa.float32(), nullable=False),
        pa.field("max_frp_density_mw_km2", pa.float32(), nullable=False),
        pa.field("mean_confidence_pct", pa.float32(), nullable=True),
    ]
)

GOLD_DIM_DATE_ARROW_SCHEMA = pa.schema(
    [
        pa.field("date_key", pa.int32(), nullable=False),
        pa.field("date_utc", pa.date32(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("day", pa.int8(), nullable=False),
        pa.field("day_of_year", pa.int16(), nullable=False),
        pa.field("week_of_year", pa.int8(), nullable=False),
        pa.field("quarter", pa.int8(), nullable=False),
        pa.field("is_weekend", pa.bool_(), nullable=False),
        pa.field("fire_season_phase", pa.string(), nullable=False),
    ]
)

GOLD_DIM_H3_CELL_ARROW_SCHEMA = pa.schema(
    [
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("h3_index", pa.string(), nullable=False),
        pa.field("grid_resolution", pa.int8(), nullable=False),
        pa.field("h3_index_res5_parent", pa.string(), nullable=False),
        pa.field("h3_index_res6_parent", pa.string(), nullable=False),
        pa.field("centroid_lat", pa.float64(), nullable=False),
        pa.field("centroid_lon", pa.float64(), nullable=False),
        pa.field("cell_area_km2", pa.float64(), nullable=False),
        pa.field("merra2_cell_key", pa.int64(), nullable=False),
        pa.field("biome_group", pa.string(), nullable=False),
        pa.field("is_polar_ice", pa.bool_(), nullable=False),
        pa.field("static_water_mask", pa.bool_(), nullable=False),
    ]
)

HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA = pa.schema(
    [
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("h3_index", pa.string(), nullable=False),
        pa.field("grid_resolution", pa.int8(), nullable=False),
        pa.field("centroid_lat", pa.float64(), nullable=False),
        pa.field("centroid_lon", pa.float64(), nullable=False),
        pa.field("biome_group", pa.string(), nullable=False),
        pa.field("is_polar_ice", pa.bool_(), nullable=False),
        pa.field("static_water_mask", pa.bool_(), nullable=False),
    ]
)

GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA = pa.schema(
    [
        pa.field("merra2_cell_key", pa.int64(), nullable=False),
        pa.field("grid_lat", pa.float64(), nullable=False),
        pa.field("grid_lon", pa.float64(), nullable=False),
        pa.field("grid_resolution_deg", pa.string(), nullable=False),
    ]
)

GOLD_DIM_SENSOR_ARROW_SCHEMA = pa.schema(
    [
        pa.field("sensor_key", pa.int16(), nullable=False),
        pa.field("sensor_code", pa.string(), nullable=False),
        pa.field("instrument", pa.string(), nullable=False),
        pa.field("satellite", pa.string(), nullable=False),
        pa.field("firms_sp_source", pa.string(), nullable=False),
        pa.field("firms_nrt_source", pa.string(), nullable=False),
        pa.field("nominal_nadir_res_m", pa.int16(), nullable=False),
        pa.field("nadir_pixel_area_km2", pa.float32(), nullable=False),
        pa.field("mir_band_name", pa.string(), nullable=False),
        pa.field("tir_band_name", pa.string(), nullable=False),
        pa.field("nominal_overpass_lst", pa.string(), nullable=False),
        pa.field("orbital_drift_flag", pa.bool_(), nullable=False),
        pa.field("valid_from_date", pa.date32(), nullable=False),
        pa.field("valid_to_date", pa.date32(), nullable=False),
        pa.field("is_current", pa.bool_(), nullable=False),
    ]
)

GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA = pa.schema(
    [
        pa.field("obs_mask_key", pa.int16(), nullable=False),
        pa.field("fire_mask_code", pa.int8(), nullable=False),
        pa.field("mask_category", pa.string(), nullable=False),
        pa.field("is_observable_land", pa.bool_(), nullable=False),
        pa.field("is_fire_class", pa.bool_(), nullable=False),
        pa.field("is_cloud", pa.bool_(), nullable=False),
        pa.field("is_geometry_censored", pa.bool_(), nullable=False),
        pa.field("is_water", pa.bool_(), nullable=False),
    ]
)

GOLD_DIM_WEATHER_ARROW_SCHEMA = pa.schema(
    [
        pa.field("weather_key", pa.int64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("merra2_cell_key", pa.int64(), nullable=False),
        pa.field("date_key", pa.int32(), nullable=False),
        pa.field("t2m_c", pa.float32(), nullable=True),
        pa.field("rh2m_pct", pa.float32(), nullable=True),
        pa.field("ws10m_ms", pa.float32(), nullable=True),
        pa.field("wd10m_deg", pa.float32(), nullable=True),
        pa.field("prectotcorr_mm_day", pa.float32(), nullable=True),
        pa.field("gwettop_frac", pa.float32(), nullable=True),
        pa.field("gwetroot_frac", pa.float32(), nullable=True),
        pa.field("vpd_kpa", pa.float32(), nullable=True),
        pa.field("dryness_index_composite", pa.float32(), nullable=True),
        pa.field("processing_tier", pa.string(), nullable=False),
    ]
)

GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA = pa.schema(
    [
        pa.field("veg_land_key", pa.int64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("lc_source_year", pa.int16(), nullable=False),
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("lc_type1_igbp_code", pa.int8(), nullable=False),
        pa.field("lc_type1_label", pa.string(), nullable=False),
        pa.field("fuel_group", pa.string(), nullable=False),
        pa.field("ndvi_16d", pa.float32(), nullable=True),
        pa.field("evi_16d", pa.float32(), nullable=True),
        pa.field("percent_tree_cover", pa.float32(), nullable=True),
        pa.field("percent_non_tree_veg", pa.float32(), nullable=True),
        pa.field("elevation_m", pa.float32(), nullable=True),
        pa.field("slope_deg", pa.float32(), nullable=True),
        pa.field("aspect_deg", pa.float32(), nullable=True),
        pa.field("valid_from_date", pa.date32(), nullable=False),
        pa.field("valid_to_date", pa.date32(), nullable=False),
        pa.field("is_current", pa.bool_(), nullable=False),
    ]
)

GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA = pa.schema(
    [
        pa.field("fire_event_key", pa.string(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("month", pa.int8(), nullable=False),
        pa.field("start_datetime_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("end_datetime_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("centroid_h3_res7", pa.string(), nullable=False),
        pa.field("duration_hours", pa.float32(), nullable=False),
        pa.field("detection_count", pa.uint32(), nullable=False),
        pa.field("peak_frp_harmonized_mw", pa.float32(), nullable=False),
        pa.field("total_fre_gj_proxy", pa.float32(), nullable=False),
        pa.field("observed_by_modis", pa.bool_(), nullable=False),
        pa.field("observed_by_viirs", pa.bool_(), nullable=False),
    ]
)

# ---------------------------------------------------------------------------
# GOLD ML FEATURE STORE, TRAINING SAMPLES & HOTSPOT FORECAST SCHEMAS
# ---------------------------------------------------------------------------
_ML_GRID_FEATURE_FIELDS: list[pa.Field] = [
    pa.field("h3_cell_sk", pa.uint64(), nullable=False),
    pa.field("date_key", pa.int32(), nullable=False),
    pa.field("shard_id", pa.string(), nullable=False),
    pa.field("year", pa.int16(), nullable=False),
    pa.field("month", pa.int8(), nullable=False),
    pa.field("has_fire_label", pa.bool_(), nullable=False),
    pa.field("has_modis_equiv_fire_label", pa.bool_(), nullable=False),
    pa.field("frp_harmonized_mw_label", pa.float32(), nullable=False),
    pa.field("is_sp_finalized", pa.bool_(), nullable=False),
    pa.field("train_eligible", pa.bool_(), nullable=False),
    pa.field("sample_weight", pa.float32(), nullable=False),
    pa.field("vpd_kpa_lag1", pa.float32(), nullable=True),
    pa.field("vpd_kpa_mean_7d", pa.float32(), nullable=True),
    pa.field("vpd_kpa_max_14d", pa.float32(), nullable=True),
    pa.field("vpd_kpa_mean_30d", pa.float32(), nullable=True),
    pa.field("t2m_c_lag1", pa.float32(), nullable=True),
    pa.field("t2m_c_mean_7d", pa.float32(), nullable=True),
    pa.field("precip_sum_7d_mm", pa.float32(), nullable=True),
    pa.field("precip_sum_30d_mm", pa.float32(), nullable=True),
    pa.field("consec_dry_days", pa.int16(), nullable=False),
    pa.field("gwettop_frac_lag1", pa.float32(), nullable=True),
    pa.field("gwettop_delta_7d", pa.float32(), nullable=True),
    pa.field("gwetroot_frac_lag1", pa.float32(), nullable=True),
    pa.field("wind_u_ms_lag1", pa.float32(), nullable=True),
    pa.field("wind_v_ms_lag1", pa.float32(), nullable=True),
    pa.field("ws10m_ms_max_3d", pa.float32(), nullable=True),
    pa.field("neighbor_ring1_fire_cells_t1", pa.uint16(), nullable=False),
    pa.field("neighbor_ring1_max_frp_t1", pa.float32(), nullable=False),
    pa.field("neighbor_ring2_fire_cells_t3", pa.uint16(), nullable=False),
    pa.field("igbp_code", pa.int8(), nullable=False),
    pa.field("lc_source_year", pa.int16(), nullable=False),
    pa.field("fuel_group", pa.string(), nullable=False),
    pa.field("ndvi_16d_shifted_lag", pa.float32(), nullable=True),
    pa.field("ndvi_biome_zscore", pa.float32(), nullable=True),
    pa.field("percent_tree_cover", pa.float32(), nullable=True),
    pa.field("elevation_m", pa.float32(), nullable=True),
    pa.field("slope_deg", pa.float32(), nullable=True),
    pa.field("aspect_sin", pa.float32(), nullable=True),
    pa.field("aspect_cos", pa.float32(), nullable=True),
    pa.field("doy_sin", pa.float32(), nullable=False),
    pa.field("doy_cos", pa.float32(), nullable=False),
    pa.field("abs_latitude", pa.float32(), nullable=False),
    pa.field("solar_declination_cos", pa.float32(), nullable=False),
    pa.field("valid_sensor_passes_t1", pa.uint8(), nullable=False),
    pa.field("clear_land_fraction_t1", pa.float32(), nullable=False),
    pa.field("feature_spec_version", pa.string(), nullable=False),
]

GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA = pa.schema(_ML_GRID_FEATURE_FIELDS)

GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA = pa.schema(
    [
        *_ML_GRID_FEATURE_FIELDS,
        pa.field("sampling_stratum", pa.string(), nullable=False),
        pa.field("sampling_prob", pa.float32(), nullable=False),
        pa.field("is_positive_event", pa.bool_(), nullable=False),
        pa.field("population_base_rate", pa.float32(), nullable=False),
    ]
)

GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("h3_cell_sk", pa.uint64(), nullable=False),
        pa.field("shard_id", pa.string(), nullable=False),
        pa.field("forecast_issue_date", pa.date32(), nullable=False),
        pa.field("target_date", pa.date32(), nullable=False),
        pa.field("horizon_days", pa.int8(), nullable=False),
        pa.field("fire_prob_calibrated", pa.float32(), nullable=False),
        pa.field("expected_frp_mw", pa.float32(), nullable=False),
        pa.field("risk_tier", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("processing_tier_input", pa.string(), nullable=False),
    ]
)

DATASET_SCHEMAS: dict[str, pa.Schema] = {
    "bronze_firms_hotspots": BRONZE_FIRMS_ARROW_SCHEMA,
    "bronze_power_daily": BRONZE_POWER_ARROW_SCHEMA,
    "bronze_ornl_modis_subsets": BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    "bronze_cmr_viirs_granules": BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    "bronze_compact_mask_cells": BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    "bronze_appeears_rasters": BRONZE_APPEEARS_ARROW_SCHEMA,
    "silver_firms_detections": SILVER_FIRMS_ARROW_SCHEMA,
    "silver_observation_masks": SILVER_MASKS_ARROW_SCHEMA,
    "silver_meteorology_daily": SILVER_WEATHER_ARROW_SCHEMA,
    "silver_land_context": SILVER_LAND_ARROW_SCHEMA,
    "fact_fire_detections": GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    "fact_grid_daily_fire_state": GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    "dim_date": GOLD_DIM_DATE_ARROW_SCHEMA,
    "dim_h3_cell": GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    "dim_merra2_grid": GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    "dim_sensor": GOLD_DIM_SENSOR_ARROW_SCHEMA,
    "dim_observation_mask": GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    "dim_weather": GOLD_DIM_WEATHER_ARROW_SCHEMA,
    "dim_vegetation_land": GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    "dim_fire_event": GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    "ml_grid_daily_features": GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    "ml_training_samples": GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    "ml_hotspot_forecasts": GOLD_ML_HOTSPOT_FORECASTS_ARROW_SCHEMA,
}
