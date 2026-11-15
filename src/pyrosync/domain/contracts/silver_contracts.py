"""Silver layer Pandera contracts and Polars domain invariant rules."""

from __future__ import annotations

import pandera.polars as pa_pl
import polars as pl
from pandera.typing import polars as pat


class SilverFirmsContract(pa_pl.DataFrameModel):
    detection_nk: pat.Series[pl.UInt64]
    shard_id: pat.Series[pl.Utf8]
    acq_date: pat.Series[pl.Date]
    latitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-90.0, le=90.0)
    longitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-180.0, le=180.0)
    h3_cell_sk: pat.Series[pl.UInt64]
    bright_mir_k: pat.Series[pl.Float32]
    bright_tir_k: pat.Series[pl.Float32]
    pixel_area_km2: pat.Series[pl.Float32] = pa_pl.Field(gt=0.0)
    frp_mw: pat.Series[pl.Float32] = pa_pl.Field(ge=0.0)
    confidence_pct: pat.Series[pl.UInt8]


class SilverMasksContract(pa_pl.DataFrameModel):
    shard_id: pat.Series[pl.Utf8]
    obs_date: pat.Series[pl.Date]
    h3_cell_sk: pat.Series[pl.UInt64]
    sensor_code: pat.Series[pl.Utf8]
    total_px: pat.Series[pl.UInt32] = pa_pl.Field(gt=0)
    clear_land_fraction: pat.Series[pl.Float32] = pa_pl.Field(ge=0.0, le=1.0)
    qa_valid_fraction: pat.Series[pl.Float32] = pa_pl.Field(ge=0.0, le=1.0)


class SilverWeatherContract(pa_pl.DataFrameModel):
    merra2_cell_key: pat.Series[pl.Int64] = pa_pl.Field(gt=0)
    shard_id: pat.Series[pl.Utf8]
    obs_date: pat.Series[pl.Date]
    merra2_lat: pat.Series[pl.Float64] = pa_pl.Field(ge=-90.0, le=90.0)
    merra2_lon: pat.Series[pl.Float64] = pa_pl.Field(ge=-180.0, le=180.0)


class SilverLandContract(pa_pl.DataFrameModel):
    h3_cell_sk: pat.Series[pl.UInt64]
    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    lc_source_year: pat.Series[pl.Int16]
    valid_from_date: pat.Series[pl.Date]
    valid_to_date: pat.Series[pl.Date]
    lc_type1_igbp_code: pat.Series[pl.Int8]


SILVER_FIRMS_RULES: dict[str, pl.Expr] = {
    "invalid_lat": pl.col("latitude").is_between(-90.0, 90.0),
    "invalid_lon": pl.col("longitude").is_between(-180.0, 180.0),
    "negative_frp": pl.col("frp_mw") >= 0.0,
    "invalid_pixel_area": pl.col("pixel_area_km2") > 0.0,
    "invalid_mir_bt": pl.col("bright_mir_k").is_between(150.0, 600.0),
    "invalid_tir_bt": pl.col("bright_tir_k").is_between(150.0, 500.0),
    "null_confidence": pl.col("confidence_pct").is_not_null(),
}

SILVER_MASKS_RULES: dict[str, pl.Expr] = {
    "zero_total_px": pl.col("total_px") > 0,
    "invalid_clear_frac": pl.col("clear_land_fraction").is_between(0.0, 1.0),
    "invalid_qa_frac": pl.col("qa_valid_fraction").is_between(0.0, 1.0),
    "invalid_fire_mask_range": pl.col("max_fire_mask_code").is_between(0, 9),
}

SILVER_WEATHER_RULES: dict[str, pl.Expr] = {
    "invalid_lat": pl.col("merra2_lat").is_between(-90.0, 90.0),
    "invalid_lon": pl.col("merra2_lon").is_between(-180.0, 180.0),
    "invalid_rh2m": pl.col("rh2m_pct").is_null() | pl.col("rh2m_pct").is_between(0.0, 100.0),
    "negative_wind": pl.col("ws10m_ms").is_null() | (pl.col("ws10m_ms") >= 0.0),
    "negative_precip": pl.col("prectotcorr_mm_day").is_null()
    | (pl.col("prectotcorr_mm_day") >= 0.0),
}

SILVER_LAND_RULES: dict[str, pl.Expr] = {
    "invalid_interval": pl.col("valid_from_date") < pl.col("valid_to_date"),
    "invalid_igbp": pl.col("lc_type1_igbp_code").is_between(0, 17),
    "invalid_ndvi": pl.col("ndvi_16d").is_null() | pl.col("ndvi_16d").is_between(-0.2, 1.0),
    "invalid_evi": pl.col("evi_16d").is_null() | pl.col("evi_16d").is_between(-0.2, 1.0),
    "invalid_tree_cover": pl.col("percent_tree_cover").is_null()
    | pl.col("percent_tree_cover").is_between(0.0, 100.0),
}
