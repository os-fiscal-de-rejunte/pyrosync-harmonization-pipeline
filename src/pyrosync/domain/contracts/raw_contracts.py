"""Pandera Polars DataFrameModel contracts for Bronze raw payloads."""

from __future__ import annotations

import pandera.polars as pa_pl
import polars as pl
from pandera.typing import polars as pat


class BronzeFirmsContract(pa_pl.DataFrameModel):
    """Schema contract for lossless 14-col NRT and 15-col SP FIRMS Bronze rows."""

    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    month: pat.Series[pl.Int8]
    latitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-90.0, le=90.0)
    longitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-180.0, le=180.0)
    bright_mir_raw_k: pat.Series[pl.Float32]
    bright_tir_raw_k: pat.Series[pl.Float32]
    scan: pat.Series[pl.Float32] = pa_pl.Field(gt=0.0)
    track: pat.Series[pl.Float32] = pa_pl.Field(gt=0.0)
    acq_date: pat.Series[pl.Utf8]
    acq_time: pat.Series[pl.Utf8]
    satellite: pat.Series[pl.Utf8]
    instrument: pat.Series[pl.Utf8]
    confidence_raw: pat.Series[pl.Utf8]
    version: pat.Series[pl.Utf8]
    frp: pat.Series[pl.Float32] = pa_pl.Field(ge=0.0)
    daynight: pat.Series[pl.Utf8]
    type_raw: pat.Series[pl.Int8] = pa_pl.Field(nullable=True)


class BronzePowerContract(pa_pl.DataFrameModel):
    """Schema contract for NASA POWER MERRA-2 daily Bronze rows."""

    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    month: pat.Series[pl.Int8]
    merra2_lat: pat.Series[pl.Float64] = pa_pl.Field(ge=-90.0, le=90.0)
    merra2_lon: pat.Series[pl.Float64] = pa_pl.Field(ge=-180.0, le=180.0)
    obs_date_yyyymmdd: pat.Series[pl.Utf8]
    t2m_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    rh2m_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    ws10m_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    wd10m_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    prectotcorr_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    gwettop_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    gwetroot_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)


class BronzeMaskPixelsContract(pa_pl.DataFrameModel):
    """Schema contract for decoded MODIS/VIIRS pixel-level observation mask Bronze rows."""

    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    month: pat.Series[pl.Int8]
    obs_date: pat.Series[pl.Date]
    sensor_code: pat.Series[pl.Utf8]
    latitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-90.0, le=90.0)
    longitude: pat.Series[pl.Float64] = pa_pl.Field(ge=-180.0, le=180.0)
    fire_mask_code: pat.Series[pl.UInt8]
    qa_raw: pat.Series[pl.UInt32]
    max_frp_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)


class BronzeAppeearsContract(pa_pl.DataFrameModel):
    """Schema contract for AppEEARS zonal H3 land/topography Bronze rows."""

    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    lc_source_year: pat.Series[pl.Int16]
    h3_cell_sk: pat.Series[pl.UInt64]
    h3_index: pat.Series[pl.Utf8]
    obs_date: pat.Series[pl.Date]
    product_id: pat.Series[pl.Utf8]
    layer_name: pat.Series[pl.Utf8]
    value_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    slope_deg_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
    aspect_deg_raw: pat.Series[pl.Float32] = pa_pl.Field(nullable=True)
