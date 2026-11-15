"""AppEEARS GeoTIFF zonal H3 Res 7 decoder with NASADEM Horn 3x3 slope/aspect."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import polars_h3 as plh3
import pyproj
import rasterio
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_APPEEARS_ARROW_SCHEMA
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.value_objects import IngestionAudit
from pyrosync.domain.policies.global_sharding import resolve_shard_id_expr
from pyrosync.domain.ports.decoders import RasterSwathDecoderPort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
    shard_polygon_mask,
)
from pyrosync.infrastructure.decoders.sinusoidal_proj import R_EARTH_M

_DOY_RE = re.compile(r"(?:doy|A)(\d{4})(\d{3})", re.IGNORECASE)
_KNOWN_LAYERS: tuple[str, ...] = (
    "LC_Type1",
    "NDVI",
    "EVI",
    "VI_Quality",
    "Percent_Tree_Cover",
    "NASADEM_HGT",
)
_CATEGORICAL_HINTS = ("lc_type", "mcd12q1", "vi_quality", "pixel_reliability", "_qa")
_VI_SCALE_HINTS = ("ndvi", "evi")


def _infer_layer_name(blob_path: Path, explicit: str | None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    stem = blob_path.stem
    for candidate in _KNOWN_LAYERS:
        if candidate.lower() in stem.lower():
            return candidate
    return stem


def _infer_obs_date(blob_path: Path, product: str, tags: dict[str, str]) -> date:
    if "obs_date" in tags:
        return date.fromisoformat(tags["obs_date"].strip()[:10])
    match = _DOY_RE.search(blob_path.name)
    if match is not None:
        yr, doy = int(match.group(1)), int(match.group(2))
        return (datetime(yr, 1, 1) + timedelta(days=doy - 1)).date()
    if "nasadem" in product.lower() or "nasadem" in blob_path.name.lower():
        return date(2000, 2, 11)
    return date(2000, 1, 1)


def compute_horn_slope_aspect(
    dem_2d: NDArray[np.float64],
    transform: rasterio.Affine,
    crs: rasterio.CRS | None,
    lat_2d: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes Horn (1981) 3x3 terrain slope (deg) and azimuth aspect (deg CW from North)."""
    nrows, ncols = dem_2d.shape
    slope_out = np.full((nrows, ncols), np.nan, dtype=np.float64)
    aspect_out = np.full((nrows, ncols), np.nan, dtype=np.float64)
    if nrows < 3 or ncols < 3:
        return slope_out, aspect_out

    if crs is None or crs.is_geographic:
        deg_to_m = (math.pi / 180.0) * R_EARTH_M
        dy_m: float = abs(float(transform.e)) * deg_to_m
        dx_m: float | NDArray[np.float64] = (
            abs(float(transform.a))
            * deg_to_m
            * np.maximum(np.cos(np.radians(lat_2d[1:-1, 1:-1])), 1e-6)
        )
    else:
        unit_scale = float(crs.linear_units_factor[1]) if crs.linear_units_factor else 1.0
        dx_m = abs(float(transform.a)) * unit_scale
        dy_m = abs(float(transform.e)) * unit_scale

    a = dem_2d[:-2, :-2]
    b = dem_2d[:-2, 1:-1]
    c = dem_2d[:-2, 2:]
    d = dem_2d[1:-1, :-2]
    e_center = dem_2d[1:-1, 1:-1]
    f = dem_2d[1:-1, 2:]
    g = dem_2d[2:, :-2]
    h = dem_2d[2:, 1:-1]
    i = dem_2d[2:, 2:]

    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(c)
        & np.isfinite(d)
        & np.isfinite(e_center)
        & np.isfinite(f)
        & np.isfinite(g)
        & np.isfinite(h)
        & np.isfinite(i)
    )
    dz_dx_east = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx_m)
    north_sign = 1.0 if float(transform.e) < 0.0 else -1.0
    dz_dy_north = north_sign * ((a + 2.0 * b + c) - (g + 2.0 * h + i)) / (8.0 * dy_m)

    grad_mag = np.hypot(dz_dx_east, dz_dy_north)
    slope_deg = np.degrees(np.arctan(grad_mag))
    # Downhill direction vector (-dz/dx_east, -dz/dy_north), clockwise from North = 0 deg
    aspect_deg = np.degrees(np.arctan2(-dz_dx_east, -dz_dy_north)) % 360.0
    aspect_deg = np.where(aspect_deg >= 360.0, 0.0, aspect_deg)

    slope_out[1:-1, 1:-1] = np.where(valid, slope_deg, np.nan)
    aspect_out[1:-1, 1:-1] = np.where(valid & (grad_mag > 1e-12), aspect_deg, np.nan)
    return slope_out, aspect_out


_compute_horn_slope_aspect = compute_horn_slope_aspect


def circular_mean_aspect_expr(aspect_col: str = "aspect_deg_raw") -> pl.Expr:
    """Circular mean terrain aspect in [0, 360) deg from vector components."""
    sin_mean = pl.col(aspect_col).radians().sin().mean()
    cos_mean = pl.col(aspect_col).radians().cos().mean()
    raw_deg = (pl.arctan2(sin_mean, cos_mean).degrees() + 360.0) % 360.0
    norm_deg = pl.when(raw_deg >= 360.0).then(0.0).otherwise(raw_deg)
    return (
        pl.when(
            sin_mean.is_not_null()
            & cos_mean.is_not_null()
            & ((sin_mean.pow(2) + cos_mean.pow(2)) > 1e-12)
        )
        .then(norm_deg)
        .otherwise(pl.lit(None))
        .cast(pl.Float32)
        .alias(aspect_col)
    )


class GeoTiffAppeearsDecoder(RasterSwathDecoderPort):
    """Decodes AppEEARS GeoTIFF layers onto conformed H3 cells for BRONZE_APPEEARS."""

    def __init__(self, grid_resolution: int = 6) -> None:
        self._grid_resolution = grid_resolution

    def decode_file(
        self,
        blob_path: Path,
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
        *,
        layer_name: str | None = None,
        obs_date: date | None = None,
        grid_resolution: int | None = None,
    ) -> pl.LazyFrame:
        resolved_layer = _infer_layer_name(blob_path, layer_name)
        target_res = grid_resolution if grid_resolution is not None else self._grid_resolution
        is_dem = "nasadem" in product.lower() or "nasadem" in resolved_layer.lower()
        is_categorical = any(hint in resolved_layer.lower() for hint in _CATEGORICAL_HINTS)

        with rasterio.open(blob_path) as src:
            raw_band = src.read(1)
            raw_dtype = raw_band.dtype
            band_f64 = raw_band.astype(np.float64)
            tags = {str(k): str(v) for k, v in src.tags().items()}
            resolved_date = obs_date or _infer_obs_date(blob_path, product, tags)

            nodata = src.nodata
            if nodata is not None and not np.isnan(nodata):
                band_f64 = np.where(raw_band == nodata, np.nan, band_f64)

            scale = float(src.scales[0]) if src.scales else 1.0
            offset = float(src.offsets[0]) if src.offsets else 0.0
            if scale != 1.0 or offset != 0.0:
                band_f64 = band_f64 * scale + offset
            elif any(hint in resolved_layer.lower() for hint in _VI_SCALE_HINTS):
                has_finite = bool(np.any(np.isfinite(band_f64)))
                is_int_vi = np.issubdtype(raw_dtype, np.integer)
                if is_int_vi or (has_finite and float(np.nanmax(np.abs(band_f64))) > 2.0):
                    band_f64 = np.where(
                        (band_f64 < -2000.0) | (band_f64 > 10000.0),
                        np.nan,
                        band_f64 * 0.0001,
                    )

            nrows, ncols = band_f64.shape
            cols_1d = np.arange(ncols, dtype=np.float64) + 0.5
            rows_1d = np.arange(nrows, dtype=np.float64) + 0.5
            col_2d, row_2d = np.meshgrid(cols_1d, rows_1d)
            tf = src.transform
            xs_2d = float(tf.c) + col_2d * float(tf.a) + row_2d * float(tf.b)
            ys_2d = float(tf.f) + col_2d * float(tf.d) + row_2d * float(tf.e)

            if src.crs is not None and src.crs.to_epsg() != 4326:
                transformer = pyproj.Transformer.from_crs(
                    src.crs.to_wkt(), "EPSG:4326", always_xy=True
                )
                lon_raw, lat_raw = transformer.transform(xs_2d, ys_2d)
                lon_2d = np.asarray(lon_raw, dtype=np.float64)
                lat_2d = np.asarray(lat_raw, dtype=np.float64)
            else:
                lon_2d = xs_2d
                lat_2d = ys_2d

            if is_dem:
                slope_2d, aspect_2d = compute_horn_slope_aspect(band_f64, tf, src.crs, lat_2d)
            else:
                slope_2d = np.full((nrows, ncols), np.nan, dtype=np.float64)
                aspect_2d = np.full((nrows, ncols), np.nan, dtype=np.float64)

        valid = np.isfinite(band_f64) & shard_polygon_mask(shard, lon_2d, lat_2d)
        if not np.any(valid):
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

        flat_valid = valid.ravel()
        px_df = pl.DataFrame(
            {
                "latitude": pl.Series(lat_2d.ravel()[flat_valid], dtype=pl.Float64),
                "longitude": pl.Series(lon_2d.ravel()[flat_valid], dtype=pl.Float64),
                "value_raw": pl.Series(
                    band_f64.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "slope_deg_raw": pl.Series(
                    slope_2d.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "aspect_deg_raw": pl.Series(
                    aspect_2d.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
            }
        )

        val_agg = (
            pl.col("value_raw").drop_nulls().mode().first().cast(pl.Float32).alias("value_raw")
            if is_categorical
            else pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw")
        )
        aggs: list[pl.Expr] = [val_agg]
        if is_dem:
            aggs.append(pl.col("slope_deg_raw").mean().cast(pl.Float32).alias("slope_deg_raw"))
            aggs.append(circular_mean_aspect_expr("aspect_deg_raw"))
        else:
            aggs.extend(
                [
                    pl.lit(None, dtype=pl.Float32).alias("slope_deg_raw"),
                    pl.lit(None, dtype=pl.Float32).alias("aspect_deg_raw"),
                ]
            )

        grouped = (
            px_df.lazy()
            .with_columns(
                plh3.latlng_to_cell(
                    "latitude", "longitude", target_res, return_dtype=pl.UInt64
                ).alias("h3_cell_sk")
            )
            .group_by("h3_cell_sk")
            .agg(aggs)
            .with_columns(
                pl.lit(shard.shard_id).cast(pl.Utf8).alias("shard_id"),
                pl.lit(resolved_date.year).cast(pl.Int16).alias("year"),
                plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index"),
                pl.lit(resolved_date).cast(pl.Date).alias("obs_date"),
                pl.lit(resolved_date.year).cast(pl.Int16).alias("lc_source_year"),
                pl.lit(product).cast(pl.Utf8).alias("product_id"),
                pl.lit(resolved_layer).cast(pl.Utf8).alias("layer_name"),
            )
        )
        return attach_audit_and_align(grouped, audit, BRONZE_APPEEARS_ARROW_SCHEMA)

    def decode_file_global(
        self,
        blob_path: Path,
        product: str,
        audit: IngestionAudit,
        *,
        layer_name: str | None = None,
        obs_date: date | None = None,
        target_year: int | None = None,
        lc_source_year: int | None = None,
        grid_resolution: int | None = None,
        shard_resolution: int = 1,
        target_shards: tuple[str, ...] = (),
    ) -> pl.LazyFrame:
        """Decodes a multi-shard GeoTIFF assigning vectorized Res-1 shard_id per pixel."""
        resolved_layer = _infer_layer_name(blob_path, layer_name)
        target_res = grid_resolution if grid_resolution is not None else self._grid_resolution
        is_dem = (
            "nasadem" in product.lower()
            or "nasadem" in resolved_layer.lower()
            or "copernicus_dem" in product.lower()
        )
        is_categorical = any(hint in resolved_layer.lower() for hint in _CATEGORICAL_HINTS)

        with rasterio.open(blob_path) as src:
            raw_band = src.read(1)
            raw_dtype = raw_band.dtype
            band_f64 = raw_band.astype(np.float64)
            tags = {str(k): str(v) for k, v in src.tags().items()}
            resolved_date = obs_date or _infer_obs_date(blob_path, product, tags)

            nodata = src.nodata
            if nodata is not None and not np.isnan(nodata):
                band_f64 = np.where(raw_band == nodata, np.nan, band_f64)

            scale = float(src.scales[0]) if src.scales else 1.0
            offset = float(src.offsets[0]) if src.offsets else 0.0
            if scale != 1.0 or offset != 0.0:
                band_f64 = band_f64 * scale + offset
            elif any(hint in resolved_layer.lower() for hint in _VI_SCALE_HINTS):
                has_finite = bool(np.any(np.isfinite(band_f64)))
                if np.issubdtype(raw_dtype, np.integer) or (
                    has_finite and float(np.nanmax(np.abs(band_f64))) > 2.0
                ):
                    band_f64 = np.where(
                        (band_f64 < -2000.0) | (band_f64 > 10000.0),
                        np.nan,
                        band_f64 * 0.0001,
                    )

            nrows, ncols = band_f64.shape
            cols_1d = np.arange(ncols, dtype=np.float64) + 0.5
            rows_1d = np.arange(nrows, dtype=np.float64) + 0.5
            col_2d, row_2d = np.meshgrid(cols_1d, rows_1d)
            tf = src.transform
            xs_2d = float(tf.c) + col_2d * float(tf.a) + row_2d * float(tf.b)
            ys_2d = float(tf.f) + col_2d * float(tf.d) + row_2d * float(tf.e)
            if src.crs is not None and src.crs.to_epsg() != 4326:
                transformer = pyproj.Transformer.from_crs(
                    src.crs.to_wkt(), "EPSG:4326", always_xy=True
                )
                lon_raw, lat_raw = transformer.transform(xs_2d, ys_2d)
                lon_2d = np.asarray(lon_raw, dtype=np.float64)
                lat_2d = np.asarray(lat_raw, dtype=np.float64)
            else:
                lon_2d = xs_2d
                lat_2d = ys_2d

            lon_2d = np.where(lon_2d >= 180.0, -180.0, np.where(lon_2d < -180.0, -180.0, lon_2d))
            if is_dem:
                slope_2d, aspect_2d = compute_horn_slope_aspect(band_f64, tf, src.crs, lat_2d)
            else:
                slope_2d = np.full((nrows, ncols), np.nan, dtype=np.float64)
                aspect_2d = np.full((nrows, ncols), np.nan, dtype=np.float64)

        valid = np.isfinite(band_f64) & np.isfinite(lat_2d) & np.isfinite(lon_2d)
        if not np.any(valid):
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

        flat_valid = valid.ravel()
        px_df = pl.DataFrame(
            {
                "latitude": pl.Series(lat_2d.ravel()[flat_valid], dtype=pl.Float64),
                "longitude": pl.Series(lon_2d.ravel()[flat_valid], dtype=pl.Float64),
                "value_raw": pl.Series(
                    band_f64.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "slope_deg_raw": pl.Series(
                    slope_2d.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "aspect_deg_raw": pl.Series(
                    aspect_2d.ravel()[flat_valid].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
            }
        )
        val_agg = (
            pl.col("value_raw").drop_nulls().mode().first().cast(pl.Float32).alias("value_raw")
            if is_categorical
            else pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw")
        )
        aggs: list[pl.Expr] = [val_agg]
        if is_dem:
            aggs.append(pl.col("slope_deg_raw").mean().cast(pl.Float32).alias("slope_deg_raw"))
            aggs.append(circular_mean_aspect_expr("aspect_deg_raw"))
        else:
            aggs.extend(
                [
                    pl.lit(None, dtype=pl.Float32).alias("slope_deg_raw"),
                    pl.lit(None, dtype=pl.Float32).alias("aspect_deg_raw"),
                ]
            )

        out_year = target_year if target_year is not None else resolved_date.year
        out_lc_year = lc_source_year if lc_source_year is not None else resolved_date.year
        grouped = (
            px_df.lazy()
            .with_columns(
                plh3.latlng_to_cell(
                    "latitude", "longitude", target_res, return_dtype=pl.UInt64
                ).alias("h3_cell_sk"),
                resolve_shard_id_expr("latitude", "longitude", shard_res=shard_resolution).alias(
                    "shard_id"
                ),
            )
            .group_by(["shard_id", "h3_cell_sk"])
            .agg(aggs)
            .with_columns(
                pl.lit(out_year).cast(pl.Int16).alias("year"),
                plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index"),
                pl.lit(resolved_date).cast(pl.Date).alias("obs_date"),
                pl.lit(out_lc_year).cast(pl.Int16).alias("lc_source_year"),
                pl.lit(product).cast(pl.Utf8).alias("product_id"),
                pl.lit(resolved_layer).cast(pl.Utf8).alias("layer_name"),
            )
        )
        if target_shards:
            grouped = grouped.filter(pl.col("shard_id").is_in(list(target_shards)))
        return attach_audit_and_align(grouped, audit, BRONZE_APPEEARS_ARROW_SCHEMA)
