"""Silver meteorology transformer with MERRA-2 snapping and Magnus-Tetens VPD."""

from __future__ import annotations

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import (
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
    safe_positive_int64_hash,
)
from pyrosync.domain.contracts.silver_contracts import SILVER_WEATHER_RULES, SilverWeatherContract
from pyrosync.domain.contracts.validation import split_valid_and_quarantine
from pyrosync.domain.exceptions import SchemaDriftError
from pyrosync.domain.ports.transformers import SilverTransformerPort

MERRA2_LAT_STEP: float = 0.5
MERRA2_LON_STEP: float = 0.625

_POWER_VAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("t2m_raw", "t2m_c"),
    ("rh2m_raw", "rh2m_pct"),
    ("ws10m_raw", "ws10m_ms"),
    ("wd10m_raw", "wd10m_deg"),
    ("prectotcorr_raw", "prectotcorr_mm_day"),
    ("gwettop_raw", "gwettop_frac"),
    ("gwetroot_raw", "gwetroot_frac"),
)
_REQUIRED_BRONZE_POWER_COLS: tuple[str, ...] = (
    "shard_id",
    "merra2_lat",
    "merra2_lon",
    "obs_date_yyyymmdd",
    "t2m_raw",
    "rh2m_raw",
    "ws10m_raw",
    "wd10m_raw",
    "prectotcorr_raw",
    "gwettop_raw",
    "gwetroot_raw",
    "processing_tier",
    "ingestion_id",
    "ingested_at_utc",
)


def snap_merra2_coords_exprs(
    lat_col: str = "merra2_lat",
    lon_col: str = "merra2_lon",
) -> tuple[pl.Expr, pl.Expr]:
    """Snaps WGS84 coordinates onto the 0.5 x 0.625 deg MERRA-2 lattice (-0.0->0, 180->-180)."""
    raw_lat = pl.col(lat_col).cast(pl.Float64, strict=False)
    raw_lon = pl.col(lon_col).cast(pl.Float64, strict=False)
    snapped_lat = ((raw_lat / MERRA2_LAT_STEP).round(0) * MERRA2_LAT_STEP).round(4)
    snapped_lon = ((raw_lon / MERRA2_LON_STEP).round(0) * MERRA2_LON_STEP).round(4)
    clean_lat = pl.when(snapped_lat == 0.0).then(0.0).otherwise(snapped_lat).cast(pl.Float64)
    clean_lon = (
        pl.when(snapped_lon >= 180.0)
        .then(-180.0)
        .when(snapped_lon == 0.0)
        .then(0.0)
        .otherwise(snapped_lon)
        .cast(pl.Float64)
    )
    return clean_lat, clean_lon


def merra2_cell_key_expr(
    lat_col: str = "merra2_lat",
    lon_col: str = "merra2_lon",
) -> pl.Expr:
    """Computes canonical positive Int64 MERRA-2 grid cell key matching Gold dim_merra2_grid."""
    snap_lat, snap_lon = snap_merra2_coords_exprs(lat_col, lon_col)
    return safe_positive_int64_hash(
        pl.struct([snap_lat.alias("grid_lat"), snap_lon.alias("grid_lon")])
    )


def _clean_power_expr(raw_col: str, dest_col: str) -> pl.Expr:
    val = pl.col(raw_col).cast(pl.Float32, strict=False)
    is_bad = (~val.is_finite()) | ((val - (-999.0)).abs() < 1e-3) | ((val - (-99.0)).abs() < 1e-3)
    return pl.when(is_bad).then(pl.lit(None, dtype=pl.Float32)).otherwise(val).alias(dest_col)


class SilverWeatherTransformer(SilverTransformerPort):
    """Transforms Bronze NASA POWER MERRA-2 daily frames into Silver meteorology Parquet."""

    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        schema = bronze_lf.collect_schema()
        for col_name in _REQUIRED_BRONZE_POWER_COLS:
            if col_name not in schema:
                raise SchemaDriftError(
                    f"Missing required column '{col_name}' for SilverWeatherTransformer"
                )

        snap_lat_expr, snap_lon_expr = snap_merra2_coords_exprs("_raw_lat", "_raw_lon")
        key_expr = merra2_cell_key_expr("_raw_lat", "_raw_lon")

        # Magnus-Tetens saturation vapor pressure es(T) [kPa]
        t_c = pl.col("t2m_c").cast(pl.Float64)
        rh_pct = pl.col("rh2m_pct").cast(pl.Float64)
        es_kpa = 0.6108 * ((17.27 * t_c) / (t_c + 237.3)).exp()
        vpd_expr = (
            pl.when(t_c.is_not_null() & rh_pct.is_not_null() & (t_c > -237.0))
            .then((es_kpa * (1.0 - rh_pct / 100.0)).clip(0.0, None))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .cast(pl.Float32)
            .alias("vpd_kpa")
        )

        moisture_fallback = pl.col("gwetroot_frac").fill_null(pl.col("gwettop_frac")).fill_null(0.5)
        dryness_expr = (
            pl.when(pl.col("vpd_kpa").is_not_null())
            .then(
                0.6 * (pl.col("vpd_kpa") / 4.0).clip(0.0, 2.0)
                + 0.4 * (1.0 - moisture_fallback).clip(0.0, 1.0)
            )
            .otherwise(pl.lit(None, dtype=pl.Float32))
            .cast(pl.Float32)
            .alias("dryness_index_composite")
        )

        obs_date_expr = (
            pl.col("obs_date_yyyymmdd")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_date("%Y%m%d", strict=False)
            .alias("obs_date")
        )

        # Keep raw coordinates alongside snapped ones so invalid coords quarantine cleanly
        raw_lat_expr = pl.col("merra2_lat").cast(pl.Float64, strict=False)
        raw_lon_expr = pl.col("merra2_lon").cast(pl.Float64, strict=False)
        clean_lat_for_key = (
            pl.when(raw_lat_expr.is_finite() & raw_lat_expr.is_between(-90.0, 90.0))
            .then(raw_lat_expr)
            .otherwise(0.0)
        )
        clean_lon_for_key = (
            pl.when(raw_lon_expr.is_finite() & raw_lon_expr.is_between(-180.0, 180.0))
            .then(raw_lon_expr)
            .otherwise(0.0)
        )

        enriched = (
            bronze_lf.with_columns(
                clean_lat_for_key.alias("_raw_lat"),
                clean_lon_for_key.alias("_raw_lon"),
                raw_lat_expr.alias("_orig_lat"),
                raw_lon_expr.alias("_orig_lon"),
                obs_date_expr,
                *(_clean_power_expr(src, dst) for src, dst in _POWER_VAR_PAIRS),
            )
            .with_columns(
                key_expr.alias("merra2_cell_key"),
                pl.when(
                    pl.col("_orig_lat").is_finite() & pl.col("_orig_lat").is_between(-90.0, 90.0)
                )
                .then(snap_lat_expr)
                .otherwise(pl.col("_orig_lat"))
                .alias("merra2_lat"),
                pl.when(
                    pl.col("_orig_lon").is_finite() & pl.col("_orig_lon").is_between(-180.0, 180.0)
                )
                .then(snap_lon_expr)
                .otherwise(pl.col("_orig_lon"))
                .alias("merra2_lon"),
                pl.col("obs_date").dt.year().cast(pl.Int16).alias("year"),
                pl.col("obs_date").dt.month().cast(pl.Int8).alias("month"),
                vpd_expr,
            )
            .with_columns(dryness_expr)
        )

        rules = {
            **SILVER_WEATHER_RULES,
            "invalid_lat": pl.col("merra2_lat").is_finite()
            & pl.col("merra2_lat").is_between(-90.0, 90.0),
            "invalid_lon": (
                pl.col("merra2_lon").is_finite() & pl.col("merra2_lon").is_between(-180.0, 180.0)
            ),
            "invalid_obs_date": pl.col("obs_date").is_not_null(),
        }
        valid_lf, quarantine_lf = split_valid_and_quarantine(enriched, rules, SilverWeatherContract)
        quarantine_clean = quarantine_lf.drop(["_raw_lat", "_raw_lon", "_orig_lat", "_orig_lon"])

        silver_schema = arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
        deduped_lf = (
            valid_lf.sort(
                ["merra2_cell_key", "shard_id", "obs_date", "processing_tier", "ingested_at_utc"],
                descending=[False, False, False, False, True],
            )
            .filter(
                pl.int_range(pl.len()).over(
                    ["merra2_cell_key", "shard_id", "obs_date", "processing_tier"]
                )
                == 0
            )
            .select(list(silver_schema.names()))
            .cast(silver_schema)
        )
        return deduped_lf, quarantine_clean
