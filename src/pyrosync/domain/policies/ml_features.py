"""Causal domain transformations for wildfire ML grid features without future leakage."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import polars_h3 as plh3


def compute_causal_weather_features(
    weather_lf: pl.LazyFrame,
    target_merra_keys_lf: pl.LazyFrame,
    *,
    start_date: date,
    end_date: date,
    dry_streak_lookback_days: int = 180,
) -> pl.LazyFrame:
    """Computes strict <= (t-1) MERRA-2 lags, rolling windows, and 180d dry streak per cell."""
    lookback_start = start_date - timedelta(days=dry_streak_lookback_days)
    # Start spine 1 day earlier so lookback-day-1 has a missing sentinel if all 180 days are dry.
    spine_start = lookback_start - timedelta(days=1)

    dedup_weather_lf = (
        weather_lf.with_columns(
            pl.col("date_key").cast(pl.Utf8).str.to_date("%Y%m%d").alias("obs_date"),
            (
                -pl.col("ws10m_ms").cast(pl.Float64)
                * (pl.col("wd10m_deg").cast(pl.Float64) * (math.pi / 180.0)).sin()
            )
            .cast(pl.Float32)
            .alias("_wind_u"),
            (
                -pl.col("ws10m_ms").cast(pl.Float64)
                * (pl.col("wd10m_deg").cast(pl.Float64) * (math.pi / 180.0)).cos()
            )
            .cast(pl.Float32)
            .alias("_wind_v"),
        )
        .filter((pl.col("obs_date") >= spine_start) & (pl.col("obs_date") <= end_date))
        .sort(["merra2_cell_key", "obs_date"])
        .unique(subset=["merra2_cell_key", "obs_date"], keep="last")
        .select(
            [
                "merra2_cell_key",
                "obs_date",
                "t2m_c",
                "ws10m_ms",
                "prectotcorr_mm_day",
                "gwettop_frac",
                "gwetroot_frac",
                "vpd_kpa",
                "_wind_u",
                "_wind_v",
            ]
        )
    )

    dates_spine = pl.DataFrame(
        {"obs_date": pl.date_range(spine_start, end_date, interval="1d", eager=True)}
    ).lazy()
    active_keys = target_merra_keys_lf.select(pl.col("merra2_cell_key").cast(pl.Int64)).unique()
    spine_lf = (
        active_keys.join(dates_spine, how="cross")
        .join(dedup_weather_lf, on=["merra2_cell_key", "obs_date"], how="left")
        .sort(["merra2_cell_key", "obs_date"])
    )

    # Strictly causal 1-day lags & continuous dry-day streak ending at (t - 1)
    break_date = (
        pl.when(pl.col("prectotcorr_mm_day").is_null() | (pl.col("prectotcorr_mm_day") >= 1.0))
        .then(pl.col("obs_date"))
        .otherwise(None)
    )
    obs_date_nn = (
        pl.when(pl.col("prectotcorr_mm_day").is_not_null()).then(pl.col("obs_date")).otherwise(None)
    )
    lags_lf = (
        spine_lf.with_columns(
            pl.col("vpd_kpa")
            .shift(1)
            .over("merra2_cell_key")
            .cast(pl.Float32)
            .alias("vpd_kpa_lag1"),
            pl.col("t2m_c").shift(1).over("merra2_cell_key").cast(pl.Float32).alias("t2m_c_lag1"),
            pl.col("gwettop_frac")
            .shift(1)
            .over("merra2_cell_key")
            .cast(pl.Float32)
            .alias("gwettop_frac_lag1"),
            (
                pl.col("gwettop_frac").shift(1).over("merra2_cell_key")
                - pl.col("gwettop_frac").shift(8).over("merra2_cell_key")
            )
            .cast(pl.Float32)
            .alias("gwettop_delta_7d"),
            pl.col("gwetroot_frac")
            .shift(1)
            .over("merra2_cell_key")
            .cast(pl.Float32)
            .alias("gwetroot_frac_lag1"),
            pl.col("_wind_u")
            .shift(1)
            .over("merra2_cell_key")
            .cast(pl.Float32)
            .alias("wind_u_ms_lag1"),
            pl.col("_wind_v")
            .shift(1)
            .over("merra2_cell_key")
            .cast(pl.Float32)
            .alias("wind_v_ms_lag1"),
            break_date.shift(1).forward_fill().over("merra2_cell_key").alias("_last_break"),
            obs_date_nn.cum_min()
            .over("merra2_cell_key")
            .shift(1)
            .over("merra2_cell_key")
            .alias("_earliest_obs"),
        )
        .with_columns(
            pl.when(pl.col("_earliest_obs").is_null())
            .then(pl.lit(0, dtype=pl.Int16))
            .when(pl.col("_last_break").is_not_null())
            .then((pl.col("obs_date") - pl.col("_last_break")).dt.total_days() - 1)
            .otherwise((pl.col("obs_date") - pl.col("_earliest_obs")).dt.total_days())
            .clip(0, dry_streak_lookback_days)
            .cast(pl.Int16)
            .alias("consec_dry_days")
        )
        .filter((pl.col("obs_date") >= start_date) & (pl.col("obs_date") <= end_date))
    )

    def _masked_sum(col_name: str, alias: str) -> pl.Expr:
        return (
            pl.when(pl.col(col_name).count() > 0)
            .then(pl.col(col_name).sum())
            .otherwise(None)
            .cast(pl.Float32)
            .alias(alias)
        )

    roll3 = spine_lf.rolling(
        index_column="obs_date", period="3d", closed="left", group_by="merra2_cell_key"
    ).agg(pl.col("ws10m_ms").max().cast(pl.Float32).alias("ws10m_ms_max_3d"))
    roll7 = spine_lf.rolling(
        index_column="obs_date", period="7d", closed="left", group_by="merra2_cell_key"
    ).agg(
        pl.col("vpd_kpa").mean().cast(pl.Float32).alias("vpd_kpa_mean_7d"),
        pl.col("t2m_c").mean().cast(pl.Float32).alias("t2m_c_mean_7d"),
        _masked_sum("prectotcorr_mm_day", "precip_sum_7d_mm"),
    )
    roll14 = spine_lf.rolling(
        index_column="obs_date", period="14d", closed="left", group_by="merra2_cell_key"
    ).agg(pl.col("vpd_kpa").max().cast(pl.Float32).alias("vpd_kpa_max_14d"))
    roll30 = spine_lf.rolling(
        index_column="obs_date", period="30d", closed="left", group_by="merra2_cell_key"
    ).agg(
        pl.col("vpd_kpa").mean().cast(pl.Float32).alias("vpd_kpa_mean_30d"),
        _masked_sum("prectotcorr_mm_day", "precip_sum_30d_mm"),
    )

    join_keys = ["merra2_cell_key", "obs_date"]
    return (
        lags_lf.join(roll3, on=join_keys, how="left")
        .join(roll7, on=join_keys, how="left")
        .join(roll14, on=join_keys, how="left")
        .join(roll30, on=join_keys, how="left")
        .with_columns(pl.col("obs_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key"))
        .select(
            [
                "merra2_cell_key",
                "date_key",
                "vpd_kpa_lag1",
                "vpd_kpa_mean_7d",
                "vpd_kpa_max_14d",
                "vpd_kpa_mean_30d",
                "t2m_c_lag1",
                "t2m_c_mean_7d",
                "precip_sum_7d_mm",
                "precip_sum_30d_mm",
                "consec_dry_days",
                "gwettop_frac_lag1",
                "gwettop_delta_7d",
                "gwetroot_frac_lag1",
                "wind_u_ms_lag1",
                "wind_v_ms_lag1",
                "ws10m_ms_max_3d",
            ]
        )
    )


def compute_sparse_neighbor_fire_features(
    halo_grid_lf: pl.LazyFrame,
    *,
    start_date: date,
    end_date: date,
) -> pl.LazyFrame:
    """Computes pentagon-safe inverted sparse Ring-1 (t-1) and Ring-2 ([t-3, t-1]) features."""
    ring2_lookback_start = start_date - timedelta(days=3)
    ring1_lookback_start = start_date - timedelta(days=1)

    fires_lf = (
        halo_grid_lf.filter((pl.col("h3_cell_sk") != 0) & (pl.col("total_detections_raw") > 0))
        .with_columns(pl.col("date_key").cast(pl.Utf8).str.to_date("%Y%m%d").alias("fire_date"))
        .filter((pl.col("fire_date") >= ring2_lookback_start) & (pl.col("fire_date") < end_date))
        .group_by(["h3_cell_sk", "fire_date"])
        .agg(pl.col("sum_frp_harmonized_mw").max().cast(pl.Float32))
    )

    ring1_lf = (
        fires_lf.filter(pl.col("fire_date") >= ring1_lookback_start)
        .with_columns(
            plh3.grid_disk(pl.col("h3_cell_sk"), 1).alias("_ring1_targets"),
            (pl.col("fire_date") + pl.duration(days=1)).alias("date_utc"),
        )
        .explode("_ring1_targets", empty_as_null=False)
        .filter(pl.col("_ring1_targets") != pl.col("h3_cell_sk"))
        .filter((pl.col("date_utc") >= start_date) & (pl.col("date_utc") <= end_date))
        .group_by([pl.col("_ring1_targets").alias("neighbor_sk"), "date_utc"])
        .agg(
            pl.col("h3_cell_sk").n_unique().cast(pl.UInt16).alias("neighbor_ring1_fire_cells_t1"),
            pl.col("sum_frp_harmonized_mw")
            .max()
            .cast(pl.Float32)
            .alias("neighbor_ring1_max_frp_t1"),
        )
    )

    offsets_lf = pl.DataFrame({"_offset": [1, 2, 3]}).lazy()
    ring2_lf = (
        fires_lf.with_columns(
            plh3.grid_disk(pl.col("h3_cell_sk"), 2)
            .list.set_difference(plh3.grid_disk(pl.col("h3_cell_sk"), 1))
            .alias("_ring2_targets")
        )
        .explode("_ring2_targets", empty_as_null=False)
        .join(offsets_lf, how="cross")
        .with_columns((pl.col("fire_date") + pl.duration(days=pl.col("_offset"))).alias("date_utc"))
        .filter((pl.col("date_utc") >= start_date) & (pl.col("date_utc") <= end_date))
        .group_by([pl.col("_ring2_targets").alias("neighbor_sk"), "date_utc"])
        .agg(pl.col("h3_cell_sk").n_unique().cast(pl.UInt16).alias("neighbor_ring2_fire_cells_t3"))
    )

    return (
        ring1_lf.join(ring2_lf, on=["neighbor_sk", "date_utc"], how="full", coalesce=True)
        .with_columns(
            pl.col("neighbor_sk").cast(pl.UInt64).alias("h3_cell_sk"),
            pl.col("date_utc").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key"),
            pl.col("neighbor_ring1_fire_cells_t1").fill_null(0).cast(pl.UInt16),
            pl.col("neighbor_ring1_max_frp_t1").fill_null(0.0).cast(pl.Float32),
            pl.col("neighbor_ring2_fire_cells_t3").fill_null(0).cast(pl.UInt16),
        )
        .select(
            [
                "h3_cell_sk",
                "date_key",
                "neighbor_ring1_fire_cells_t1",
                "neighbor_ring1_max_frp_t1",
                "neighbor_ring2_fire_cells_t3",
            ]
        )
    )


def compute_causal_vegetation_features(
    base_cells_lf: pl.LazyFrame,
    dim_veg_lf: pl.LazyFrame,
    *,
    year: int,
    vi_composite_shift_days: int = 16,
) -> pl.LazyFrame:
    """Joins dim_vegetation_land strictly shifted by +vi_composite_shift_days with DEM fallback."""
    clean_veg_lf = (
        dim_veg_lf.filter((pl.col("h3_cell_sk") != 0) & pl.col("year").is_in([year - 1, year]))
        .sort(["year", "valid_from_date", "veg_land_key"])
        .unique(subset=["h3_cell_sk", "valid_from_date"], keep="last")
        .with_columns(
            (pl.col("valid_from_date") + pl.duration(days=vi_composite_shift_days)).alias(
                "_vi_available_date"
            )
        )
        .sort("_vi_available_date")
    )
    terrain_fallback_lf = (
        dim_veg_lf.filter(pl.col("h3_cell_sk") != 0)
        .sort(["year", "valid_from_date", "veg_land_key"])
        .group_by("h3_cell_sk")
        .agg(
            pl.col("elevation_m").drop_nulls().last().cast(pl.Float32).alias("_dem_elev"),
            pl.col("slope_deg").drop_nulls().last().cast(pl.Float32).alias("_dem_slope"),
            pl.col("aspect_deg").drop_nulls().last().cast(pl.Float32).alias("_dem_aspect"),
        )
    )

    veg_cols_lf = clean_veg_lf.select(
        [
            "h3_cell_sk",
            "_vi_available_date",
            pl.col("lc_type1_igbp_code").cast(pl.Int8).alias("igbp_code"),
            pl.col("lc_source_year").cast(pl.Int16).alias("lc_source_year"),
            pl.col("fuel_group"),
            pl.col("ndvi_16d").cast(pl.Float32).alias("ndvi_16d_shifted_lag"),
            pl.col("percent_tree_cover").cast(pl.Float32),
            pl.col("elevation_m").cast(pl.Float32),
            pl.col("slope_deg").cast(pl.Float32),
            pl.col("aspect_deg").cast(pl.Float32),
        ]
    )

    joined_lf = (
        base_cells_lf.sort("date_utc")
        .join_asof(
            veg_cols_lf,
            left_on="date_utc",
            right_on="_vi_available_date",
            by="h3_cell_sk",
            strategy="backward",
        )
        .join(terrain_fallback_lf, on="h3_cell_sk", how="left")
        .with_columns(
            pl.col("igbp_code").fill_null(pl.lit(-1, dtype=pl.Int8)),
            pl.col("lc_source_year").fill_null(pl.lit(year - 1, dtype=pl.Int16)),
            pl.col("fuel_group").fill_null("UNKNOWN"),
            pl.col("elevation_m").fill_null(pl.col("_dem_elev")).cast(pl.Float32),
            pl.col("slope_deg").fill_null(pl.col("_dem_slope")).cast(pl.Float32),
            pl.col("aspect_deg").fill_null(pl.col("_dem_aspect")).cast(pl.Float32),
        )
        .with_columns(
            pl.col("ndvi_16d_shifted_lag")
            .mean()
            .over(["biome_group", "date_key"])
            .alias("_biome_ndvi_mean"),
            pl.col("ndvi_16d_shifted_lag")
            .std()
            .over(["biome_group", "date_key"])
            .alias("_biome_ndvi_std"),
            pl.when(pl.col("aspect_deg").is_not_null())
            .then((pl.col("aspect_deg").cast(pl.Float64) * (math.pi / 180.0)).sin())
            .otherwise(None)
            .cast(pl.Float32)
            .alias("aspect_sin"),
            pl.when(pl.col("aspect_deg").is_not_null())
            .then((pl.col("aspect_deg").cast(pl.Float64) * (math.pi / 180.0)).cos())
            .otherwise(None)
            .cast(pl.Float32)
            .alias("aspect_cos"),
        )
        .with_columns(
            pl.when(pl.col("ndvi_16d_shifted_lag").is_null())
            .then(None)
            .when(pl.col("_biome_ndvi_std").is_not_null() & (pl.col("_biome_ndvi_std") > 1e-6))
            .then(
                (pl.col("ndvi_16d_shifted_lag") - pl.col("_biome_ndvi_mean"))
                / pl.col("_biome_ndvi_std")
            )
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("ndvi_biome_zscore")
        )
        .drop(
            [
                "_vi_available_date",
                "_dem_elev",
                "_dem_slope",
                "_dem_aspect",
                "_biome_ndvi_mean",
                "_biome_ndvi_std",
                "aspect_deg",
            ]
        )
    )
    return joined_lf


def compute_cyclic_solar_expressions(
    *, doy_col: str = "day_of_year", lat_col: str = "centroid_lat"
) -> list[pl.Expr]:
    """Returns cyclic DOY and solar declination cosine Polars expressions."""
    doy_rad = pl.col(doy_col).cast(pl.Float64) * (2.0 * math.pi / 365.25)
    decl_rad = ((pl.col(doy_col).cast(pl.Float64) - 81.0) * (2.0 * math.pi / 365.0)).sin() * (
        math.radians(23.44)
    )
    return [
        doy_rad.sin().cast(pl.Float32).alias("doy_sin"),
        doy_rad.cos().cast(pl.Float32).alias("doy_cos"),
        pl.col(lat_col).cast(pl.Float64).abs().cast(pl.Float32).alias("abs_latitude"),
        decl_rad.cos().cast(pl.Float32).alias("solar_declination_cos"),
    ]
