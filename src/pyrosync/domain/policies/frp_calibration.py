"""FRP density, empirical cross-sensor transfer calibration, and MODIS-equivalent MDL."""

from __future__ import annotations

import polars as pl

DEFAULT_MODIS_EQUIV_MDL_MW: float = 7.5


def frp_density_expr(frp_col: str = "frp_mw", area_col: str = "pixel_area_km2") -> pl.Expr:
    """Computes radiative flux density in MW/km^2."""
    return (pl.col(frp_col).cast(pl.Float32) / pl.col(area_col).cast(pl.Float32)).cast(pl.Float32)


def calibrated_frp_expr(
    frp_col: str = "frp_mw",
    sensor_family_col: str = "sensor_family",
    alpha_viirs: float = 1.12,
    beta_viirs: float = 0.96,
    gamma_viirs: float = 0.0,
    alpha_modis: float = 1.0,
    beta_modis: float = 1.0,
    gamma_modis: float = 0.0,
) -> pl.Expr:
    """Applies power-law FRP harmonization: alpha * (frp^beta) + gamma per sensor family."""
    frp = pl.col(frp_col).cast(pl.Float64)
    modis_val = (
        pl.when(frp <= 0.0).then(0.0).otherwise(alpha_modis * frp.pow(beta_modis) + gamma_modis)
    )
    viirs_val = (
        pl.when(frp <= 0.0).then(0.0).otherwise(alpha_viirs * frp.pow(beta_viirs) + gamma_viirs)
    )
    return (
        pl.when(pl.col(sensor_family_col) == "MODIS")
        .then(modis_val)
        .otherwise(viirs_val)
        .cast(pl.Float32)
    )


def above_modis_equiv_mdl_expr(
    frp_harmonized_col: str = "frp_harmonized_mw",
    mdl_mw: float = DEFAULT_MODIS_EQUIV_MDL_MW,
) -> pl.Expr:
    """Flags detections exceeding the MODIS-equivalent Minimum Detection Limit (7.5 MW)."""
    return pl.col(frp_harmonized_col) >= mdl_mw
