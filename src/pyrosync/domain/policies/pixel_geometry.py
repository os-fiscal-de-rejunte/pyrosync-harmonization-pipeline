"""Scan-angle bow-tie pixel area, nadir ratio, and VIIRS aggregation zone policies."""

from __future__ import annotations

import math

import polars as pl

MODIS_NADIR_AREA_KM2: float = 1.0
VIIRS_NADIR_AREA_KM2: float = 0.140625


def compute_pixel_area_km2(scan_km: float, track_km: float) -> float:
    """Computes effective ground pixel area dS(theta) * dT(theta) in km^2."""
    return scan_km * track_km


def estimate_scan_angle_deg(pixel_area_km2: float, nadir_area_km2: float) -> float:
    """Estimates effective off-nadir scan angle from footprint expansion ratio."""
    if pixel_area_km2 <= 0.0:
        return 0.0
    ratio = min(1.0, max(0.0, nadir_area_km2 / pixel_area_km2))
    return math.degrees(math.acos(math.sqrt(ratio)))


def pixel_area_km2_expr(scan_col: str = "scan_km", track_col: str = "track_km") -> pl.Expr:
    """Polars expression computing pixel footprint area in km^2."""
    return (pl.col(scan_col) * pl.col(track_col)).cast(pl.Float32)


def estimate_scan_angle_deg_expr(
    pixel_area_col: str = "pixel_area_km2",
    nadir_area_col: str = "_nadir_area_km2",
) -> pl.Expr:
    """Polars expression estimating off-nadir scan angle in degrees."""
    return (
        (pl.col(nadir_area_col) / pl.col(pixel_area_col))
        .clip(0.0, 1.0)
        .sqrt()
        .arccos()
        .mul(180.0 / math.pi)
        .cast(pl.Float32)
    )


def viirs_aggregation_zone_expr(scan_angle_col: str = "est_scan_angle_deg") -> pl.Expr:
    """Maps scan angle into VIIRS onboard 3-to-1 / 2-to-1 / 1-to-1 pixel aggregation zones."""
    return (
        pl.when(pl.col(scan_angle_col) <= 31.72)
        .then(pl.lit("ZONE_3X1_INNER"))
        .when(pl.col(scan_angle_col) <= 44.86)
        .then(pl.lit("ZONE_2X1_MID"))
        .otherwise(pl.lit("ZONE_1X1_OUTER"))
    )
