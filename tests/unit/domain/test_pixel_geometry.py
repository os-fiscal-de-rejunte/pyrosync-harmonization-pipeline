"""Unit tests for scan-angle bow-tie pixel geometry and VIIRS aggregation policies."""

from __future__ import annotations

import math

import polars as pl
import pytest

from pyrosync.domain.policies.pixel_geometry import (
    MODIS_NADIR_AREA_KM2,
    VIIRS_NADIR_AREA_KM2,
    compute_pixel_area_km2,
    estimate_scan_angle_deg,
    estimate_scan_angle_deg_expr,
    pixel_area_km2_expr,
    viirs_aggregation_zone_expr,
)


def test_scalar_pixel_geometry_nadir_and_off_nadir() -> None:
    assert compute_pixel_area_km2(1.0, 1.0) == pytest.approx(1.0)
    assert estimate_scan_angle_deg(MODIS_NADIR_AREA_KM2, MODIS_NADIR_AREA_KM2) == pytest.approx(0.0)
    # area = 4 * nadir -> cos(theta) = 0.5 -> theta = 60 deg
    assert estimate_scan_angle_deg(4.0, MODIS_NADIR_AREA_KM2) == pytest.approx(60.0, abs=1e-4)
    assert estimate_scan_angle_deg(0.0, MODIS_NADIR_AREA_KM2) == 0.0
    assert pytest.approx(0.375 * 0.375) == VIIRS_NADIR_AREA_KM2


def test_polars_pixel_geometry_and_viirs_zones() -> None:
    lf = pl.LazyFrame(
        {
            "scan_km": [1.0, 2.0, 0.375, 0.5, 0.75],
            "track_km": [1.0, 2.0, 0.375, 0.4, 0.50],
            "_nadir_area_km2": [
                1.0,
                1.0,
                VIIRS_NADIR_AREA_KM2,
                VIIRS_NADIR_AREA_KM2,
                VIIRS_NADIR_AREA_KM2,
            ],
        }
    )
    out = (
        lf.with_columns(pixel_area_km2_expr().alias("pixel_area_km2"))
        .with_columns(estimate_scan_angle_deg_expr().alias("est_scan_angle_deg"))
        .with_columns(viirs_aggregation_zone_expr().alias("zone"))
        .collect()
    )
    assert out["pixel_area_km2"].to_list() == pytest.approx(
        [1.0, 4.0, 0.140625, 0.20, 0.375], rel=1e-4
    )
    assert out["est_scan_angle_deg"][0] == pytest.approx(0.0, abs=1e-4)
    assert out["est_scan_angle_deg"][1] == pytest.approx(60.0, abs=1e-3)
    assert 31.72 < float(out["est_scan_angle_deg"][3]) <= 44.86
    assert math.isfinite(out["est_scan_angle_deg"][4])
    assert out["zone"].to_list() == [
        "ZONE_3X1_INNER",
        "ZONE_1X1_OUTER",
        "ZONE_3X1_INNER",
        "ZONE_2X1_MID",
        "ZONE_1X1_OUTER",
    ]
