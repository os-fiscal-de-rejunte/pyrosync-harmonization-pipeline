"""Unit tests for FRP calibration, MODIS-equivalent MDL, and orbital LST diurnal windows."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from pyrosync.domain.models.enums import DiurnalWindow
from pyrosync.domain.policies.frp_calibration import (
    DEFAULT_MODIS_EQUIV_MDL_MW,
    above_modis_equiv_mdl_expr,
    calibrated_frp_expr,
    frp_density_expr,
)
from pyrosync.domain.policies.orbital_drift import (
    classify_diurnal_window,
    compute_local_solar_hour,
    diurnal_window_expr,
    local_solar_hour_expr,
)


def test_frp_density_calibration_and_mdl_threshold() -> None:
    lf = pl.LazyFrame(
        {
            "sensor_family": ["MODIS", "VIIRS", "VIIRS", "VIIRS"],
            "frp_mw": [10.0, 0.0, 5.0, 20.0],
            "pixel_area_km2": [2.0, 0.140625, 0.25, 0.50],
        }
    )
    out = (
        lf.with_columns(
            frp_density_expr().alias("frp_density_mw_km2"),
            calibrated_frp_expr(alpha_viirs=1.12, beta_viirs=0.96, gamma_viirs=0.0).alias(
                "frp_harmonized_mw"
            ),
        )
        .with_columns(above_modis_equiv_mdl_expr().alias("above_modis_equiv_mdl"))
        .collect()
    )
    assert out["frp_density_mw_km2"][0] == pytest.approx(5.0, rel=1e-4)
    assert out["frp_harmonized_mw"][0] == pytest.approx(10.0, rel=1e-4)
    assert out["frp_harmonized_mw"][1] == pytest.approx(0.0, abs=1e-6)
    expected_viirs_5 = 1.12 * (5.0**0.96)
    assert out["frp_harmonized_mw"][2] == pytest.approx(expected_viirs_5, rel=1e-4)
    assert DEFAULT_MODIS_EQUIV_MDL_MW == 7.5
    assert out["above_modis_equiv_mdl"].to_list() == [True, False, False, True]


def test_orbital_drift_local_solar_hour_and_diurnal_windows() -> None:
    # UTC 16:30 at -45 deg lon => 16.5 - 3.0 = 13.5 (AFTERNOON_DAY)
    dt_afternoon = datetime(2025, 9, 15, 16, 30, 0, tzinfo=UTC)
    lst = compute_local_solar_hour(dt_afternoon, -45.0)
    assert lst == pytest.approx(13.5, abs=1e-4)
    assert classify_diurnal_window(lst) == DiurnalWindow.AFTERNOON_DAY

    # Wraparound across midnight: UTC 01:00 at -60 deg lon => 1.0 - 4.0 + 24 = 21.0
    dt_evening = datetime(2025, 9, 15, 1, 0, 0, tzinfo=UTC)
    lst_wrap = compute_local_solar_hour(dt_evening, -60.0)
    assert lst_wrap == pytest.approx(21.0, abs=1e-4)
    assert classify_diurnal_window(lst_wrap) == DiurnalWindow.EVENING_NIGHT

    assert classify_diurnal_window(3.0) == DiurnalWindow.LATE_NIGHT
    assert classify_diurnal_window(10.5) == DiurnalWindow.MORNING_DAY

    lf = pl.LazyFrame(
        {
            "acq_datetime_utc": [
                datetime(2025, 9, 15, 7, 0, tzinfo=UTC),
                datetime(2025, 9, 15, 13, 30, tzinfo=UTC),
                datetime(2025, 9, 15, 16, 30, tzinfo=UTC),
                datetime(2025, 9, 15, 1, 0, tzinfo=UTC),
            ],
            "longitude": [-45.0, -45.0, -45.0, -60.0],
        }
    )
    out = (
        lf.with_columns(local_solar_hour_expr().alias("local_solar_hour"))
        .with_columns(diurnal_window_expr().alias("diurnal_window"))
        .collect()
    )
    assert out["diurnal_window"].to_list() == [
        "LATE_NIGHT",
        "MORNING_DAY",
        "AFTERNOON_DAY",
        "EVENING_NIGHT",
    ]
