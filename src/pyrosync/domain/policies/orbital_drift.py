"""Orbital drift, local solar time (LST), and diurnal window bucketing policies."""

from __future__ import annotations

from datetime import datetime

import polars as pl

from pyrosync.domain.models.enums import DiurnalWindow


def compute_local_solar_hour(acq_dt_utc: datetime, longitude: float) -> float:
    """Computes Local Solar Time hour in [0, 24) from UTC timestamp and longitude."""
    utc_hour = acq_dt_utc.hour + acq_dt_utc.minute / 60.0 + acq_dt_utc.second / 3600.0
    return (utc_hour + longitude / 15.0 + 24.0) % 24.0


def classify_diurnal_window(local_solar_hour: float) -> DiurnalWindow:
    """Maps Local Solar Time hour to canonical 6-hour diurnal window."""
    if local_solar_hour < 6.0:
        return DiurnalWindow.LATE_NIGHT
    if local_solar_hour < 12.0:
        return DiurnalWindow.MORNING_DAY
    if local_solar_hour < 18.0:
        return DiurnalWindow.AFTERNOON_DAY
    return DiurnalWindow.EVENING_NIGHT


def local_solar_hour_expr(
    utc_dt_col: str = "acq_datetime_utc",
    lon_col: str = "longitude",
) -> pl.Expr:
    """Polars expression computing Local Solar Time hour in [0, 24)."""
    return (
        (
            pl.col(utc_dt_col).dt.hour().cast(pl.Float32)
            + pl.col(utc_dt_col).dt.minute().cast(pl.Float32) / 60.0
            + pl.col(lon_col).cast(pl.Float32) / 15.0
            + 24.0
        )
        % 24.0
    ).cast(pl.Float32)


def diurnal_window_expr(lst_col: str = "local_solar_hour") -> pl.Expr:
    """Polars expression assigning canonical 6-hour diurnal window from LST hour."""
    return (
        pl.when(pl.col(lst_col) < 6.0)
        .then(pl.lit(DiurnalWindow.LATE_NIGHT.value))
        .when(pl.col(lst_col) < 12.0)
        .then(pl.lit(DiurnalWindow.MORNING_DAY.value))
        .when(pl.col(lst_col) < 18.0)
        .then(pl.lit(DiurnalWindow.AFTERNOON_DAY.value))
        .otherwise(pl.lit(DiurnalWindow.EVENING_NIGHT.value))
    )
