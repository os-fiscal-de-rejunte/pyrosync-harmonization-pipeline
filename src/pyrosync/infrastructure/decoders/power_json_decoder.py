"""Vectorized NASA POWER daily GeoJSON decoder with sentinel nullification."""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import BRONZE_POWER_ARROW_SCHEMA
from pyrosync.domain.exceptions import PyroSyncError
from pyrosync.domain.models.value_objects import IngestionAudit
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
    extract_region_id_from_partition_key,
)

_POWER_SENTINELS = frozenset({-999.0, -99.0})
_POWER_VAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("T2M", "t2m_raw"),
    ("RH2M", "rh2m_raw"),
    ("WS10M", "ws10m_raw"),
    ("WD10M", "wd10m_raw"),
    ("PRECTOTCORR", "prectotcorr_raw"),
    ("GWETTOP", "gwettop_raw"),
    ("GWETROOT", "gwetroot_raw"),
)


def _clean_power_val(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    val = float(raw) if isinstance(raw, int | float | str) else None
    if val is None or not math.isfinite(val):
        return None
    if any(abs(val - sentinel) < 1e-6 for sentinel in _POWER_SENTINELS):
        return None
    return val


def _extract_features(data: dict[str, Any]) -> list[dict[str, Any]]:
    if data.get("type") == "Feature" and "features" not in data:
        return [data]
    raw_features = data.get("features")
    if isinstance(raw_features, list):
        return [f for f in raw_features if isinstance(f, dict)]
    return []


def decode_power_regional_geojson(
    payload: bytes | str | dict[str, Any],
    audit: IngestionAudit,
    *,
    region_id: str | None = None,
) -> pl.LazyFrame:
    """Decodes NASA POWER /regional FeatureCollection or /point Feature into Bronze LazyFrame."""
    data: dict[str, Any] = json.loads(payload) if isinstance(payload, bytes | str) else payload
    resolved_region_id = region_id or extract_region_id_from_partition_key(audit.partition_key)
    if not resolved_region_id:
        raise PyroSyncError("Unable to resolve region_id for NASA POWER payload")

    features = _extract_features(data)
    if not features:
        return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA)

    col_region: list[str] = []
    col_year: list[int] = []
    col_month: list[int] = []
    col_lat: list[float] = []
    col_lon: list[float] = []
    col_date: list[str] = []
    var_lists: dict[str, list[float | None]] = {dest: [] for _, dest in _POWER_VAR_PAIRS}

    for feat in features:
        coords = feat["geometry"]["coordinates"]
        lon, lat = float(coords[0]), float(coords[1])
        params: dict[str, dict[str, Any]] = feat["properties"]["parameter"]
        date_keys = list(next(iter(params.values())).keys()) if params else []
        for date_str in date_keys:
            dt = datetime.strptime(date_str, "%Y%m%d")
            col_region.append(resolved_region_id)
            col_year.append(dt.year)
            col_month.append(dt.month)
            col_lat.append(lat)
            col_lon.append(lon)
            col_date.append(date_str)
            for api_code, dest_col in _POWER_VAR_PAIRS:
                var_lists[dest_col].append(_clean_power_val(params.get(api_code, {}).get(date_str)))

    if not col_date:
        return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA)

    df = pl.DataFrame(
        {
            "region_id": pl.Series(col_region, dtype=pl.Utf8),
            "year": pl.Series(col_year, dtype=pl.Int16),
            "month": pl.Series(col_month, dtype=pl.Int8),
            "merra2_lat": pl.Series(col_lat, dtype=pl.Float64),
            "merra2_lon": pl.Series(col_lon, dtype=pl.Float64),
            "obs_date_yyyymmdd": pl.Series(col_date, dtype=pl.Utf8),
            **{dest_col: pl.Series(vals, dtype=pl.Float32) for dest_col, vals in var_lists.items()},
        }
    )
    lf = df.lazy().filter(
        pl.any_horizontal([pl.col(dest_col).is_not_null() for _, dest_col in _POWER_VAR_PAIRS])
    )
    return attach_audit_and_align(lf, audit, BRONZE_POWER_ARROW_SCHEMA)
