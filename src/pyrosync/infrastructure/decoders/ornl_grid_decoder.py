"""ORNL DAAC MODIS subset JSON decoder projecting Sinusoidal grids to WGS84 Bronze pixels."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_MASK_PIXELS_ARROW_SCHEMA
from pyrosync.domain.exceptions import PyroSyncError
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.value_objects import IngestionAudit
from pyrosync.domain.ports.decoders import RasterSwathDecoderPort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
    infer_sensor_code,
    shard_polygon_mask,
)
from pyrosync.infrastructure.decoders.sinusoidal_proj import sinusoidal_xy_to_latlon


def _parse_modis_or_calendar_date(entry: dict[str, Any]) -> date:
    cal = entry.get("calendar_date")
    if isinstance(cal, str) and cal.strip():
        return date.fromisoformat(cal.strip())
    modis_date = str(entry["modis_date"]).strip()
    if not modis_date.startswith("A") or len(modis_date) != 8:
        raise PyroSyncError(f"Unsupported ORNL MODIS date token: {modis_date!r}")
    year = int(modis_date[1:5])
    doy = int(modis_date[5:8])
    return (datetime(year, 1, 1) + timedelta(days=doy - 1)).date()


def _normalize_band_name(raw_band: str) -> str:
    lower = raw_band.strip().lower()
    if "fire" in lower or lower == "firemask":
        return "fire_mask"
    if "qa" in lower:
        return "qa"
    if "frp" in lower:
        return "max_frp"
    return lower


class OrnlGridDecoder(RasterSwathDecoderPort):
    """Decodes ORNL DAAC MODIS /subset JSON payloads into BRONZE_MASK_PIXELS_ARROW_SCHEMA."""

    def decode_file(
        self,
        blob_path: Path,
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
    ) -> pl.LazyFrame:
        return self.decode_payload(blob_path.read_bytes(), shard, product, audit)

    def decode_payload(
        self,
        payload: bytes | str | dict[str, Any],
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
    ) -> pl.LazyFrame:
        data: dict[str, Any] = json.loads(payload) if isinstance(payload, bytes | str) else payload
        subset_entries = data.get("subset")
        if not isinstance(subset_entries, list) or not subset_entries:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)

        nrows = int(data["nrows"])
        ncols = int(data["ncols"])
        cellsize = float(data["cellsize"])
        xll = float(data["xllcorner"])
        yll = float(data["yllcorner"])
        expected_len = nrows * ncols

        col_x = xll + (np.arange(ncols, dtype=np.float64) + 0.5) * cellsize
        row_y = yll + (nrows - np.arange(nrows, dtype=np.float64) - 0.5) * cellsize
        x_2d, y_2d = np.meshgrid(col_x, row_y)
        lat_2d, lon_2d, globe_valid = sinusoidal_xy_to_latlon(x_2d, y_2d)
        aoi_mask = (globe_valid & shard_polygon_mask(shard, lon_2d, lat_2d)).ravel()
        if not np.any(aoi_mask):
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)

        valid_lats = lat_2d.ravel()[aoi_mask]
        valid_lons = lon_2d.ravel()[aoi_mask]
        n_valid = int(valid_lats.size)

        grouped: dict[date, dict[str, list[Any]]] = defaultdict(dict)
        for entry in subset_entries:
            if not isinstance(entry, dict) or "data" not in entry:
                continue
            obs_date = _parse_modis_or_calendar_date(entry)
            band_key = _normalize_band_name(
                str(entry.get("band") or data.get("band") or "FireMask")
            )
            arr_list = entry["data"]
            if len(arr_list) != expected_len:
                raise PyroSyncError(
                    f"ORNL subset length {len(arr_list)} != nrows*ncols ({expected_len})"
                )
            grouped[obs_date][band_key] = arr_list

        if not grouped:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)

        sensor_code = infer_sensor_code(product)
        frames: list[pl.DataFrame] = []
        for obs_date in sorted(grouped):
            bands = grouped[obs_date]
            fire_raw = bands.get("fire_mask")
            if fire_raw is None:
                continue
            fire_arr: NDArray[np.uint8] = np.clip(
                np.asarray(fire_raw, dtype=np.int64)[aoi_mask], 0, 255
            ).astype(np.uint8)
            qa_raw = bands.get("qa")
            qa_arr: NDArray[np.uint32] = (
                np.clip(np.asarray(qa_raw, dtype=np.int64)[aoi_mask], 0, 0xFFFFFFFF).astype(
                    np.uint32
                )
                if qa_raw is not None
                else np.zeros(n_valid, dtype=np.uint32)
            )
            frp_raw = bands.get("max_frp")
            if frp_raw is not None:
                frp_np = np.asarray(frp_raw, dtype=np.float32)[aoi_mask]
                frp_np = np.where(np.isfinite(frp_np) & (frp_np >= 0.0), frp_np, np.nan)
                frp_series = pl.Series("max_frp_raw", frp_np, dtype=pl.Float32).fill_nan(None)
            else:
                frp_series = pl.Series("max_frp_raw", [None] * n_valid, dtype=pl.Float32)

            frames.append(
                pl.DataFrame(
                    {
                        "shard_id": pl.Series([shard.shard_id] * n_valid, dtype=pl.Utf8),
                        "year": pl.Series([obs_date.year] * n_valid, dtype=pl.Int16),
                        "month": pl.Series([obs_date.month] * n_valid, dtype=pl.Int8),
                        "obs_date": pl.Series([obs_date] * n_valid, dtype=pl.Date),
                        "sensor_code": pl.Series([sensor_code] * n_valid, dtype=pl.Utf8),
                        "latitude": pl.Series(valid_lats, dtype=pl.Float64),
                        "longitude": pl.Series(valid_lons, dtype=pl.Float64),
                        "fire_mask_code": pl.Series(fire_arr, dtype=pl.UInt8),
                        "qa_raw": pl.Series(qa_arr, dtype=pl.UInt32),
                        "max_frp_raw": frp_series,
                    }
                )
            )

        if not frames:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
        combined = pl.concat(frames, how="vertical")
        return attach_audit_and_align(combined.lazy(), audit, BRONZE_MASK_PIXELS_ARROW_SCHEMA)
