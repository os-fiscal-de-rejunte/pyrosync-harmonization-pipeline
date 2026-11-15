"""HDF5/NetCDF4 VIIRS Level-3 gridded (1km) and Level-2 paired swath (375m) decoders."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import h5py
import netCDF4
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
from pyrosync.infrastructure.decoders.modis_mask_decoder import (
    aggregate_arrays_to_compact_cells,
    normalize_mask_cube,
)
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    sinusoidal_grid_latlon,
)

_TILE_RE = re.compile(r"h(\d{2})v(\d{2})", re.IGNORECASE)
_JULIAN_RE = re.compile(r"A(\d{4})(\d{3})")
_ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _decode_attr_str(val: object) -> str | None:
    if val is None:
        return None
    if isinstance(val, bytes | np.bytes_):
        return val.decode("utf-8", errors="ignore").strip()
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        return _decode_attr_str(val.flat[0])
    return str(val).strip()


def _parse_obs_date(blob_path: Path, attrs: dict[str, Any], partition_key: str) -> date | None:
    for key in ("obs_date", "RangeBeginningDate", "range_beginning_date"):
        raw = _decode_attr_str(attrs.get(key))
        if raw:
            match = _ISO_DATE_RE.search(raw)
            if match is not None:
                return date.fromisoformat(match.group(1))
    for text in (blob_path.name, partition_key, _decode_attr_str(attrs.get("GranuleID")) or ""):
        iso_match = _ISO_DATE_RE.search(text)
        if iso_match is not None:
            return date.fromisoformat(iso_match.group(1))
        jul_match = _JULIAN_RE.search(text)
        if jul_match is not None:
            yr, doy = int(jul_match.group(1)), int(jul_match.group(2))
            return (datetime(yr, 1, 1) + timedelta(days=doy - 1)).date()
    return None


def _parse_tile_hv(blob_path: Path, attrs: dict[str, Any], partition_key: str) -> tuple[int, int]:
    for h_key, v_key in (
        ("HorizontalTileNumber", "VerticalTileNumber"),
        ("h_tile", "v_tile"),
    ):
        if h_key in attrs and v_key in attrs:
            return int(np.asarray(attrs[h_key]).flat[0]), int(np.asarray(attrs[v_key]).flat[0])
    for text in (blob_path.name, partition_key, _decode_attr_str(attrs.get("GranuleID")) or ""):
        match = _TILE_RE.search(text)
        if match is not None:
            return int(match.group(1)), int(match.group(2))
    raise PyroSyncError(f"Unable to determine Sinusoidal hXXvYY tile for {blob_path.name}")


def _collect_h5_datasets(
    group: h5py.Group,
    out_arrays: dict[str, tuple[NDArray[Any], dict[str, Any]]],
    out_attrs: dict[str, Any],
) -> None:
    for attr_k, attr_v in group.attrs.items():
        out_attrs.setdefault(str(attr_k), attr_v)
    for key in group:
        item = group[key]
        if isinstance(item, h5py.Dataset):
            ds_attrs = {str(k): v for k, v in item.attrs.items()}
            out_arrays[key.strip().lower()] = (np.asarray(item[...]), ds_attrs)
        elif isinstance(item, h5py.Group):
            _collect_h5_datasets(item, out_arrays, out_attrs)


def _collect_nc_datasets(
    group: Any,
    out_arrays: dict[str, tuple[NDArray[Any], dict[str, Any]]],
    out_attrs: dict[str, Any],
) -> None:
    for attr_k in group.ncattrs():
        out_attrs.setdefault(str(attr_k), group.getncattr(attr_k))
    for var_name, var in group.variables.items():
        var_attrs = {str(k): var.getncattr(k) for k in var.ncattrs()}
        raw = var[...]
        if np.ma.isMaskedArray(raw):
            if np.issubdtype(raw.dtype, np.floating):
                arr = np.asarray(raw.filled(np.nan))
            else:
                fill_raw = var_attrs.get("_FillValue")
                fill_val = (
                    raw.dtype.type(np.asarray(fill_raw).flat[0])
                    if fill_raw is not None
                    else raw.dtype.type(0)
                )
                arr = np.asarray(raw.filled(fill_val))
        else:
            arr = np.asarray(raw)
        out_arrays[var_name.strip().lower()] = (arr, var_attrs)
    for sub_group in group.groups.values():
        _collect_nc_datasets(sub_group, out_arrays, out_attrs)


@contextmanager
def _open_scientific_datasets(
    file_path: Path,
) -> Any:
    arrays: dict[str, tuple[NDArray[Any], dict[str, Any]]] = {}
    attrs: dict[str, Any] = {}
    prefer_nc = file_path.suffix.lower() in {".nc", ".nc4", ".cdf"}
    if prefer_nc:
        try:
            with netCDF4.Dataset(str(file_path), "r") as ncf:
                _collect_nc_datasets(ncf, arrays, attrs)
                yield arrays, attrs
                return
        except OSError:
            arrays.clear()
            attrs.clear()
    try:
        with h5py.File(file_path, "r") as h5f:
            _collect_h5_datasets(h5f, arrays, attrs)
            yield arrays, attrs
            return
    except OSError:
        arrays.clear()
        attrs.clear()
    with netCDF4.Dataset(str(file_path), "r") as ncf:
        _collect_nc_datasets(ncf, arrays, attrs)
        yield arrays, attrs


def _pick_dataset(
    arrays: dict[str, tuple[NDArray[Any], dict[str, Any]]],
    candidates: tuple[str, ...],
) -> tuple[NDArray[Any], dict[str, Any]] | None:
    for name in candidates:
        found = arrays.get(name.lower())
        if found is not None:
            return found
    return None


def _extract_valid_frp(
    frp_tuple: tuple[NDArray[Any], dict[str, Any]] | None,
    mask: NDArray[np.bool_],
    n_valid: int,
) -> pl.Series:
    if frp_tuple is None:
        return pl.Series("max_frp_raw", [None] * n_valid, dtype=pl.Float32)
    arr, ds_attrs = frp_tuple
    arr_1d = arr.ravel()[mask].astype(np.float32, copy=False)
    fill_val = ds_attrs.get("_FillValue")
    invalid = ~np.isfinite(arr_1d) | (arr_1d < 0.0)
    if fill_val is not None:
        invalid |= arr_1d == np.float32(np.asarray(fill_val).flat[0])
    cleaned = np.where(invalid, np.nan, arr_1d).astype(np.float32)
    return pl.Series("max_frp_raw", cleaned, dtype=pl.Float32).fill_nan(None)


def _build_mask_dataframe(
    *,
    shard: SpatialShardSpec,
    obs_date: date,
    sensor_code: str,
    lats: NDArray[np.float64],
    lons: NDArray[np.float64],
    fire_mask: NDArray[np.uint8],
    qa_raw: NDArray[np.uint32],
    max_frp_series: pl.Series,
) -> pl.DataFrame:
    n_rows = int(lats.size)
    return pl.DataFrame(
        {
            "shard_id": pl.Series([shard.shard_id] * n_rows, dtype=pl.Utf8),
            "year": pl.Series([obs_date.year] * n_rows, dtype=pl.Int16),
            "month": pl.Series([obs_date.month] * n_rows, dtype=pl.Int8),
            "obs_date": pl.Series([obs_date] * n_rows, dtype=pl.Date),
            "sensor_code": pl.Series([sensor_code] * n_rows, dtype=pl.Utf8),
            "latitude": pl.Series(lats.astype(np.float64, copy=False), dtype=pl.Float64),
            "longitude": pl.Series(lons.astype(np.float64, copy=False), dtype=pl.Float64),
            "fire_mask_code": pl.Series(fire_mask.astype(np.uint8, copy=False), dtype=pl.UInt8),
            "qa_raw": pl.Series(qa_raw.astype(np.uint32, copy=False), dtype=pl.UInt32),
            "max_frp_raw": max_frp_series,
        }
    )


class Hdf5ViirsDecoder(RasterSwathDecoderPort):
    """Decodes VIIRS L3 Sinusoidal HDF5 granules and L2 375m paired swath files."""

    def decode_file(
        self,
        blob_path: Path,
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
        *,
        obs_date: date | None = None,
    ) -> pl.LazyFrame:
        """Decodes VNP14A1 / VJ114A1 / VJ214A1 L3 gridded HDF5 granules (2D or 3D multi-band)."""
        with _open_scientific_datasets(blob_path) as (arrays, attrs):
            fire_ds = _pick_dataset(arrays, ("firemask", "fire mask", "fire_mask"))
            if fire_ds is None:
                raise PyroSyncError(f"Missing FireMask dataset in L3 granule {blob_path}")
            fire_cube = normalize_mask_cube(np.asarray(fire_ds[0]))
            n_bands, nrows, ncols = (
                int(fire_cube.shape[0]),
                int(fire_cube.shape[1]),
                int(fire_cube.shape[2]),
            )

            h_tile, v_tile = _parse_tile_hv(blob_path, attrs, audit.partition_key)
            resolved_date = (
                obs_date
                or _parse_obs_date(blob_path, attrs, audit.partition_key)
                or audit.ingested_at_utc.date()
            )
            lat_2d, lon_2d, globe_valid = sinusoidal_grid_latlon(
                h_tile, v_tile, nrows=nrows, ncols=ncols
            )
            aoi_mask = (globe_valid & shard_polygon_mask(shard, lon_2d, lat_2d)).ravel()
            if not np.any(aoi_mask):
                return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)

            qa_ds = _pick_dataset(arrays, ("qa", "algorithm qa", "algorithm_qa", "qa_raw"))
            qa_cube = normalize_mask_cube(np.asarray(qa_ds[0])) if qa_ds is not None else None
            frp_ds = _pick_dataset(arrays, ("maxfrp", "max_frp", "fp_power"))
            frp_cube = (
                (normalize_mask_cube(np.asarray(frp_ds[0])), frp_ds[1])
                if frp_ds is not None
                else None
            )

            valid_lats = lat_2d.ravel()[aoi_mask]
            valid_lons = lon_2d.ravel()[aoi_mask]
            n_valid = int(np.sum(aoi_mask))
            sensor_code = infer_sensor_code(product)

            frames: list[pl.LazyFrame] = []
            for b in range(n_bands):
                band_date = resolved_date + timedelta(days=b)
                if qa_cube is not None:
                    qa_slice = qa_cube[b] if b < qa_cube.shape[0] else qa_cube[0]
                    qa_flat = qa_slice.ravel()[aoi_mask].astype(np.uint32)
                else:
                    qa_flat = np.zeros(n_valid, dtype=np.uint32)
                band_frp_tuple = (
                    (
                        frp_cube[0][b] if b < frp_cube[0].shape[0] else frp_cube[0][0],
                        frp_cube[1],
                    )
                    if frp_cube is not None
                    else None
                )
                frp_series = _extract_valid_frp(band_frp_tuple, aoi_mask, n_valid)
                df = _build_mask_dataframe(
                    shard=shard,
                    obs_date=band_date,
                    sensor_code=sensor_code,
                    lats=valid_lats,
                    lons=valid_lons,
                    fire_mask=fire_cube[b].ravel()[aoi_mask].astype(np.uint8),
                    qa_raw=qa_flat,
                    max_frp_series=frp_series,
                )
                frames.append(
                    attach_audit_and_align(df.lazy(), audit, BRONZE_MASK_PIXELS_ARROW_SCHEMA)
                )

            return pl.concat(frames, how="vertical_relaxed") if len(frames) > 1 else frames[0]

    def decode_file_compact(
        self,
        blob_path: Path,
        *,
        tile_id: str,
        product: str,
        audit: IngestionAudit,
        lut_store: SinusoidalH3LutStore,
        grid_resolution: int = 6,
        obs_date: date | None = None,
        target_shards: Sequence[str] = (),
    ) -> pl.LazyFrame:
        """Decodes L3 HDF5/NetCDF4 tile directly into compact H3 Bronze cells via LUT."""
        with _open_scientific_datasets(blob_path) as (arrays, attrs):
            fire_ds = _pick_dataset(arrays, ("firemask", "fire mask", "fire_mask"))
            if fire_ds is None:
                raise PyroSyncError(f"Missing FireMask dataset in L3 granule {blob_path}")
            qa_ds = _pick_dataset(arrays, ("qa", "algorithm qa", "algorithm_qa", "qa_raw"))
            frp_ds = _pick_dataset(arrays, ("maxfrp", "max_frp", "fp_power"))
            frp_fill: float | None = None
            if frp_ds is not None:
                raw_fill = frp_ds[1].get("_FillValue")
                if raw_fill is not None:
                    frp_fill = float(np.asarray(raw_fill).flat[0])
            resolved_date = (
                obs_date
                or _parse_obs_date(blob_path, attrs, audit.partition_key)
                or audit.ingested_at_utc.date()
            )
            return aggregate_arrays_to_compact_cells(
                fire_arr=fire_ds[0],
                qa_arr=qa_ds[0] if qa_ds is not None else None,
                frp_arr=frp_ds[0] if frp_ds is not None else None,
                frp_fill_value=frp_fill,
                tile_id=tile_id,
                product=product,
                start_obs_date=resolved_date,
                audit=audit,
                lut_store=lut_store,
                grid_resolution=grid_resolution,
                target_shards=target_shards,
            )

    def decode_swath_pair(
        self,
        fire_nc_path: Path,
        geo_nc_path: Path,
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
        *,
        obs_date: date | None = None,
    ) -> pl.LazyFrame:
        """Decodes paired L2 375m VIIRS swath granules (VNP14IMG + VNP03IMG)."""
        with (
            _open_scientific_datasets(fire_nc_path) as (fire_arrays, fire_attrs),
            _open_scientific_datasets(geo_nc_path) as (geo_arrays, geo_attrs),
        ):
            fire_ds = _pick_dataset(fire_arrays, ("fire mask", "firemask", "fire_mask"))
            lat_ds = _pick_dataset(geo_arrays, ("latitude", "lat"))
            lon_ds = _pick_dataset(geo_arrays, ("longitude", "lon"))
            if fire_ds is None or lat_ds is None or lon_ds is None:
                raise PyroSyncError(
                    f"Missing required swath datasets in {fire_nc_path.name} / {geo_nc_path.name}"
                )

            fire_arr, _ = fire_ds
            lat_arr, lat_attrs = lat_ds
            lon_arr, lon_attrs = lon_ds
            lat_64 = np.asarray(lat_arr, dtype=np.float64)
            lon_64 = np.asarray(lon_arr, dtype=np.float64)
            if fire_arr.shape != lat_64.shape or lat_64.shape != lon_64.shape:
                raise PyroSyncError(
                    f"Swath shape mismatch: fire={fire_arr.shape}, "
                    f"lat={lat_64.shape}, lon={lon_64.shape}"
                )

            valid_geo = np.isfinite(lat_64) & np.isfinite(lon_64)
            lat_fill = lat_attrs.get("_FillValue")
            lon_fill = lon_attrs.get("_FillValue")
            if lat_fill is not None:
                valid_geo &= lat_64 != float(np.asarray(lat_fill).flat[0])
            if lon_fill is not None:
                valid_geo &= lon_64 != float(np.asarray(lon_fill).flat[0])

            aoi_mask = (valid_geo & shard_polygon_mask(shard, lon_64, lat_64)).ravel()
            if not np.any(aoi_mask):
                return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA)

            merged_attrs = {**geo_attrs, **fire_attrs}
            resolved_date = (
                obs_date
                or _parse_obs_date(fire_nc_path, merged_attrs, audit.partition_key)
                or audit.ingested_at_utc.date()
            )
            qa_ds = _pick_dataset(fire_arrays, ("algorithm qa", "algorithm_qa", "qa", "qa_raw"))
            n_valid = int(np.sum(aoi_mask))
            qa_flat = (
                qa_ds[0].ravel()[aoi_mask].astype(np.uint32)
                if qa_ds is not None
                else np.zeros(n_valid, dtype=np.uint32)
            )
            frp_ds = _pick_dataset(fire_arrays, ("fp_power", "maxfrp", "max_frp"))
            frp_series = _extract_valid_frp(frp_ds, aoi_mask, n_valid)

            df = _build_mask_dataframe(
                shard=shard,
                obs_date=resolved_date,
                sensor_code=infer_sensor_code(product),
                lats=lat_64.ravel()[aoi_mask],
                lons=lon_64.ravel()[aoi_mask],
                fire_mask=fire_arr.ravel()[aoi_mask].astype(np.uint8),
                qa_raw=qa_flat,
                max_frp_series=frp_series,
            )
            return attach_audit_and_align(df.lazy(), audit, BRONZE_MASK_PIXELS_ARROW_SCHEMA)
