"""NASA POWER S3 Zarr global weather batch extractor and shared MERRA-2 normalizer."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from functools import partial
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_POWER_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.models.value_objects import IngestionAudit
from pyrosync.domain.policies.global_sharding import resolve_shard_id_expr
from pyrosync.domain.ports.extractors import GlobalBatchExtractorPort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
)
from pyrosync.infrastructure.transformers.silver_weather_transformer import (
    snap_merra2_coords_exprs,
)

DEFAULT_POWER_ZARR_UTC_URL = "s3://nasa-power/merra2/temporal/power_merra2_daily_temporal_utc.zarr"
DEFAULT_POWER_ZARR_LST_URL = "s3://nasa-power/merra2/temporal/power_merra2_daily_temporal_lst.zarr"

WEATHER_SOURCE_MAPPING: tuple[tuple[str, str], ...] = (
    ("T2M", "t2m_raw"),
    ("RH2M", "rh2m_raw"),
    ("WS10M", "ws10m_raw"),
    ("WD10M", "wd10m_raw"),
    ("PRECTOTCORR", "prectotcorr_raw"),
    ("GWETTOP", "gwettop_raw"),
    ("GWETROOT", "gwetroot_raw"),
)
WEATHER_VALUE_COLS: tuple[str, ...] = tuple(dest for _, dest in WEATHER_SOURCE_MAPPING)


def _clean_weather_series(name: str, raw: NDArray[Any] | None, n_rows: int) -> pl.Series:
    if raw is None:
        return pl.Series(name, [None] * n_rows, dtype=pl.Float32)
    arr = np.asarray(raw, dtype=np.float32).ravel()
    invalid = (
        (~np.isfinite(arr))
        | (np.abs(arr) > np.float32(1.0e10))
        | (np.abs(arr + np.float32(999.0)) < np.float32(1.0e-3))
        | (np.abs(arr + np.float32(99.0)) < np.float32(1.0e-3))
    )
    cleaned = np.where(invalid, np.nan, arr).astype(np.float32, copy=False)
    return pl.Series(name, cleaned, dtype=pl.Float32).fill_nan(None)


def normalize_weather_grid_cube(
    *,
    obs_dates: Sequence[date],
    lats_1d: NDArray[np.float64],
    lons_1d: NDArray[np.float64],
    var_arrays: Mapping[str, NDArray[Any] | None],
    audit: IngestionAudit,
    shard_resolution: int = 1,
    target_shards: Sequence[str] = (),
) -> pl.LazyFrame:
    """Normalizes a (T, lat, lon) weather cube onto snapped MERRA-2 Bronze with lag-date drop."""
    n_t = len(obs_dates)
    n_lat = int(lats_1d.size)
    n_lon = int(lons_1d.size)
    if n_t == 0 or n_lat == 0 or n_lon == 0:
        return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA)

    wrapped_lons = ((lons_1d.astype(np.float64) + 180.0) % 360.0) - 180.0
    lat_2d, lon_2d = np.meshgrid(lats_1d.astype(np.float64), wrapped_lons, indexing="ij")
    n_cells = n_lat * n_lon
    n_rows = n_t * n_cells

    date_strs = np.repeat([d.strftime("%Y%m%d") for d in obs_dates], n_cells)
    years_arr = np.repeat(np.asarray([d.year for d in obs_dates], dtype=np.int16), n_cells)
    months_arr = np.repeat(np.asarray([d.month for d in obs_dates], dtype=np.int8), n_cells)

    columns: dict[str, pl.Series] = {
        "year": pl.Series("year", years_arr, dtype=pl.Int16),
        "month": pl.Series("month", months_arr, dtype=pl.Int8),
        "obs_date_yyyymmdd": pl.Series("obs_date_yyyymmdd", date_strs, dtype=pl.Utf8),
        "_raw_lat": pl.Series("_raw_lat", np.tile(lat_2d.ravel(), n_t), dtype=pl.Float64),
        "_raw_lon": pl.Series("_raw_lon", np.tile(lon_2d.ravel(), n_t), dtype=pl.Float64),
    }
    for dest_col in WEATHER_VALUE_COLS:
        columns[dest_col] = _clean_weather_series(dest_col, var_arrays.get(dest_col), n_rows)

    snap_lat_expr, snap_lon_expr = snap_merra2_coords_exprs("_raw_lat", "_raw_lon")
    lf = (
        pl.DataFrame(columns)
        .lazy()
        .with_columns(
            snap_lat_expr.alias("merra2_lat"),
            snap_lon_expr.alias("merra2_lon"),
        )
        .with_columns(
            resolve_shard_id_expr("merra2_lat", "merra2_lon", shard_res=shard_resolution).alias(
                "shard_id"
            ),
            pl.any_horizontal([pl.col(c).is_not_null() for c in WEATHER_VALUE_COLS]).alias(
                "_any_valid"
            ),
        )
        # Drop trailing/empty lag dates where all cells are null, plus fill-only cells
        .filter(pl.col("_any_valid").any().over("obs_date_yyyymmdd") & pl.col("_any_valid"))
        .drop(["_raw_lat", "_raw_lon", "_any_valid"])
    )
    if target_shards:
        lf = lf.filter(pl.col("shard_id").is_in(list(target_shards)))
    return attach_audit_and_align(lf, audit, BRONZE_POWER_ARROW_SCHEMA)


def _open_power_zarr_store(
    zarr_url: str,
    *,
    xarray_mod: Any | None = None,
    s3fs_mod: Any | None = None,
) -> Any:
    """Lazily opens a NASA POWER Zarr v2/v3 store with consolidated->non-consolidated fallback."""
    xr = xarray_mod
    s3fs = s3fs_mod
    if xr is None or s3fs is None:
        try:
            if xr is None:
                import xarray as xr_imp

                xr = xr_imp
            if s3fs is None:
                import s3fs as s3fs_imp

                s3fs = s3fs_imp
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependencies 'xarray', 'zarr', and 's3fs' are required for "
                "NASA POWER S3 Zarr ingestion; install via 'pip install .[planetary]'"
            ) from exc

    target: Any = zarr_url
    if zarr_url.startswith("s3://"):
        fs = s3fs.S3FileSystem(anon=True)
        target = fs.get_mapper(zarr_url) if hasattr(fs, "get_mapper") else zarr_url

    try:
        return xr.open_zarr(target, consolidated=True)
    except Exception:
        return xr.open_zarr(target, consolidated=False)


def _parse_zarr_dates(raw_times: Any) -> list[date]:
    arr = np.asarray(raw_times)
    if np.issubdtype(arr.dtype, np.datetime64):
        iso_arr = np.datetime_as_string(arr, unit="D")
        return [date.fromisoformat(str(s)[:10]) for s in iso_arr.tolist()]
    parsed: list[date] = []
    for item in arr.tolist():
        if isinstance(item, datetime):
            parsed.append(item.date())
        elif isinstance(item, date):
            parsed.append(item)
        else:
            parsed.append(date.fromisoformat(str(item)[:10]))
    return parsed


def _pick_coord_name(ds: Any, candidates: tuple[str, ...]) -> str:
    coords = getattr(ds, "coords", {})
    for name in candidates:
        if name in coords:
            return name
    raise PyroSyncError(f"Missing expected coordinate in Zarr dataset (tried {candidates})")


def _decode_zarr_sync(
    *,
    dataset: Any,
    unit: GlobalWorkUnit,
    audit: IngestionAudit,
    shard_resolution: int,
    should_close: bool,
) -> pl.LazyFrame:
    try:
        sliced = dataset.sel(time=slice(unit.window.start.isoformat(), unit.window.end.isoformat()))
        time_name = _pick_coord_name(sliced, ("time", "date"))
        lat_name = _pick_coord_name(sliced, ("lat", "latitude", "y"))
        lon_name = _pick_coord_name(sliced, ("lon", "longitude", "x"))

        raw_times = sliced[time_name]
        time_vals = getattr(raw_times, "values", raw_times)
        obs_dates = _parse_zarr_dates(time_vals)
        if not obs_dates:
            return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA)

        raw_lats = sliced[lat_name]
        raw_lons = sliced[lon_name]
        lats_1d = np.asarray(getattr(raw_lats, "values", raw_lats), dtype=np.float64)
        lons_1d = np.asarray(getattr(raw_lons, "values", raw_lons), dtype=np.float64)

        var_arrays: dict[str, NDArray[Any] | None] = {}
        for src_name, dest_col in WEATHER_SOURCE_MAPPING:
            if src_name in sliced:
                da = sliced[src_name]
                if hasattr(da, "transpose"):
                    da = da.transpose(time_name, lat_name, lon_name)
                var_arrays[dest_col] = np.asarray(getattr(da, "values", da), dtype=np.float32)
            else:
                var_arrays[dest_col] = None

        return normalize_weather_grid_cube(
            obs_dates=obs_dates,
            lats_1d=lats_1d,
            lons_1d=lons_1d,
            var_arrays=var_arrays,
            audit=audit,
            shard_resolution=shard_resolution,
            target_shards=unit.target_shards,
        )
    finally:
        if should_close and hasattr(dataset, "close"):
            dataset.close()


class PowerS3ZarrExtractor(GlobalBatchExtractorPort):
    """Global NASA POWER daily MERRA-2 extractor reading anonymous S3 Zarr cubes."""

    def __init__(
        self,
        *,
        zarr_url: str = DEFAULT_POWER_ZARR_UTC_URL,
        shard_resolution: int = 1,
        executor: ThreadPoolExecutor | None = None,
        dataset_opener: Callable[[str], Any] | None = None,
    ) -> None:
        self._zarr_url = zarr_url
        self._shard_resolution = shard_resolution
        self._executor = executor
        self._dataset_opener = dataset_opener

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.POWER

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Slices global NASA POWER Zarr time range onto snapped MERRA-2 Bronze cells."""
        audit = IngestionAudit(
            ingestion_id=f"power-zarr-{unit.window.start:%Y%m%d}-{unit.window.end:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.POWER,
            source_endpoint=self._zarr_url,
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=f"global/{unit.product}/{unit.window.start.isoformat()}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=self._zarr_url,
        )
        opener = self._dataset_opener or _open_power_zarr_store
        loop = asyncio.get_running_loop()
        ds = await loop.run_in_executor(self._executor, opener, self._zarr_url)
        lf = await loop.run_in_executor(
            self._executor,
            partial(
                _decode_zarr_sync,
                dataset=ds,
                unit=unit,
                audit=audit,
                shard_resolution=self._shard_resolution,
                should_close=self._dataset_opener is None,
            ),
        )
        return lf, audit
