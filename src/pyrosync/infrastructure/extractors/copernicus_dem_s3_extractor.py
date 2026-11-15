"""Copernicus GLO-90 DEM anonymous AWS S3 COG extractor with antimeridian seam stitching."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial
from typing import Any, Literal

import numpy as np
import polars as pl
import polars_h3 as plh3
import rasterio
from numpy.typing import NDArray
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin

from pyrosync.domain.contracts.arrow_schemas import BRONZE_APPEEARS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import BoundingBox, IngestionAudit
from pyrosync.domain.policies.global_sharding import resolve_shard_id_expr
from pyrosync.domain.ports.checkpoints import TileCacheLedgerPort
from pyrosync.domain.ports.extractors import GlobalBatchExtractorPort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
)
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import (
    circular_mean_aspect_expr,
    compute_horn_slope_aspect,
)

DEFAULT_COPERNICUS_S3_BUCKET = "copernicus-dem-90m"
DEFAULT_COPERNICUS_HTTPS_BASE = "https://copernicus-dem-90m.s3.amazonaws.com"
_DEM_STATIC_DATE = date(2000, 2, 11)
_MISSING_TILE_MARKERS = ("404", "nosuchkey", "not found", "does not exist", "no such file")


def copernicus_glo90_tile_width(south_lat: int) -> int:
    """Returns canonical Copernicus GLO-90 pixel column width for a 1-deg tile at south_lat."""
    abs_mid_lat = abs(float(south_lat) + 0.5)
    if abs_mid_lat < 50.0:
        return 1200
    if abs_mid_lat < 60.0:
        return 800
    if abs_mid_lat < 70.0:
        return 600
    if abs_mid_lat < 80.0:
        return 400
    return 240


def copernicus_tile_stem(south_lat: int, west_lon: int) -> str:
    """Formats canonical Copernicus_DSM_COG_30 tile identifier for lower-left corner."""
    ns = "N" if south_lat >= 0 else "S"
    ew = "E" if west_lon >= 0 else "W"
    return f"Copernicus_DSM_COG_30_{ns}{abs(south_lat):02d}_00_{ew}{abs(west_lon):03d}_00_DEM"


def build_copernicus_dem_uri(
    south_lat: int,
    west_lon: int,
    *,
    vsi_scheme: Literal["vsicurl", "vsis3"] = "vsicurl",
    https_base: str = DEFAULT_COPERNICUS_HTTPS_BASE,
    s3_bucket: str = DEFAULT_COPERNICUS_S3_BUCKET,
) -> str:
    """Builds a valid GDAL /vsicurl/https://... or /vsis3/... URI (never /vsicurl/s3://)."""
    stem = copernicus_tile_stem(south_lat, west_lon)
    if vsi_scheme == "vsis3":
        return f"/vsis3/{s3_bucket.strip('/')}/{stem}/{stem}.tif"
    if vsi_scheme == "vsicurl":
        base = https_base.rstrip("/")
        if base.startswith("s3://"):
            raise ConfigurationError("GDAL /vsicurl/ requires https:// URL, never s3://")
        return f"/vsicurl/{base}/{stem}/{stem}.tif"
    raise ConfigurationError(f"Unsupported Copernicus DEM VSI scheme: {vsi_scheme!r}")


def _is_missing_tile_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _MISSING_TILE_MARKERS)


def _wrap_west_lon(west_lon: int) -> int:
    return ((west_lon + 180) % 360) - 180


def _parse_unit_tiles(
    tile_id: str | None, bbox: BoundingBox | None = None
) -> list[tuple[int, int]]:
    if tile_id and tile_id.lower() != "global":
        coords: list[tuple[int, int]] = []
        for chunk in tile_id.split(";"):
            tok = chunk.strip()
            if not tok:
                continue
            lat_s, lon_s = tok.split(",", 1)
            coords.append((int(lat_s.strip()), _wrap_west_lon(int(lon_s.strip()))))
        if coords:
            return coords
    if bbox is None:
        raise ConfigurationError("CopernicusDemS3Extractor requires tile_id batch coordinates")
    lat_lo = max(-85, math.floor(bbox.south))
    lat_hi = min(84, math.ceil(bbox.north) - 1)
    lon_lo = max(-180, math.floor(bbox.west))
    lon_hi = min(179, math.ceil(bbox.east) - 1)
    return [
        (la, _wrap_west_lon(lo))
        for la in range(lat_lo, lat_hi + 1)
        for lo in range(lon_lo, lon_hi + 1)
    ]


@dataclass(frozen=True)
class _TileRaster:
    dem_2d: NDArray[np.float64]
    transform: rasterio.Affine
    crs: rasterio.CRS | None


def _resample_1d(arr: NDArray[np.float64], target_len: int) -> NDArray[np.float64]:
    if arr.size == target_len:
        return arr
    idx = np.linspace(0, arr.size - 1, target_len).round().astype(np.int64)
    return arr[idx]


def _read_tile_cached(
    coord: tuple[int, int],
    *,
    cache: dict[tuple[int, int], _TileRaster | None],
    vsi_scheme: Literal["vsicurl", "vsis3"],
    https_base: str,
    s3_bucket: str,
    opener: Callable[[str], Any],
) -> _TileRaster | None:
    if coord in cache:
        return cache[coord]
    south_lat, west_lon = coord
    if south_lat < -90 or south_lat >= 90:
        cache[coord] = None
        return None
    uri = build_copernicus_dem_uri(
        south_lat, west_lon, vsi_scheme=vsi_scheme, https_base=https_base, s3_bucket=s3_bucket
    )
    try:
        with opener(uri) as src:
            raw = src.read(1)
            dem = raw.astype(np.float64)
            nodata = src.nodata
            if nodata is not None and not np.isnan(nodata):
                dem = np.where(raw == nodata, np.nan, dem)
            tile = _TileRaster(dem_2d=dem, transform=src.transform, crs=src.crs)
            cache[coord] = tile
            return tile
    except (RasterioIOError, FileNotFoundError, OSError) as exc:
        if _is_missing_tile_error(exc):
            cache[coord] = None
            return None
        raise


def _decode_dem_batch_sync(
    *,
    coords: Sequence[tuple[int, int]],
    grid_resolution: int,
    shard_resolution: int,
    target_shards: Sequence[str],
    vsi_scheme: Literal["vsicurl", "vsis3"],
    https_base: str,
    s3_bucket: str,
    audit: IngestionAudit,
    opener: Callable[[str], Any],
) -> pl.LazyFrame:
    cache: dict[tuple[int, int], _TileRaster | None] = {}
    frames: list[pl.LazyFrame] = []

    for south_lat, west_lon in coords:
        center = _read_tile_cached(
            (south_lat, west_lon),
            cache=cache,
            vsi_scheme=vsi_scheme,
            https_base=https_base,
            s3_bucket=s3_bucket,
            opener=opener,
        )
        if center is None:
            continue

        nrows, ncols = center.dem_2d.shape
        padded = np.full((nrows + 2, ncols + 2), np.nan, dtype=np.float64)
        padded[1:-1, 1:-1] = center.dem_2d

        left_t = _read_tile_cached(
            (south_lat, _wrap_west_lon(west_lon - 1)),
            cache=cache,
            vsi_scheme=vsi_scheme,
            https_base=https_base,
            s3_bucket=s3_bucket,
            opener=opener,
        )
        right_t = _read_tile_cached(
            (south_lat, _wrap_west_lon(west_lon + 1)),
            cache=cache,
            vsi_scheme=vsi_scheme,
            https_base=https_base,
            s3_bucket=s3_bucket,
            opener=opener,
        )
        top_t = _read_tile_cached(
            (south_lat + 1, west_lon),
            cache=cache,
            vsi_scheme=vsi_scheme,
            https_base=https_base,
            s3_bucket=s3_bucket,
            opener=opener,
        )
        bottom_t = _read_tile_cached(
            (south_lat - 1, west_lon),
            cache=cache,
            vsi_scheme=vsi_scheme,
            https_base=https_base,
            s3_bucket=s3_bucket,
            opener=opener,
        )
        if left_t is not None:
            padded[1:-1, 0] = _resample_1d(left_t.dem_2d[:, -1], nrows)
        if right_t is not None:
            padded[1:-1, -1] = _resample_1d(right_t.dem_2d[:, 0], nrows)
        if top_t is not None:
            padded[0, 1:-1] = _resample_1d(top_t.dem_2d[-1, :], ncols)
        if bottom_t is not None:
            padded[-1, 1:-1] = _resample_1d(bottom_t.dem_2d[0, :], ncols)

        tf = center.transform
        px_x = float(tf.a)
        px_y = abs(float(tf.e))
        pad_tf = from_origin(float(tf.c) - px_x, float(tf.f) + px_y, px_x, px_y)
        pad_lats_1d = float(pad_tf.f) + (np.arange(nrows + 2, dtype=np.float64) + 0.5) * float(
            pad_tf.e
        )
        pad_lat_2d = np.broadcast_to(pad_lats_1d[:, np.newaxis], (nrows + 2, ncols + 2))

        pad_slope, pad_aspect = compute_horn_slope_aspect(padded, pad_tf, center.crs, pad_lat_2d)
        slope_2d = pad_slope[1:-1, 1:-1]
        aspect_2d = pad_aspect[1:-1, 1:-1]

        cols_1d = float(tf.c) + (np.arange(ncols, dtype=np.float64) + 0.5) * px_x
        rows_1d = float(tf.f) + (np.arange(nrows, dtype=np.float64) + 0.5) * float(tf.e)
        lon_2d, lat_2d = np.meshgrid(cols_1d, rows_1d)
        lon_2d = ((lon_2d + 180.0) % 360.0) - 180.0

        valid = np.isfinite(center.dem_2d) & np.isfinite(lat_2d) & np.isfinite(lon_2d)
        if not np.any(valid):
            continue
        flat = valid.ravel()
        px_df = pl.DataFrame(
            {
                "latitude": pl.Series(lat_2d.ravel()[flat], dtype=pl.Float64),
                "longitude": pl.Series(lon_2d.ravel()[flat], dtype=pl.Float64),
                "value_raw": pl.Series(
                    center.dem_2d.ravel()[flat].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "slope_deg_raw": pl.Series(
                    slope_2d.ravel()[flat].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
                "aspect_deg_raw": pl.Series(
                    aspect_2d.ravel()[flat].astype(np.float32), dtype=pl.Float32
                ).fill_nan(None),
            }
        )
        grouped = (
            px_df.lazy()
            .with_columns(
                plh3.latlng_to_cell(
                    "latitude", "longitude", grid_resolution, return_dtype=pl.UInt64
                ).alias("h3_cell_sk"),
                resolve_shard_id_expr("latitude", "longitude", shard_res=shard_resolution).alias(
                    "shard_id"
                ),
            )
            .group_by(["shard_id", "h3_cell_sk"])
            .agg(
                [
                    pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw"),
                    pl.col("slope_deg_raw").mean().cast(pl.Float32).alias("slope_deg_raw"),
                    circular_mean_aspect_expr("aspect_deg_raw"),
                ]
            )
            .with_columns(
                pl.lit(_DEM_STATIC_DATE.year).cast(pl.Int16).alias("year"),
                plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index"),
                pl.lit(_DEM_STATIC_DATE).cast(pl.Date).alias("obs_date"),
                pl.lit(_DEM_STATIC_DATE.year).cast(pl.Int16).alias("lc_source_year"),
                pl.lit("COPERNICUS_DEM_90M").cast(pl.Utf8).alias("product_id"),
                pl.lit("COP30_DEM").cast(pl.Utf8).alias("layer_name"),
            )
        )
        if target_shards:
            grouped = grouped.filter(pl.col("shard_id").is_in(list(target_shards)))
        frames.append(grouped)

    if not frames:
        return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)
    combined = pl.concat(frames, how="vertical") if len(frames) > 1 else frames[0]
    merged = combined.group_by(["shard_id", "h3_cell_sk"]).agg(
        [
            pl.col("year").first(),
            pl.col("h3_index").first(),
            pl.col("obs_date").first(),
            pl.col("lc_source_year").first(),
            pl.col("product_id").first(),
            pl.col("layer_name").first(),
            pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw"),
            pl.col("slope_deg_raw").mean().cast(pl.Float32).alias("slope_deg_raw"),
            circular_mean_aspect_expr("aspect_deg_raw"),
        ]
    )
    return attach_audit_and_align(merged, audit, BRONZE_APPEEARS_ARROW_SCHEMA)


class CopernicusDemS3Extractor(GlobalBatchExtractorPort):
    """Global Copernicus GLO-90 DEM extractor via public AWS S3 GDAL COGs."""

    def __init__(
        self,
        *,
        grid_resolution: int = 6,
        shard_resolution: int = 1,
        vsi_scheme: Literal["vsicurl", "vsis3"] = "vsicurl",
        https_base: str = DEFAULT_COPERNICUS_HTTPS_BASE,
        s3_bucket: str = DEFAULT_COPERNICUS_S3_BUCKET,
        tile_ledger: TileCacheLedgerPort | None = None,
        executor: ThreadPoolExecutor | None = None,
        dataset_opener: Callable[[str], Any] | None = None,
    ) -> None:
        self._grid_res = grid_resolution
        self._shard_res = shard_resolution
        self._vsi_scheme = vsi_scheme
        self._https_base = https_base
        self._s3_bucket = s3_bucket
        self._tile_ledger = tile_ledger
        self._executor = executor
        self._dataset_opener = dataset_opener or rasterio.open

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.APPEEARS

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Reads 1x1-deg Copernicus GLO-90 tiles with neighbor stitching -> Bronze schema."""
        coords = _parse_unit_tiles(unit.tile_id)
        pending: list[tuple[int, int]] = []
        for s_lat, w_lon in coords:
            stem = copernicus_tile_stem(s_lat, w_lon)
            if self._tile_ledger is not None and self._tile_ledger.has_tile_granule(
                stem, "COPERNICUS_DEM_90M", _DEM_STATIC_DATE
            ):
                continue
            pending.append((s_lat, w_lon))

        audit = IngestionAudit(
            ingestion_id=f"copernicus-dem-{unit.unit_id}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.APPEEARS,
            source_endpoint=f"/{self._vsi_scheme}/{self._s3_bucket}",
            source_product="COPERNICUS_DEM_90M",
            processing_tier=unit.tier,
            partition_key=f"global/COPERNICUS_DEM_90M/{unit.unit_id}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        if not pending:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), audit

        loop = asyncio.get_running_loop()
        lf = await loop.run_in_executor(
            self._executor,
            partial(
                _decode_dem_batch_sync,
                coords=pending,
                grid_resolution=self._grid_res,
                shard_resolution=self._shard_res,
                target_shards=unit.target_shards,
                vsi_scheme=self._vsi_scheme,
                https_base=self._https_base,
                s3_bucket=self._s3_bucket,
                audit=audit,
                opener=self._dataset_opener,
            ),
        )
        if self._tile_ledger is not None:
            for s_lat, w_lon in pending:
                stem = copernicus_tile_stem(s_lat, w_lon)
                uri = build_copernicus_dem_uri(
                    s_lat,
                    w_lon,
                    vsi_scheme=self._vsi_scheme,
                    https_base=self._https_base,
                    s3_bucket=self._s3_bucket,
                )
                if self._tile_ledger.claim_tile_granule(
                    stem, "COPERNICUS_DEM_90M", _DEM_STATIC_DATE, uri, WorkUnitStatus.IN_PROGRESS
                ):
                    self._tile_ledger.mark_tile_granule_status(
                        stem, "COPERNICUS_DEM_90M", _DEM_STATIC_DATE, WorkUnitStatus.COMPLETED
                    )
        return lf, audit
