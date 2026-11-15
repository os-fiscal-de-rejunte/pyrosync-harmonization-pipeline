"""MODIS/VIIRS Sinusoidal projection math (R=6371007.181m) and AOI tile discovery."""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars_h3 as plh3
import pyproj
from numpy.typing import NDArray

from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.ports.decoders import SpatialTileResolverPort
from pyrosync.infrastructure.decoders._common import atomic_write_parquet

R_EARTH_M = 6_371_007.181
HALF_CIRCUMFERENCE_M = math.pi * R_EARTH_M
FULL_CIRCUMFERENCE_M = 2.0 * HALF_CIRCUMFERENCE_M
H_TILES = 36
V_TILES = 18
TILE_SIZE_M = FULL_CIRCUMFERENCE_M / H_TILES
L3_GRID_DIM = 1200
L3_PIXEL_SIZE_M = TILE_SIZE_M / L3_GRID_DIM
MODIS_SINU_PROJ4 = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"

_THREAD_LOCAL = threading.local()


def _get_transformers() -> tuple[pyproj.Transformer, pyproj.Transformer]:
    to_sinu: pyproj.Transformer | None = getattr(_THREAD_LOCAL, "to_sinu", None)
    to_wgs84: pyproj.Transformer | None = getattr(_THREAD_LOCAL, "to_wgs84", None)
    if to_sinu is None or to_wgs84 is None:
        to_sinu = pyproj.Transformer.from_crs("EPSG:4326", MODIS_SINU_PROJ4, always_xy=True)
        to_wgs84 = pyproj.Transformer.from_crs(MODIS_SINU_PROJ4, "EPSG:4326", always_xy=True)
        _THREAD_LOCAL.to_sinu = to_sinu
        _THREAD_LOCAL.to_wgs84 = to_wgs84
    return to_sinu, to_wgs84


def sinusoidal_tile_bounds_m(h: int, v: int) -> tuple[float, float, float, float]:
    """Returns (x_min, y_min, x_max, y_max) in MODIS Sinusoidal meters for tile (h, v)."""
    if not (0 <= h < H_TILES and 0 <= v < V_TILES):
        raise ValueError(f"Sinusoidal tile index out of bounds: h={h}, v={v}")
    x_min = -HALF_CIRCUMFERENCE_M + h * TILE_SIZE_M
    y_max = (HALF_CIRCUMFERENCE_M * 0.5) - v * TILE_SIZE_M
    return x_min, y_max - TILE_SIZE_M, x_min + TILE_SIZE_M, y_max


def sinusoidal_xy_to_latlon(
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized conversion from Sinusoidal (x, y) meters to WGS84 (lat, lon, valid_mask)."""
    x_arr = np.asarray(x_m, dtype=np.float64)
    y_arr = np.asarray(y_m, dtype=np.float64)
    max_y = HALF_CIRCUMFERENCE_M * 0.5
    phi = np.clip(y_arr / R_EARTH_M, -math.pi * 0.5, math.pi * 0.5)
    # Inverse PROJ wraps |lon| > 180 deg back into [-180, 180]; reject points outside globe oval.
    in_oval = (
        np.isfinite(x_arr)
        & np.isfinite(y_arr)
        & (np.abs(y_arr) <= max_y + 1e-6)
        & (np.abs(x_arr) <= HALF_CIRCUMFERENCE_M * np.cos(phi) + 1e-6)
    )
    _, to_wgs84 = _get_transformers()
    lon_raw, lat_raw = to_wgs84.transform(x_arr, y_arr)
    lon = np.asarray(lon_raw, dtype=np.float64)
    lat = np.asarray(lat_raw, dtype=np.float64)
    valid = (
        in_oval
        & np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90.0)
        & (np.abs(lon) <= 180.0)
    )
    return lat, lon, valid


def sinusoidal_grid_latlon(
    h: int,
    v: int,
    nrows: int = L3_GRID_DIM,
    ncols: int = L3_GRID_DIM,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Computes pixel-center WGS84 (lat, lon, valid_mask) arrays for L3 Sinusoidal tile."""
    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(h, v)
    y_min = y_max - TILE_SIZE_M
    dx = (x_max - x_min) / ncols
    dy = (y_max - y_min) / nrows
    col_x = x_min + (np.arange(ncols, dtype=np.float64) + 0.5) * dx
    row_y = y_max - (np.arange(nrows, dtype=np.float64) + 0.5) * dy
    x_2d, y_2d = np.meshgrid(col_x, row_y)
    return sinusoidal_xy_to_latlon(x_2d, y_2d)


def _sample_ring_segments(
    coords: Sequence[Sequence[float]],
    step_deg: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lons_out: list[NDArray[np.float64]] = []
    lats_out: list[NDArray[np.float64]] = []
    for (lon0, lat0), (lon1, lat1) in zip(coords[:-1], coords[1:], strict=False):
        seg_len = max(abs(lon1 - lon0), abs(lat1 - lat0))
        n_pts = max(2, int(math.ceil(seg_len / step_deg)) + 1)
        lons_out.append(np.linspace(lon0, lon1, n_pts, dtype=np.float64))
        lats_out.append(np.linspace(lat0, lat1, n_pts, dtype=np.float64))
    if not lons_out:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(lons_out), np.concatenate(lats_out)


class SinusoidalTileResolver(SpatialTileResolverPort):
    """Discovers intersecting MODIS/VIIRS hXXvYY tiles via dense perimeter+interior sampling."""

    def __init__(self, step_deg: float = 0.05) -> None:
        if step_deg <= 0.0:
            raise ValueError(f"step_deg must be > 0, got {step_deg}")
        self._step_deg = step_deg

    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        lon_chunks: list[NDArray[np.float64]] = []
        lat_chunks: list[NDArray[np.float64]] = []
        for b in shard.span.split_antimeridian():
            bbox_ring = [
                (b.west, b.south),
                (b.east, b.south),
                (b.east, b.north),
                (b.west, b.north),
                (b.west, b.south),
            ]
            r_lon, r_lat = _sample_ring_segments(bbox_ring, self._step_deg)
            lon_chunks.append(r_lon)
            lat_chunks.append(r_lat)
            nx = max(2, int(math.ceil((b.east - b.west) / self._step_deg)) + 1)
            ny = max(2, int(math.ceil((b.north - b.south) / self._step_deg)) + 1)
            gx = np.linspace(b.west, b.east, nx, dtype=np.float64)
            gy = np.linspace(b.south, b.north, ny, dtype=np.float64)
            grid_lon, grid_lat = np.meshgrid(gx, gy)
            lon_chunks.append(grid_lon.ravel())
            lat_chunks.append(grid_lat.ravel())

        all_lon = np.concatenate(lon_chunks) if lon_chunks else np.empty(0, dtype=np.float64)
        all_lat = np.concatenate(lat_chunks) if lat_chunks else np.empty(0, dtype=np.float64)
        if all_lon.size == 0:
            return ()

        to_sinu, _ = _get_transformers()
        x_raw, y_raw = to_sinu.transform(all_lon, all_lat)
        x_m = np.asarray(x_raw, dtype=np.float64)
        y_m = np.asarray(y_raw, dtype=np.float64)
        valid = np.isfinite(x_m) & np.isfinite(y_m)
        if not np.any(valid):
            return ()

        h_idx = np.clip(
            np.floor((x_m[valid] + HALF_CIRCUMFERENCE_M) / TILE_SIZE_M).astype(np.int64),
            0,
            H_TILES - 1,
        )
        y_top = HALF_CIRCUMFERENCE_M * 0.5
        v_idx = np.clip(
            np.floor((y_top - y_m[valid]) / TILE_SIZE_M).astype(np.int64),
            0,
            V_TILES - 1,
        )
        unique_pairs = np.unique(np.column_stack([h_idx, v_idx]), axis=0)
        return tuple(sorted(f"h{int(h):02d}v{int(v):02d}" for h, v in unique_pairs))


_TILE_ID_RE = re.compile(r"^h(\d{2})v(\d{2})$", re.IGNORECASE)

_LUT_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "row_idx": pl.UInt16(),
        "col_idx": pl.UInt16(),
        "pixel_idx": pl.UInt32(),
        "lat": pl.Float64(),
        "lon": pl.Float64(),
        "h3_cell_sk": pl.UInt64(),
        "shard_id": pl.Utf8(),
    }
)


def parse_tile_id(tile_id: str) -> tuple[int, int]:
    """Parses a canonical MODIS/VIIRS 'hXXvYY' identifier into integer (h, v)."""
    match = _TILE_ID_RE.match(tile_id.strip())
    if match is None:
        raise ValueError(f"Invalid Sinusoidal tile_id {tile_id!r}; expected 'hXXvYY'")
    h, v = int(match.group(1)), int(match.group(2))
    if not (0 <= h < H_TILES and 0 <= v < V_TILES):
        raise ValueError(f"Sinusoidal tile index out of bounds: h={h}, v={v}")
    return h, v


class SinusoidalH3LutStore:
    """Persistent shape-keyed Sinusoidal pixel -> H3 lookup table store.

    Strictly keyed by ``(h, v, nrows, ncols, grid_res)`` under
    ``<lut_root>/res{grid_res}/{nrows}x{ncols}/h{h:02d}v{v:02d}.parquet`` so
    mixed sensor grid shapes (1200x1200, 2400x2400, 4800x4800, etc.) never collide.
    """

    def __init__(
        self,
        lut_root: Path,
        *,
        shard_resolution: int = 1,
        max_cache_entries: int = 4,
    ) -> None:
        if not 0 <= shard_resolution <= 15:
            raise ValueError(f"Invalid shard_resolution: {shard_resolution}")
        if max_cache_entries < 0:
            raise ValueError(f"max_cache_entries must be >= 0, got {max_cache_entries}")
        self._lut_root = Path(lut_root)
        self._shard_resolution = shard_resolution
        self._max_cache_entries = max_cache_entries
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[int, int, int, int, int], pl.DataFrame] = OrderedDict()

    @property
    def lut_root(self) -> Path:
        return self._lut_root

    def _cache_put(self, key: tuple[int, int, int, int, int], df: pl.DataFrame) -> None:
        if self._max_cache_entries <= 0:
            return
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = df
            return
        while len(self._cache) >= self._max_cache_entries:
            self._cache.popitem(last=False)
        self._cache[key] = df

    def lut_path(
        self,
        h: int,
        v: int,
        nrows: int,
        ncols: int,
        grid_res: int = 6,
    ) -> Path:
        """Returns canonical Parquet path keyed by (h, v, nrows, ncols, grid_res)."""
        if not (0 <= h < H_TILES and 0 <= v < V_TILES):
            raise ValueError(f"Sinusoidal tile index out of bounds: h={h}, v={v}")
        if nrows <= 0 or ncols <= 0:
            raise ValueError(f"Grid dimensions must be > 0, got ({nrows}, {ncols})")
        if not (self._shard_resolution <= grid_res <= 15):
            raise ValueError(f"grid_res ({grid_res}) must be in [{self._shard_resolution}, 15]")
        tile_id = f"h{h:02d}v{v:02d}"
        return self._lut_root / f"res{grid_res}" / f"{nrows}x{ncols}" / f"{tile_id}.parquet"

    def get_or_build(
        self,
        h: int,
        v: int,
        nrows: int,
        ncols: int,
        grid_res: int = 6,
    ) -> pl.DataFrame:
        """Loads cached Parquet LUT or builds, persists atomically, and returns it."""
        key = (h, v, nrows, ncols, grid_res)
        path = self.lut_path(h, v, nrows, ncols, grid_res)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            if path.exists():
                loaded = pl.read_parquet(path)
                self._cache_put(key, loaded)
                return loaded

            built = self._build_lut_df(h, v, nrows, ncols, grid_res)
            atomic_write_parquet(built, path)
            self._cache_put(key, built)
            return built

    def scan_or_build(
        self,
        h: int,
        v: int,
        nrows: int,
        ncols: int,
        grid_res: int = 6,
    ) -> pl.LazyFrame:
        """Ensures the Parquet LUT exists on disk and returns a lazy Parquet scan."""
        path = self.lut_path(h, v, nrows, ncols, grid_res)
        with self._lock:
            if not path.exists():
                key = (h, v, nrows, ncols, grid_res)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    atomic_write_parquet(cached, path)
                else:
                    built = self._build_lut_df(h, v, nrows, ncols, grid_res)
                    atomic_write_parquet(built, path)
                    self._cache_put(key, built)
        return pl.scan_parquet(path)

    def _build_lut_df(
        self,
        h: int,
        v: int,
        nrows: int,
        ncols: int,
        grid_res: int,
    ) -> pl.DataFrame:
        lat_2d, lon_2d, valid_2d = sinusoidal_grid_latlon(h, v, nrows=nrows, ncols=ncols)
        rows_v, cols_v = np.nonzero(valid_2d)
        if rows_v.size == 0:
            return pl.DataFrame(schema=_LUT_POLARS_SCHEMA)

        lats_v = lat_2d[rows_v, cols_v]
        lons_raw = lon_2d[rows_v, cols_v]
        lons_v = np.where(lons_raw >= 180.0, -180.0, np.where(lons_raw < -180.0, -180.0, lons_raw))
        pixel_idx = (rows_v.astype(np.uint64) * np.uint64(ncols) + cols_v.astype(np.uint64)).astype(
            np.uint32
        )

        df = (
            pl.DataFrame(
                {
                    "row_idx": pl.Series(values=rows_v.astype(np.uint16), dtype=pl.UInt16),
                    "col_idx": pl.Series(values=cols_v.astype(np.uint16), dtype=pl.UInt16),
                    "pixel_idx": pl.Series(values=pixel_idx, dtype=pl.UInt32),
                    "lat": pl.Series(values=lats_v.astype(np.float64), dtype=pl.Float64),
                    "lon": pl.Series(values=lons_v.astype(np.float64), dtype=pl.Float64),
                }
            )
            .with_columns(
                plh3.latlng_to_cell("lat", "lon", grid_res, return_dtype=pl.UInt64).alias(
                    "h3_cell_sk"
                )
            )
            .with_columns(
                plh3.int_to_str(plh3.cell_to_parent("h3_cell_sk", self._shard_resolution)).alias(
                    "shard_id"
                )
            )
        )
        return df.select(list(_LUT_POLARS_SCHEMA.keys())).cast(_LUT_POLARS_SCHEMA)
