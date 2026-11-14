"""MODIS/VIIRS Sinusoidal projection math (R=6371007.181m) and AOI tile discovery."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry import box, shape

from pyrosync.domain.models.entities import RegionSpec
from pyrosync.domain.ports.decoders import SpatialTileResolverPort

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

    def resolve_sinusoidal_tiles(self, region: RegionSpec) -> tuple[str, ...]:
        if region.geojson_polygon is not None:
            poly = shape(region.geojson_polygon)
            rings = region.geojson_polygon["coordinates"]
            ring_samples = [_sample_ring_segments(ring, self._step_deg) for ring in rings]
            perim_lon = np.concatenate([lon for lon, _ in ring_samples])
            perim_lat = np.concatenate([lat for _, lat in ring_samples])
        else:
            b = region.bbox
            poly = box(b.west, b.south, b.east, b.north)
            bbox_ring = [
                (b.west, b.south),
                (b.east, b.south),
                (b.east, b.north),
                (b.west, b.north),
                (b.west, b.south),
            ]
            perim_lon, perim_lat = _sample_ring_segments(bbox_ring, self._step_deg)

        min_lon, min_lat, max_lon, max_lat = poly.bounds
        nx = max(2, int(math.ceil((max_lon - min_lon) / self._step_deg)) + 1)
        ny = max(2, int(math.ceil((max_lat - min_lat) / self._step_deg)) + 1)
        gx = np.linspace(min_lon, max_lon, nx, dtype=np.float64)
        gy = np.linspace(min_lat, max_lat, ny, dtype=np.float64)
        grid_lon, grid_lat = np.meshgrid(gx, gy)
        flat_lon = grid_lon.ravel()
        flat_lat = grid_lat.ravel()
        inside = np.asarray(shapely.intersects_xy(poly, flat_lon, flat_lat), dtype=np.bool_)

        all_lon = np.concatenate([perim_lon, flat_lon[inside]])
        all_lat = np.concatenate([perim_lat, flat_lat[inside]])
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
