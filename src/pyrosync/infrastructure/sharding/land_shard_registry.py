"""Planetary land-bearing H3 shard registry and Sinusoidal tile lookup index."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import h3
import numpy as np
import polars as pl
import shapely
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import AoiPresetSpec, SpatialShardSpec
from pyrosync.domain.models.value_objects import BoundingBox, GeoSpan
from pyrosync.domain.policies.global_sharding import (
    boundary_geo_span_from_h3,
    preset_covering_shard_ids,
    shard_halo_ids,
)
from pyrosync.domain.policies.spatial_poly import geojson_or_bbox_to_h3_poly
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.infrastructure.decoders._common import atomic_write_parquet
from pyrosync.infrastructure.decoders.sinusoidal_proj import SinusoidalTileResolver

LandMaskFn = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]

# Coarse Earth continental + major island polygons (lon, lat) in [-180, 180].
_EARTH_LAND_RINGS: tuple[tuple[tuple[float, float], ...], ...] = (
    # North & Central America
    (
        (-168.0, 66.0),
        (-162.0, 55.0),
        (-150.0, 60.0),
        (-136.0, 58.0),
        (-125.0, 49.0),
        (-124.0, 40.0),
        (-117.0, 32.0),
        (-110.0, 23.0),
        (-105.0, 20.0),
        (-92.0, 15.0),
        (-83.0, 9.0),
        (-78.0, 8.0),
        (-77.0, 11.0),
        (-88.0, 16.0),
        (-87.0, 21.0),
        (-97.0, 22.0),
        (-97.0, 26.0),
        (-90.0, 29.0),
        (-82.0, 28.0),
        (-80.0, 25.0),
        (-81.0, 31.0),
        (-75.0, 35.0),
        (-70.0, 42.0),
        (-66.0, 44.0),
        (-60.0, 46.0),
        (-53.0, 47.0),
        (-55.0, 52.0),
        (-64.0, 60.0),
        (-78.0, 63.0),
        (-94.0, 69.0),
        (-125.0, 71.0),
        (-156.0, 71.0),
        (-166.0, 68.0),
        (-168.0, 66.0),
    ),
    # Canadian Arctic Archipelago
    (
        (-125.0, 72.0),
        (-95.0, 70.0),
        (-65.0, 64.0),
        (-62.0, 74.0),
        (-78.0, 83.0),
        (-120.0, 78.0),
        (-125.0, 72.0),
    ),
    # Greenland
    (
        (-54.0, 60.0),
        (-43.0, 60.0),
        (-33.0, 68.0),
        (-18.0, 75.0),
        (-18.0, 82.0),
        (-40.0, 83.0),
        (-70.0, 78.0),
        (-54.0, 68.0),
        (-54.0, 60.0),
    ),
    # Caribbean
    ((-85.0, 22.0), (-74.0, 20.0), (-66.0, 18.0), (-68.0, 19.0), (-79.0, 23.0), (-85.0, 22.0)),
    # South America
    (
        (-78.0, 9.0),
        (-75.0, 11.0),
        (-62.0, 11.0),
        (-50.0, 1.0),
        (-35.0, -6.0),
        (-38.0, -14.0),
        (-40.0, -21.0),
        (-48.0, -26.0),
        (-53.0, -34.0),
        (-62.0, -40.0),
        (-66.0, -45.0),
        (-68.0, -55.0),
        (-73.0, -54.0),
        (-75.0, -46.0),
        (-72.0, -35.0),
        (-71.0, -18.0),
        (-77.0, -12.0),
        (-81.0, -5.0),
        (-78.0, 3.0),
        (-78.0, 9.0),
    ),
    # Great Britain & Ireland
    ((-11.0, 51.0), (-6.0, 50.0), (2.0, 51.0), (0.0, 58.0), (-8.0, 58.0), (-11.0, 51.0)),
    # Iceland
    ((-24.0, 64.0), (-14.0, 64.0), (-14.0, 66.5), (-24.0, 66.5), (-24.0, 64.0)),
    # Continental Europe & Scandinavia
    (
        (-9.0, 37.0),
        (-6.0, 36.0),
        (0.0, 39.0),
        (5.0, 43.0),
        (12.0, 44.0),
        (18.0, 40.0),
        (23.0, 37.0),
        (27.0, 41.0),
        (30.0, 45.0),
        (38.0, 46.0),
        (40.0, 42.0),
        (48.0, 40.0),
        (50.0, 46.0),
        (58.0, 52.0),
        (60.0, 68.0),
        (28.0, 71.0),
        (16.0, 69.0),
        (5.0, 61.0),
        (8.0, 58.0),
        (8.0, 54.0),
        (2.0, 51.0),
        (-5.0, 48.0),
        (-2.0, 43.0),
        (-9.0, 43.0),
        (-9.0, 37.0),
    ),
    # Africa
    (
        (-17.0, 15.0),
        (-13.0, 9.0),
        (-8.0, 4.0),
        (3.0, 6.0),
        (9.0, 4.0),
        (12.0, -6.0),
        (12.0, -18.0),
        (18.0, -35.0),
        (26.0, -34.0),
        (33.0, -26.0),
        (40.0, -15.0),
        (41.0, -2.0),
        (51.0, 12.0),
        (43.0, 12.0),
        (33.0, 31.0),
        (20.0, 32.0),
        (10.0, 37.0),
        (-6.0, 36.0),
        (-13.0, 28.0),
        (-17.0, 15.0),
    ),
    # Madagascar
    ((43.0, -25.0), (47.0, -25.0), (50.0, -15.0), (49.0, -12.0), (44.0, -17.0), (43.0, -25.0)),
    # Eurasia, Arabia, India & SE Asia
    (
        (27.0, 41.0),
        (35.0, 36.0),
        (34.0, 30.0),
        (44.0, 12.0),
        (60.0, 22.0),
        (62.0, 25.0),
        (72.0, 20.0),
        (77.0, 8.0),
        (81.0, 14.0),
        (89.0, 22.0),
        (98.0, 16.0),
        (104.0, 1.0),
        (105.0, 10.0),
        (109.0, 13.0),
        (108.0, 21.0),
        (120.0, 24.0),
        (122.0, 31.0),
        (120.0, 38.0),
        (129.0, 35.0),
        (135.0, 44.0),
        (142.0, 54.0),
        (160.0, 55.0),
        (163.0, 60.0),
        (180.0, 66.0),
        (180.0, 71.0),
        (140.0, 73.0),
        (105.0, 77.0),
        (70.0, 73.0),
        (60.0, 68.0),
        (58.0, 52.0),
        (50.0, 46.0),
        (48.0, 40.0),
        (40.0, 42.0),
        (30.0, 45.0),
        (27.0, 41.0),
    ),
    # Chukotka west-of-antimeridian sliver
    ((-180.0, 65.0), (-170.0, 66.0), (-174.0, 69.0), (-180.0, 70.0), (-180.0, 65.0)),
    # Sri Lanka
    ((79.5, 6.0), (81.8, 6.0), (81.8, 9.8), (79.5, 9.8), (79.5, 6.0)),
    # Philippines & Taiwan
    ((117.0, 6.0), (126.0, 6.0), (122.0, 25.0), (119.0, 25.0), (117.0, 6.0)),
    # Maritime Continent (Sumatra, Java, Borneo, Sulawesi)
    (
        (95.0, 5.0),
        (106.0, -7.0),
        (115.0, -8.5),
        (125.0, -8.0),
        (126.0, 2.0),
        (118.0, 6.0),
        (108.0, 2.0),
        (104.0, -2.0),
        (95.0, 5.0),
    ),
    # Japan
    ((130.0, 31.0), (141.0, 38.0), (145.0, 45.0), (140.0, 45.0), (130.0, 34.0), (130.0, 31.0)),
    # New Guinea
    ((131.0, -2.0), (141.0, -2.5), (150.0, -10.0), (142.0, -9.0), (132.0, -5.0), (131.0, -2.0)),
    # Australia & Tasmania
    (
        (113.0, -22.0),
        (122.0, -17.0),
        (131.0, -12.0),
        (136.0, -12.0),
        (142.0, -11.0),
        (153.0, -26.0),
        (150.0, -37.0),
        (147.0, -43.0),
        (144.0, -39.0),
        (135.0, -34.0),
        (122.0, -34.0),
        (115.0, -34.0),
        (113.0, -22.0),
    ),
    # New Zealand
    (
        (166.0, -46.0),
        (173.0, -41.0),
        (178.0, -37.0),
        (173.0, -35.0),
        (170.0, -42.0),
        (166.0, -46.0),
    ),
    # Fiji & Hawaii island groups
    ((177.0, -18.2), (179.9, -16.2), (179.9, -18.2), (177.0, -18.2)),
    ((-160.0, 19.0), (-154.8, 19.0), (-154.8, 22.2), (-160.0, 22.2), (-160.0, 19.0)),
)

_PREPARED_LAND_POLY: MultiPolygon | None = None


def _get_builtin_land_poly() -> MultiPolygon:
    global _PREPARED_LAND_POLY
    if _PREPARED_LAND_POLY is None:
        poly = MultiPolygon([Polygon(ring) for ring in _EARTH_LAND_RINGS])
        shapely.prepare(poly)
        _PREPARED_LAND_POLY = poly
    return _PREPARED_LAND_POLY


def _default_land_mask(lats: NDArray[np.float64], lons: NDArray[np.float64]) -> NDArray[np.bool_]:
    land_poly = _get_builtin_land_poly()
    return np.asarray(shapely.contains_xy(land_poly, lons, lats), dtype=np.bool_)


def _optional_global_land_mask_fn() -> LandMaskFn | None:
    try:
        mod = importlib.import_module("global_land_mask")
        globe = mod.globe
    except ImportError:
        return None

    def _mask(lats: NDArray[np.float64], lons: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.asarray(globe.is_land(lats, lons), dtype=np.bool_)

    return _mask


def _all_h3_cells_at_resolution(res: int) -> list[str]:
    cells: list[str] = []
    for base in h3.get_res0_cells():
        if res == 0:
            cells.append(str(base))
        else:
            cells.extend(str(c) for c in h3.cell_to_children(base, res))
    return sorted(set(cells))


class LandShardRegistry(ShardRegistryPort):
    """Planetary land-bearing H3 shard registry backed by Parquet caches."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        shard_resolution: int = 1,
        exclude_antarctica: bool = True,
        min_lat: float = -60.0,
        max_lat: float = 85.0,
        coastal_ring_buffer: int = 1,
        land_mask_fn: LandMaskFn | None = None,
        use_optional_global_land_mask: bool = False,
        tile_step_deg: float = 0.25,
    ) -> None:
        if not 0 <= shard_resolution <= 3:
            raise ValueError(f"Unsupported shard_resolution={shard_resolution}; expected 0..3")
        if min_lat >= max_lat:
            raise ValueError(f"min_lat ({min_lat}) must be < max_lat ({max_lat})")
        if coastal_ring_buffer < 0:
            raise ValueError(f"coastal_ring_buffer must be >= 0, got {coastal_ring_buffer}")

        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._shard_resolution = shard_resolution
        self._effective_min_lat = max(min_lat, -60.0) if exclude_antarctica else min_lat
        self._max_lat = max_lat
        self._coastal_ring_buffer = coastal_ring_buffer
        self._tile_step_deg = tile_step_deg

        resolved_mask_fn = land_mask_fn
        if resolved_mask_fn is None and use_optional_global_land_mask:
            resolved_mask_fn = _optional_global_land_mask_fn()
        if resolved_mask_fn is None:
            resolved_mask_fn = _default_land_mask
        self._land_mask_fn = resolved_mask_fn

        self._shards: tuple[SpatialShardSpec, ...] = ()
        self._by_id: dict[str, SpatialShardSpec] = {}
        self._shards_by_tile: dict[str, tuple[str, ...]] = {}
        self._load_or_build()

    @property
    def shards_parquet_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"land_shards_res{self._shard_resolution}.parquet"

    @property
    def tile_map_parquet_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / "sinusoidal_tile_shard_map.parquet"

    def _load_or_build(self) -> None:
        shards_path = self.shards_parquet_path
        tile_map_path = self.tile_map_parquet_path
        if (
            shards_path is not None
            and tile_map_path is not None
            and shards_path.exists()
            and tile_map_path.exists()
        ):
            self._load_from_parquet(shards_path, tile_map_path)
            return

        self.build_and_save()

    def build_and_save(self) -> tuple[SpatialShardSpec, ...]:
        """Recomputes planetary land shards + tile mapping and persists Parquet caches."""
        candidate_ids = _all_h3_cells_at_resolution(self._shard_resolution)
        sample_res = min(15, self._shard_resolution + 2)

        core_land_ids: set[str] = set()
        for cid in candidate_ids:
            c_lat, _ = h3.cell_to_latlng(cid)
            if not (self._effective_min_lat <= float(c_lat) <= self._max_lat):
                continue
            sample_cells = list(h3.cell_to_children(cid, sample_res))
            sample_cells.append(cid)
            coords = [h3.cell_to_latlng(sc) for sc in sample_cells]
            lats = np.array([float(p[0]) for p in coords], dtype=np.float64)
            lons = np.array([float(p[1]) for p in coords], dtype=np.float64)
            if bool(np.any(self._land_mask_fn(lats, lons))):
                core_land_ids.add(cid)

        retained_ids: set[str] = set(core_land_ids)
        if self._coastal_ring_buffer > 0:
            for cid in core_land_ids:
                for neighbor in h3.grid_disk(cid, self._coastal_ring_buffer):
                    nid = str(neighbor)
                    n_lat, _ = h3.cell_to_latlng(nid)
                    if self._effective_min_lat <= float(n_lat) <= self._max_lat:
                        retained_ids.add(nid)

        tile_resolver = SinusoidalTileResolver(step_deg=self._tile_step_deg)
        sorted_ids = sorted(retained_ids)
        specs: list[SpatialShardSpec] = []
        for cid in sorted_ids:
            c_lat, c_lon = h3.cell_to_latlng(cid)
            span = boundary_geo_span_from_h3(cid)
            neighbors = tuple(
                sorted(n for n in shard_halo_ids(cid, k=1) if n != cid and n in retained_ids)
            )
            proto = SpatialShardSpec(
                shard_id=cid,
                shard_resolution=self._shard_resolution,
                center_lat=float(c_lat),
                center_lon=float(c_lon),
                span=span,
                neighbor_shard_ids=neighbors,
                intersecting_tile_ids=(),
                is_land_bearing=(cid in core_land_ids),
                is_polar_ice=abs(float(c_lat)) >= 70.0,
            )
            tiles = tile_resolver.resolve_sinusoidal_tiles(proto)
            specs.append(
                SpatialShardSpec(
                    shard_id=proto.shard_id,
                    shard_resolution=proto.shard_resolution,
                    center_lat=proto.center_lat,
                    center_lon=proto.center_lon,
                    span=proto.span,
                    neighbor_shard_ids=proto.neighbor_shard_ids,
                    intersecting_tile_ids=tiles,
                    is_land_bearing=proto.is_land_bearing,
                    is_polar_ice=proto.is_polar_ice,
                )
            )

        self._set_index(tuple(specs))
        shards_path = self.shards_parquet_path
        tile_map_path = self.tile_map_parquet_path
        if shards_path is not None and tile_map_path is not None:
            shards_df = pl.DataFrame(
                {
                    "shard_id": [s.shard_id for s in specs],
                    "shard_resolution": pl.Series(
                        [s.shard_resolution for s in specs], dtype=pl.Int8
                    ),
                    "center_lat": [s.center_lat for s in specs],
                    "center_lon": [s.center_lon for s in specs],
                    "west": [s.span.west for s in specs],
                    "south": [s.span.south for s in specs],
                    "east": [s.span.east for s in specs],
                    "north": [s.span.north for s in specs],
                    "neighbor_shard_ids": [list(s.neighbor_shard_ids) for s in specs],
                    "intersecting_tile_ids": [list(s.intersecting_tile_ids) for s in specs],
                    "is_land_bearing": [s.is_land_bearing for s in specs],
                    "is_polar_ice": [s.is_polar_ice for s in specs],
                }
            )
            tile_rows = sorted(
                {(tid, s.shard_id) for s in specs for tid in s.intersecting_tile_ids}
            )
            tile_df = pl.DataFrame(
                {
                    "tile_id": pl.Series([t for t, _ in tile_rows], dtype=pl.Utf8),
                    "shard_id": pl.Series([sid for _, sid in tile_rows], dtype=pl.Utf8),
                }
            )
            atomic_write_parquet(shards_df, shards_path)
            atomic_write_parquet(tile_df, tile_map_path)
        return self._shards

    def _load_from_parquet(self, shards_path: Path, tile_map_path: Path) -> None:
        df = pl.read_parquet(shards_path)
        specs = tuple(
            SpatialShardSpec(
                shard_id=str(sid),
                shard_resolution=int(res),
                center_lat=float(clat),
                center_lon=float(clon),
                span=GeoSpan(west=float(w), south=float(s), east=float(e), north=float(n)),
                neighbor_shard_ids=tuple(str(x) for x in nbrs),
                intersecting_tile_ids=tuple(str(x) for x in tiles),
                is_land_bearing=bool(is_land),
                is_polar_ice=bool(is_ice),
            )
            for sid, res, clat, clon, w, s, e, n, nbrs, tiles, is_land, is_ice in zip(
                df.get_column("shard_id").to_list(),
                df.get_column("shard_resolution").to_list(),
                df.get_column("center_lat").to_list(),
                df.get_column("center_lon").to_list(),
                df.get_column("west").to_list(),
                df.get_column("south").to_list(),
                df.get_column("east").to_list(),
                df.get_column("north").to_list(),
                df.get_column("neighbor_shard_ids").to_list(),
                df.get_column("intersecting_tile_ids").to_list(),
                df.get_column("is_land_bearing").to_list(),
                df.get_column("is_polar_ice").to_list(),
                strict=True,
            )
        )
        tile_df = pl.read_parquet(tile_map_path)
        shards_by_tile: dict[str, set[str]] = {}
        for tid, sid in zip(
            tile_df.get_column("tile_id").to_list(),
            tile_df.get_column("shard_id").to_list(),
            strict=True,
        ):
            shards_by_tile.setdefault(str(tid), set()).add(str(sid))

        self._shards = tuple(sorted(specs, key=lambda item: item.shard_id))
        self._by_id = {spec.shard_id: spec for spec in self._shards}
        self._shards_by_tile = {
            tid: tuple(sorted(sids)) for tid, sids in sorted(shards_by_tile.items())
        }

    def _set_index(self, specs: tuple[SpatialShardSpec, ...]) -> None:
        self._shards = tuple(sorted(specs, key=lambda item: item.shard_id))
        self._by_id = {spec.shard_id: spec for spec in self._shards}
        shards_by_tile: dict[str, set[str]] = {}
        for spec in self._shards:
            for tid in spec.intersecting_tile_ids:
                shards_by_tile.setdefault(tid, set()).add(spec.shard_id)
        self._shards_by_tile = {
            tid: tuple(sorted(sids)) for tid, sids in sorted(shards_by_tile.items())
        }

    def all_land_shards(self) -> tuple[SpatialShardSpec, ...]:
        return self._shards

    def get_shard(self, shard_id: str) -> SpatialShardSpec:
        spec = self._by_id.get(shard_id)
        if spec is None:
            raise ConfigurationError(f"Unknown shard_id requested: {shard_id!r}")
        return spec

    def shards_for_bbox(self, span: GeoSpan) -> tuple[SpatialShardSpec, ...]:
        matched_ids: set[str] = set()
        steps = 7
        for antimeridian_box in span.split_antimeridian():
            for box in _split_long_box(antimeridian_box):
                poly = geojson_or_bbox_to_h3_poly(box, None)
                matched_ids.update(
                    str(c) for c in h3.polygon_to_cells(poly, self._shard_resolution)
                )
                for i in range(steps):
                    lat = box.south + (box.north - box.south) * (i / (steps - 1))
                    for j in range(steps):
                        lon = box.west + (box.east - box.west) * (j / (steps - 1))
                        norm_lon = -180.0 if lon >= 180.0 else lon
                        cell = str(h3.latlng_to_cell(lat, norm_lon, self._shard_resolution))
                        matched_ids.add(cell)
        return tuple(self._by_id[sid] for sid in sorted(matched_ids) if sid in self._by_id)

    def shards_for_preset(self, preset: AoiPresetSpec) -> tuple[SpatialShardSpec, ...]:
        matched_ids = set(preset_covering_shard_ids(preset, self._shard_resolution))
        for spec in self.shards_for_bbox(
            GeoSpan(preset.bbox.west, preset.bbox.south, preset.bbox.east, preset.bbox.north)
        ):
            matched_ids.add(spec.shard_id)
        return tuple(self._by_id[sid] for sid in sorted(matched_ids) if sid in self._by_id)

    def shards_with_halo(self, shard_ids: Sequence[str], k: int = 1) -> tuple[str, ...]:
        if k < 0:
            raise ValueError(f"Halo k must be >= 0, got {k}")
        expanded: set[str] = set()
        for sid in shard_ids:
            if sid not in self._by_id:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")
            for neighbor in shard_halo_ids(sid, k=k):
                if neighbor in self._by_id:
                    expanded.add(neighbor)
        return tuple(sorted(expanded))

    def tiles_for_shards(self, shard_ids: Sequence[str]) -> tuple[str, ...]:
        tiles: set[str] = set()
        for sid in shard_ids:
            tiles.update(self.get_shard(sid).intersecting_tile_ids)
        return tuple(sorted(tiles))

    def shards_for_tile(self, tile_id: str) -> tuple[str, ...]:
        return self._shards_by_tile.get(tile_id, ())


def _split_long_box(box: BoundingBox, max_lon_span: float = 90.0) -> list[BoundingBox]:
    """Slice wide longitude boxes into <=90 deg segments so H3 edges stay convex."""
    lon_span = box.east - box.west
    if lon_span <= max_lon_span:
        return [box]
    n_slices = math.ceil(lon_span / max_lon_span)
    step = lon_span / n_slices
    return [
        BoundingBox(
            west=box.west + idx * step,
            south=box.south,
            east=box.east if idx == n_slices - 1 else box.west + (idx + 1) * step,
            north=box.north,
        )
        for idx in range(n_slices)
    ]
