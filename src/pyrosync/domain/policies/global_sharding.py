"""Pure stateless H3 global sharding policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import h3
import polars as pl
import polars_h3 as plh3

from pyrosync.domain.models.entities import AoiPresetSpec, SpatialShardSpec
from pyrosync.domain.models.value_objects import GeoSpan
from pyrosync.domain.policies.spatial_poly import geojson_or_bbox_to_h3_poly


def resolve_shard_id_expr(lat_col: str, lon_col: str, shard_res: int = 1) -> pl.Expr:
    """Vectorized Polars expression assigning each point to its H3 Res-1 shard ID."""
    lat_expr = pl.col(lat_col).cast(pl.Float64)
    lon_expr = (
        pl.when(pl.col(lon_col).cast(pl.Float64) >= 180.0)
        .then(-180.0)
        .otherwise(pl.col(lon_col).cast(pl.Float64))
    )
    return cast(pl.Expr, plh3.latlng_to_cell(lat_expr, lon_expr, shard_res, return_dtype=pl.Utf8))


def shard_halo_ids(shard_id: str, k: int = 1) -> tuple[str, ...]:
    """Returns k-ring halo shard IDs including the center shard (pentagon-safe)."""
    return tuple(str(cell) for cell in h3.grid_disk(shard_id, k))


def shard_owner_for_cell(cell_sk: int, shard_res: int = 1) -> str:
    """Resolves the canonical parent shard ID string owning an H3 cell surrogate key."""
    cell_hex = h3.int_to_str(cell_sk)
    return str(h3.cell_to_parent(cell_hex, shard_res))


def boundary_geo_span_from_h3(shard_id: str) -> GeoSpan:
    """Computes minimal GeoSpan for an H3 cell, handling polar caps and antimeridian."""
    res = int(h3.get_resolution(shard_id))
    boundary = h3.cell_to_boundary(shard_id)
    lats = [float(lat) for lat, _ in boundary]
    lons = sorted(float(lon) for _, lon in boundary)

    if str(h3.latlng_to_cell(90.0, 0.0, res)) == shard_id:
        return GeoSpan(west=-180.0, south=min(lats), east=180.0, north=90.0)
    if str(h3.latlng_to_cell(-90.0, 0.0, res)) == shard_id:
        return GeoSpan(west=-180.0, south=-90.0, east=180.0, north=max(lats))

    # Minimal longitudinal arc equals the complement of the largest circular gap.
    n = len(lons)
    gaps: list[tuple[float, float, float]] = []
    for idx in range(n - 1):
        gaps.append((lons[idx + 1] - lons[idx], lons[idx + 1], lons[idx]))
    gaps.append(((lons[0] + 360.0) - lons[-1], lons[0], lons[-1]))

    largest_gap, west, east = max(gaps, key=lambda item: item[0])
    if (360.0 - largest_gap) > 180.0:
        center_lat = float(h3.cell_to_latlng(shard_id)[0])
        south = -90.0 if center_lat < 0.0 else min(lats)
        north = 90.0 if center_lat > 0.0 else max(lats)
        return GeoSpan(west=-180.0, south=south, east=180.0, north=north)

    return GeoSpan(west=west, south=min(lats), east=east, north=max(lats))


def preset_covering_shard_ids(
    preset: AoiPresetSpec,
    shard_resolution: int = 1,
) -> tuple[str, ...]:
    """Resolves sorted H3 shard IDs intersecting an AOI preset (including sub-shard boxes)."""
    cells: set[str] = set()
    poly = geojson_or_bbox_to_h3_poly(preset.bbox, preset.geojson_polygon)
    cells.update(str(c) for c in h3.polygon_to_cells(poly, shard_resolution))

    # Sub-shard bboxes (e.g. 4 deg boxes at Res-1) may contain zero Res-1 centroids; sample grid.
    bbox = preset.bbox
    steps = 5
    for i in range(steps):
        lat = bbox.south + (bbox.north - bbox.south) * (i / (steps - 1))
        for j in range(steps):
            lon = bbox.west + (bbox.east - bbox.west) * (j / (steps - 1))
            cells.add(str(h3.latlng_to_cell(lat, lon, shard_resolution)))
    return tuple(sorted(cells))


def shards_from_aoi_presets(
    presets: Sequence[AoiPresetSpec],
    shard_resolution: int = 1,
) -> tuple[SpatialShardSpec, ...]:
    """Derives unique SpatialShardSpec entries from configured AOI query presets."""
    seen_ids: set[str] = set()
    specs: list[SpatialShardSpec] = []
    for preset in presets:
        for shard_id in preset_covering_shard_ids(preset, shard_resolution=shard_resolution):
            if shard_id in seen_ids:
                continue
            seen_ids.add(shard_id)
            center_lat, center_lon = h3.cell_to_latlng(shard_id)
            neighbors = tuple(sorted(n for n in shard_halo_ids(shard_id, k=1) if n != shard_id))
            specs.append(
                SpatialShardSpec(
                    shard_id=shard_id,
                    shard_resolution=shard_resolution,
                    center_lat=float(center_lat),
                    center_lon=float(center_lon),
                    span=boundary_geo_span_from_h3(shard_id),
                    neighbor_shard_ids=neighbors,
                    intersecting_tile_ids=(),
                    is_land_bearing=True,
                    is_polar_ice=abs(float(center_lat)) >= 70.0,
                )
            )
    return tuple(specs)
