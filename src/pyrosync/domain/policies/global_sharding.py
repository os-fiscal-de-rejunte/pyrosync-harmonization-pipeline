"""Pure stateless H3 global sharding policies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import h3
import polars as pl
import polars_h3 as plh3

from pyrosync.domain.models.entities import AoiPresetSpec, SpatialShardSpec
from pyrosync.domain.models.value_objects import BoundingBox, GeoSpan
from pyrosync.domain.policies.spatial_poly import geojson_or_bbox_to_h3_poly

CONTINENTAL_BBOXES: dict[str, BoundingBox] = {
    "NA": BoundingBox(-180.0, 5.0, -12.0, 84.0),
    "SA": BoundingBox(-82.0, -56.0, -34.0, 13.0),
    "EU": BoundingBox(-25.0, 34.0, 45.0, 83.0),
    "AF": BoundingBox(-18.0, -36.0, 52.0, 38.0),
    "AS": BoundingBox(45.0, 5.0, 180.0, 83.0),
    "OC": BoundingBox(110.0, -48.0, 180.0, -5.0),
}

GLOBAL_LON_BANDS: dict[str, GeoSpan] = {
    "band_w180_w090": GeoSpan(west=-180.0, south=-90.0, east=-90.0, north=90.0),
    "band_w090_e000": GeoSpan(west=-90.0, south=-90.0, east=0.0, north=90.0),
    "band_e000_e090": GeoSpan(west=0.0, south=-90.0, east=90.0, north=90.0),
    "band_e090_e180": GeoSpan(west=90.0, south=-90.0, east=180.0, north=90.0),
}


def resolve_shard_id_expr(lat_col: str, lon_col: str, shard_res: int = 1) -> pl.Expr:
    """Vectorized Polars expression assigning each point to its H3 Res-1 shard ID."""
    lat_expr = pl.col(lat_col).cast(pl.Float64)
    lon_expr = (
        pl.when(pl.col(lon_col).cast(pl.Float64) >= 180.0)
        .then(-180.0)
        .otherwise(pl.col(lon_col).cast(pl.Float64))
    )
    return cast(pl.Expr, plh3.latlng_to_cell(lat_expr, lon_expr, shard_res, return_dtype=pl.Utf8))


def is_valid_h3_shard(shard_id: str) -> bool:
    """Returns True when shard_id is a valid H3 cell index rather than a legacy label."""
    return bool(h3.is_valid_cell(shard_id))


def shard_halo_ids(shard_id: str, k: int = 1) -> tuple[str, ...]:
    """Returns k-ring halo shard IDs including the center shard (pentagon-safe)."""
    if not h3.is_valid_cell(shard_id):
        return (shard_id,)
    return tuple(str(cell) for cell in h3.grid_disk(shard_id, k))


def shard_owner_for_cell(cell_sk: int, shard_res: int = 1) -> str:
    """Resolves the canonical parent shard ID string owning an H3 cell surrogate key."""
    cell_hex = h3.int_to_str(cell_sk)
    return str(h3.cell_to_parent(cell_hex, shard_res))


def shard_owner_expr(
    cell_sk_col: str = "h3_cell_sk",
    *,
    shard_res: int = 1,
    fallback_col: str | None = None,
) -> pl.Expr:
    """Vectorized Polars expression resolving canonical Res-1 H3 parent shard IDs."""
    valid_sk = (
        pl.when(pl.col(cell_sk_col).is_not_null() & (pl.col(cell_sk_col) != 0))
        .then(pl.col(cell_sk_col).cast(pl.UInt64))
        .otherwise(None)
    )
    owner = cast(pl.Expr, plh3.cell_to_parent(plh3.int_to_str(valid_sk), shard_res)).cast(pl.Utf8)
    if fallback_col is not None:
        return pl.coalesce([owner, pl.col(fallback_col).cast(pl.Utf8)])
    return owner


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


def dem_degree_buckets_for_shards(
    shards: Sequence[SpatialShardSpec],
    *,
    batch_size: int = 36,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Deduplicates 1x1 deg DEM tiles across shards and groups into compact tile_id batches."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    coord_shards: dict[tuple[int, int], set[str]] = {}
    for shard in shards:
        for box in shard.span.split_antimeridian():
            lat_lo = max(-85, math.floor(box.south))
            lat_hi = min(84, math.ceil(box.north) - 1)
            lon_lo = max(-180, math.floor(box.west))
            lon_hi = min(179, math.ceil(box.east) - 1)
            for s_lat in range(lat_lo, lat_hi + 1):
                for w_lon in range(lon_lo, lon_hi + 1):
                    norm_lon = ((w_lon + 180) % 360) - 180
                    coord_shards.setdefault((s_lat, norm_lon), set()).add(shard.shard_id)
    sorted_coords = sorted(coord_shards)
    batches: list[tuple[str, tuple[str, ...]]] = []
    for idx in range(0, len(sorted_coords), batch_size):
        chunk = sorted_coords[idx : idx + batch_size]
        tile_spec = ";".join(f"{lat},{lon}" for lat, lon in chunk)
        covered_shards = tuple(sorted({sid for coord in chunk for sid in coord_shards[coord]}))
        batches.append((tile_spec, covered_shards))
    return tuple(batches)
