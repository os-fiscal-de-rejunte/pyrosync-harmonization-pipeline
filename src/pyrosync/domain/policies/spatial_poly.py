"""Geospatial polygon conversions enforcing GeoJSON (lon, lat) -> H3 v4 (lat, lon)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import h3

from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.value_objects import BoundingBox


def geojson_or_bbox_to_h3_poly(
    bbox: BoundingBox,
    geojson_polygon: dict[str, Any] | None = None,
) -> h3.LatLngPoly:
    """Transposes GeoJSON (lon, lat) polygon or bbox bounds into H3 v4 (lat, lon) LatLngPoly."""
    if geojson_polygon is not None:
        rings: Sequence[Sequence[Sequence[float]]] = geojson_polygon["coordinates"]
        outer_lat_lng = [(float(lat), float(lon)) for lon, lat in rings[0]]
        holes_lat_lng = [[(float(lat), float(lon)) for lon, lat in hole] for hole in rings[1:]]
        return h3.LatLngPoly(outer_lat_lng, *holes_lat_lng)

    bbox_lat_lng = [
        (bbox.south, bbox.west),
        (bbox.south, bbox.east),
        (bbox.north, bbox.east),
        (bbox.north, bbox.west),
    ]
    return h3.LatLngPoly(bbox_lat_lng)


def shard_to_h3_poly(shard: SpatialShardSpec) -> h3.LatLngPoly:
    """Converts a SpatialShardSpec H3 cell into its exact H3 v4 (lat, lon) boundary polygon."""
    return h3.LatLngPoly(h3.cell_to_boundary(shard.shard_id))
