"""Geospatial polygon conversions enforcing GeoJSON (lon, lat) -> H3 v4 (lat, lon)."""

from __future__ import annotations

from collections.abc import Sequence

import h3

from pyrosync.domain.models.entities import RegionSpec


def _region_to_h3_poly(region: RegionSpec) -> h3.LatLngPoly:
    """Transposes GeoJSON (lon, lat) polygon or bbox bounds into H3 v4 (lat, lon) LatLngPoly."""
    if region.geojson_polygon is not None:
        rings: Sequence[Sequence[Sequence[float]]] = region.geojson_polygon["coordinates"]
        outer_lat_lng = [(float(lat), float(lon)) for lon, lat in rings[0]]
        holes_lat_lng = [[(float(lat), float(lon)) for lon, lat in hole] for hole in rings[1:]]
        return h3.LatLngPoly(outer_lat_lng, *holes_lat_lng)

    b = region.bbox
    bbox_lat_lng = [
        (b.south, b.west),
        (b.south, b.east),
        (b.north, b.east),
        (b.north, b.west),
    ]
    return h3.LatLngPoly(bbox_lat_lng)
