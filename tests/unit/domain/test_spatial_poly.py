"""Unit tests for GeoJSON (lon, lat) -> H3 v4 (lat, lon) polygon transposition."""

from __future__ import annotations

import h3

from pyrosync.domain.models.entities import RegionSpec
from pyrosync.domain.models.value_objects import BoundingBox
from pyrosync.domain.policies.spatial_poly import _region_to_h3_poly


def test_region_to_h3_poly_transposes_geojson_lon_lat_and_holes(
    cerrado_region: RegionSpec,
    california_region: RegionSpec,
) -> None:
    poly = _region_to_h3_poly(cerrado_region)
    cells = h3.polygon_to_cells(poly, res=5)
    assert len(cells) > 0
    for cell in cells:
        lat, lon = h3.cell_to_latlng(cell)
        assert -12.1 <= lat <= -5.4
        assert -48.6 <= lon <= -42.4

    # Fallback when geojson_polygon is None uses bbox corners cleanly
    cal_poly = _region_to_h3_poly(california_region)
    cal_cells = h3.polygon_to_cells(cal_poly, res=5)
    assert len(cal_cells) > 0
    cal_lat, cal_lon = h3.cell_to_latlng(cal_cells[0])
    assert 35.9 <= cal_lat <= 40.6
    assert -122.1 <= cal_lon <= -117.9


def test_region_to_h3_poly_respects_interior_hole() -> None:
    region_with_hole = RegionSpec(
        region_id="test_hole",
        display_name="Test Hole",
        bbox=BoundingBox(west=-46.0, south=-10.0, east=-44.0, north=-8.0),
        h3_resolution=6,
        sub_h3_resolution=7,
        timezone_iana="America/Sao_Paulo",
        fire_season_months=(8, 9),
        geojson_polygon={
            "type": "Polygon",
            "coordinates": [
                [
                    [-46.0, -10.0],
                    [-44.0, -10.0],
                    [-44.0, -8.0],
                    [-46.0, -8.0],
                    [-46.0, -10.0],
                ],
                [
                    [-45.4, -9.4],
                    [-44.6, -9.4],
                    [-44.6, -8.6],
                    [-45.4, -8.6],
                    [-45.4, -9.4],
                ],
            ],
        },
    )
    poly_with_hole = _region_to_h3_poly(region_with_hole)
    cells = set(h3.polygon_to_cells(poly_with_hole, res=6))
    center_cell = h3.latlng_to_cell(-9.0, -45.0, 6)
    assert len(cells) > 0
    assert center_cell not in cells
