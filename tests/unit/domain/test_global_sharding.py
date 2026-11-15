"""Unit tests for global H3 sharding value objects, entities, and policies."""

from __future__ import annotations

from datetime import date

import h3
import polars as pl
import pytest

from pyrosync.domain.models.entities import GlobalWorkUnit, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, DateWindow, GeoSpan, ShardScope
from pyrosync.domain.policies.global_sharding import (
    boundary_geo_span_from_h3,
    resolve_shard_id_expr,
    shard_halo_ids,
    shard_owner_for_cell,
)


def test_geospan_split_antimeridian_and_polar_ring() -> None:
    wrapping = GeoSpan(west=176.0, south=-20.0, east=-176.0, north=-14.0)
    assert wrapping.is_antimeridian_wrapping is True
    assert wrapping.is_full_longitude_ring is False
    assert wrapping.width_deg == pytest.approx(8.0)
    assert wrapping.contains_point(-17.0, 179.0) is True
    assert wrapping.contains_point(-17.0, -179.0) is True
    assert wrapping.contains_point(-17.0, 0.0) is False

    boxes = wrapping.split_antimeridian()
    assert boxes == (
        BoundingBox(west=176.0, south=-20.0, east=180.0, north=-14.0),
        BoundingBox(west=-180.0, south=-20.0, east=-176.0, north=-14.0),
    )

    polar = GeoSpan(west=-180.0, south=82.5, east=180.0, north=90.0)
    assert polar.is_full_longitude_ring is True
    assert polar.is_antimeridian_wrapping is False
    assert polar.width_deg == pytest.approx(360.0)
    assert polar.split_antimeridian() == (
        BoundingBox(west=-180.0, south=82.5, east=180.0, north=90.0),
    )

    normal = GeoSpan(west=-50.0, south=-15.0, east=-45.0, north=-10.0)
    assert normal.split_antimeridian() == (
        BoundingBox(west=-50.0, south=-15.0, east=-45.0, north=-10.0),
    )


def test_geospan_validation_rejects_degenerate_bounds() -> None:
    with pytest.raises(ValueError, match="west == east"):
        GeoSpan(west=10.0, south=0.0, east=10.0, north=5.0)
    with pytest.raises(ValueError, match="latitude"):
        GeoSpan(west=-10.0, south=5.0, east=10.0, north=5.0)
    with pytest.raises(ValueError, match="longitude"):
        GeoSpan(west=-181.0, south=0.0, east=10.0, north=5.0)


def test_shard_scope_and_entities_validation() -> None:
    scope = ShardScope(shard_id="81813ffffffffff", year=2025, month=9)
    assert scope.shard_id == "81813ffffffffff"

    with pytest.raises(ValueError, match="shard_id"):
        ShardScope(shard_id="", year=2025, month=9)
    with pytest.raises(ValueError, match="month"):
        ShardScope(shard_id="81813ffffffffff", year=2025, month=13)

    spec = SpatialShardSpec(
        shard_id="81813ffffffffff",
        shard_resolution=1,
        center_lat=-10.0,
        center_lon=-45.0,
        span=GeoSpan(west=-50.0, south=-15.0, east=-40.0, north=-5.0),
        neighbor_shard_ids=("81813ffffffffff",),
        intersecting_tile_ids=("h13v10",),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    assert spec.is_land_bearing is True

    unit = GlobalWorkUnit(
        unit_id="firms-band0-20250915",
        source_api=SourceAPI.FIRMS,
        product="VIIRS_SNPP_SP",
        tier=ProcessingTier.SP,
        window=DateWindow(date(2025, 9, 15), date(2025, 9, 15)),
        tile_id=None,
        target_shards=("81813ffffffffff",),
    )
    assert unit.tile_id is None


def test_resolve_shard_id_expr_halo_and_owner() -> None:
    df = pl.DataFrame({"latitude": [-10.0, 39.1], "longitude": [-45.0, 122.3]})
    resolved = df.select(resolve_shard_id_expr("latitude", "longitude", shard_res=1).alias("shard"))
    shards = resolved["shard"].to_list()
    assert shards == [
        h3.latlng_to_cell(-10.0, -45.0, 1),
        h3.latlng_to_cell(39.1, 122.3, 1),
    ]

    res6_sk = h3.str_to_int(h3.latlng_to_cell(-10.0, -45.0, 6))
    assert shard_owner_for_cell(res6_sk, shard_res=1) == shards[0]

    hex_halo = shard_halo_ids(shards[0], k=1)
    assert shards[0] in hex_halo
    assert len(hex_halo) == 7

    # Pentagon cell at Res 1 has 5 neighbors -> halo length 6
    pent_halo = shard_halo_ids("81083ffffffffff", k=1)
    assert "81083ffffffffff" in pent_halo
    assert len(pent_halo) == 6


def test_boundary_geo_span_from_h3_handles_antimeridian_and_polar_caps() -> None:
    # North Pole cap cell
    north_pole_shard = h3.latlng_to_cell(90.0, 0.0, 1)
    north_span = boundary_geo_span_from_h3(north_pole_shard)
    assert north_span.west == -180.0
    assert north_span.east == 180.0
    assert north_span.north == 90.0
    assert north_span.is_full_longitude_ring is True

    # South Pole cap cell
    south_pole_shard = h3.latlng_to_cell(-90.0, 0.0, 1)
    south_span = boundary_geo_span_from_h3(south_pole_shard)
    assert south_span.west == -180.0
    assert south_span.east == 180.0
    assert south_span.south == -90.0
    assert south_span.is_full_longitude_ring is True

    # Antimeridian-crossing cell must wrap east < west cleanly with compact width (< 45 deg)
    anti_shard = "81047ffffffffff"
    anti_span = boundary_geo_span_from_h3(anti_shard)
    assert anti_span.is_antimeridian_wrapping is True
    assert anti_span.width_deg < 45.0
    assert len(anti_span.split_antimeridian()) == 2

    # Regular mid-latitude land shard
    mid_shard = h3.latlng_to_cell(-10.0, -45.0, 1)
    mid_span = boundary_geo_span_from_h3(mid_shard)
    assert mid_span.is_antimeridian_wrapping is False
    assert mid_span.width_deg < 30.0
