"""Unit tests for PartitionPlanner space-time API partitioning and constraints."""

from __future__ import annotations

from datetime import date, timedelta

import pyproj

from pyrosync.application.coordination.partition_planner import (
    PartitionPlanner,
    format_modis_julian_date,
    iter_month_windows,
)
from pyrosync.domain.models.entities import SensorEpoch, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import GeoSpan
from pyrosync.domain.ports.decoders import SpatialTileResolverPort


class _StubTileResolver(SpatialTileResolverPort):
    def __init__(self, tiles: tuple[str, ...] = ("h12v10", "h13v10")) -> None:
        self._tiles = tiles
        self.calls: list[str] = []

    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        self.calls.append(shard.shard_id)
        return self._tiles


def _make_shards() -> tuple[SpatialShardSpec, SpatialShardSpec]:
    wide = SpatialShardSpec(
        shard_id="81817ffffffffff",
        shard_resolution=1,
        center_lat=-13.0,
        center_lon=-45.75,
        span=GeoSpan(west=-50.0, south=-16.0, east=-41.5, north=-10.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=(),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    tiny = SpatialShardSpec(
        shard_id="81813ffffffffff",
        shard_resolution=1,
        center_lat=-15.15,
        center_lon=-47.1,
        span=GeoSpan(west=-47.4, south=-15.4, east=-46.8, north=-14.9),
        neighbor_shard_ids=(),
        intersecting_tile_ids=(),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    return wide, tiny


def _make_sensors() -> list[SensorSpec]:
    epoch = (SensorEpoch("13:30", False, date(2000, 1, 1)),)
    return [
        SensorSpec(
            sensor_code="MODIS_TERRA",
            sensor_family=SensorFamily.MODIS,
            instrument="MODIS",
            satellite="Terra",
            firms_sp_source="MODIS_SP",
            firms_nrt_source="MODIS_NRT",
            nadir_res_m=1000,
            nadir_area_km2=1.0,
            orbital_altitude_km=705.0,
            mir_band_name="Band21",
            tir_band_name="Band31",
            epochs=epoch,
            ornl_product="MOD14A1",
        ),
        SensorSpec(
            sensor_code="MODIS_AQUA",
            sensor_family=SensorFamily.MODIS,
            instrument="MODIS",
            satellite="Aqua",
            firms_sp_source="MODIS_SP",
            firms_nrt_source="MODIS_NRT",
            nadir_res_m=1000,
            nadir_area_km2=1.0,
            orbital_altitude_km=705.0,
            mir_band_name="Band21",
            tir_band_name="Band31",
            epochs=epoch,
            ornl_product="MYD14A1",
        ),
        SensorSpec(
            sensor_code="VIIRS_NOAA20",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="NOAA-20",
            firms_sp_source="VIIRS_NOAA20_SP",
            firms_nrt_source="VIIRS_NOAA20_NRT",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=epoch,
            cmr_gridded_short_name="VNP14A1",
            cmr_swath_short_name="VJ114IMG",
        ),
    ]


def test_format_modis_julian_date_and_month_windows() -> None:
    assert format_modis_julian_date(date(2024, 1, 1)) == "A2024001"
    assert format_modis_julian_date(date(2024, 12, 31)) == "A2024366"
    assert format_modis_julian_date(date(2025, 12, 31)) == "A2025365"

    months = iter_month_windows(date(2024, 12, 28), date(2025, 1, 4))
    assert [(y, m, w.start, w.end) for y, m, w in months] == [
        (2024, 12, date(2024, 12, 28), date(2024, 12, 31)),
        (2025, 1, date(2025, 1, 1), date(2025, 1, 4)),
    ]


def test_firms_planner_deduplicates_modis_chunks_5d_and_splits_sp_nrt() -> None:
    wide, _ = _make_shards()
    planner = PartitionPlanner(_StubTileResolver())
    plan = planner.build_plan(
        shards=[wide],
        sensors=_make_sensors(),
        start_date=date(2025, 8, 25),
        end_date=date(2025, 9, 5),
        sp_cutoffs_by_family={
            SensorFamily.MODIS: date(2025, 8, 31),
            SensorFamily.VIIRS: date(2025, 9, 2),
        },
        source_apis=[SourceAPI.FIRMS],
    )

    modis_units = [u for u in plan.units if "MODIS" in u.product]
    viirs_units = [u for u in plan.units if "VIIRS" in u.product]

    # Terra & Aqua deduplicate into a single MODIS family request stream
    # Aug 25..31 SP = 7 days -> [5d, 2d]; Sep 1..5 NRT = 5 days -> [5d]
    assert len(modis_units) == 3
    assert all(u.window.days <= 5 for u in plan.units)
    assert [
        (u.tier, u.product, u.window.start, u.window.end, u.is_finalized_sp) for u in modis_units
    ] == [
        (ProcessingTier.SP, "MODIS_SP", date(2025, 8, 25), date(2025, 8, 29), True),
        (ProcessingTier.SP, "MODIS_SP", date(2025, 8, 30), date(2025, 8, 31), True),
        (ProcessingTier.NRT, "MODIS_NRT", date(2025, 9, 1), date(2025, 9, 5), False),
    ]

    # VIIRS Sep cutoff = Sep 2 -> Sep 1..5 splits into SP(1..2) & NRT(3..5), month not finalized
    assert [(u.tier, u.window.start, u.window.end, u.is_finalized_sp) for u in viirs_units] == [
        (ProcessingTier.SP, date(2025, 8, 25), date(2025, 8, 29), True),
        (ProcessingTier.SP, date(2025, 8, 30), date(2025, 8, 31), True),
        (ProcessingTier.SP, date(2025, 9, 1), date(2025, 9, 2), False),
        (ProcessingTier.NRT, date(2025, 9, 3), date(2025, 9, 5), False),
    ]


def test_power_planner_tiling_clamping_point_fallback_and_lag() -> None:
    wide, tiny = _make_shards()
    sensors = _make_sensors()

    planner_bbox = PartitionPlanner(_StubTileResolver(), merra2_lag_days=3)
    plan_wide = planner_bbox.build_plan(
        shards=[wide],
        sensors=sensors,
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 10),
        sp_cutoffs_by_family={},
        source_apis=[SourceAPI.POWER],
        today=date(2025, 9, 10),
    )
    assert len(plan_wide.units) >= 6  # 8.5 deg lon -> >=3 slices, 6 deg lat -> 2 slices
    for unit in plan_wide.units:
        assert unit.tile is not None
        assert 2.0 <= unit.tile.bbox.width_deg <= 4.0001
        assert 2.0 <= unit.tile.bbox.height_deg <= 4.0001
        assert unit.window.end == date(2025, 9, 7)

    # Sub-2deg region expands to >= 2.05 when fallback=False
    plan_tiny_expand = planner_bbox.build_plan(
        shards=[tiny],
        sensors=sensors,
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 5),
        sp_cutoffs_by_family={},
        source_apis=[SourceAPI.POWER],
        today=date(2025, 9, 20),
    )
    assert len(plan_tiny_expand.units) == 1
    tiny_tile = plan_tiny_expand.units[0].tile
    assert tiny_tile is not None
    assert tiny_tile.bbox.width_deg >= 2.04
    assert tiny_tile.bbox.height_deg >= 2.04

    # Sub-2deg region switches to snapped MERRA-2 point fallback when enabled
    planner_pt = PartitionPlanner(_StubTileResolver(), merra2_lag_days=3, power_point_fallback=True)
    plan_tiny_pt = planner_pt.build_plan(
        shards=[tiny],
        sensors=sensors,
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 5),
        sp_cutoffs_by_family={},
        source_apis=[SourceAPI.POWER],
        today=date(2025, 9, 20),
    )
    assert len(plan_tiny_pt.units) >= 1
    assert all(u.tile is not None and "_point_" in u.tile.tile_id for u in plan_tiny_pt.units)

    # Entire range newer than merra2_lag_days -> zero POWER units
    plan_future = planner_bbox.build_plan(
        shards=[wide],
        sensors=sensors,
        start_date=date(2025, 9, 9),
        end_date=date(2025, 9, 10),
        sp_cutoffs_by_family={},
        source_apis=[SourceAPI.POWER],
        today=date(2025, 9, 10),
    )
    assert plan_future.units == ()


def test_ornl_cmr_and_appeears_planning_contracts() -> None:
    wide, _ = _make_shards()
    sensors = _make_sensors()
    resolver = _StubTileResolver(tiles=("h12v10", "h13v10"))
    planner = PartitionPlanner(resolver, ornl_max_spacing_km=170.0)

    plan = planner.build_plan(
        shards=[wide],
        sensors=sensors,
        start_date=date(2024, 12, 15),
        end_date=date(2025, 1, 10),
        sp_cutoffs_by_family={
            SensorFamily.MODIS: date(2024, 12, 31),
            SensorFamily.VIIRS: date(2024, 12, 31),
        },
        source_apis=[SourceAPI.ORNL_MODIS, SourceAPI.CMR_LPDAAC, SourceAPI.APPEEARS],
        include_static=True,
    )

    ornl_units = [u for u in plan.units if u.source_api == SourceAPI.ORNL_MODIS]
    cmr_units = [u for u in plan.units if u.source_api == SourceAPI.CMR_LPDAAC]
    app_units = [u for u in plan.units if u.source_api == SourceAPI.APPEEARS]

    geod = pyproj.Geod(ellps="WGS84")
    for u in ornl_units:
        assert u.tile is not None
        _, _, ew_m = geod.inv(
            u.tile.bbox.west, u.tile.center_lat, u.tile.bbox.east, u.tile.center_lat
        )
        _, _, ns_m = geod.inv(
            u.tile.center_lon, u.tile.bbox.south, u.tile.center_lon, u.tile.bbox.north
        )
        assert ew_m / 1000.0 <= 170.1
        assert ns_m / 1000.0 <= 170.1
    assert {u.product for u in ornl_units} == {"MOD14A1", "MYD14A1"}
    assert any(u.is_finalized_sp for u in ornl_units)
    assert any(not u.is_finalized_sp for u in ornl_units)

    assert resolver.calls == ["81817ffffffffff"]
    assert {u.tile.tile_id for u in cmr_units if u.tile is not None} == {"h12v10", "h13v10"}
    assert {u.product for u in cmr_units} == {"VNP14A1"}

    # NASADEM at year=2000 finalized + 3 products x 2 years (2024 & 2025)
    assert len(app_units) == 1 + 3 * 2
    nasadem = [u for u in app_units if u.product == "NASADEM_HGT.001"]
    assert len(nasadem) == 1
    assert nasadem[0].partition_tuple == ("81817ffffffffff", 2000)
    assert nasadem[0].is_finalized_sp is True

    # Swath mode uses cmr_swath_short_name and tile=None; include_static=False suppresses AppEEARS
    swath_planner = PartitionPlanner(resolver, cmr_mask_mode="swath_375m")
    swath_plan = swath_planner.build_plan(
        shards=[wide],
        sensors=sensors,
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 5),
        sp_cutoffs_by_family={SensorFamily.VIIRS: date(2025, 1, 10)},
        source_apis=[SourceAPI.CMR_LPDAAC, SourceAPI.APPEEARS],
        include_static=False,
    )
    assert all(u.source_api == SourceAPI.CMR_LPDAAC for u in swath_plan.units)
    assert [(u.product, u.tile, u.is_finalized_sp) for u in swath_plan.units] == [
        ("VJ114IMG", None, True)
    ]
    assert swath_plan.total_units == len(swath_plan.units)
    assert date(2025, 1, 10) - timedelta(days=9) == date(2025, 1, 1)
