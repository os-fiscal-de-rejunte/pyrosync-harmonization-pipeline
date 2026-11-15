"""Space-time partition planner respecting NASA API geometric and temporal caps."""

from __future__ import annotations

import calendar
import hashlib
import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import pyproj

from pyrosync.application.dto.partition_plan import ExecutionPlan, PartitionWorkUnit
from pyrosync.domain.models.entities import SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, DateWindow, SpatialTile
from pyrosync.domain.ports.decoders import SpatialTileResolverPort

_GEOD = pyproj.Geod(ellps="WGS84")
_MERRA2_LAT_STEP = 0.5
_MERRA2_LON_STEP = 0.625
MAX_FIRMS_DAYS = 5


def format_modis_julian_date(target_date: date) -> str:
    """Formats a calendar date as ORNL MODIS Julian string A{YYYY}{DDD}."""
    return f"A{target_date.year}{target_date.timetuple().tm_yday:03d}"


def iter_month_windows(start_date: date, end_date: date) -> list[tuple[int, int, DateWindow]]:
    """Splits an inclusive date range along calendar month boundaries."""
    windows: list[tuple[int, int, DateWindow]] = []
    cursor = date(start_date.year, start_date.month, 1)
    while cursor <= end_date:
        _, last_dom = calendar.monthrange(cursor.year, cursor.month)
        month_start = max(start_date, cursor)
        month_end = min(end_date, date(cursor.year, cursor.month, last_dom))
        if month_start <= month_end:
            windows.append((cursor.year, cursor.month, DateWindow(month_start, month_end)))
        next_month = 1 if cursor.month == 12 else cursor.month + 1
        next_year = cursor.year + 1 if cursor.month == 12 else cursor.year
        cursor = date(next_year, next_month, 1)
    return windows


def chunk_date_window(window: DateWindow, max_days: int) -> list[DateWindow]:
    """Splits an inclusive DateWindow into contiguous chunks of at most max_days."""
    chunks: list[DateWindow] = []
    cursor = window.start
    while cursor <= window.end:
        chunk_end = min(window.end, cursor + timedelta(days=max_days - 1))
        chunks.append(DateWindow(cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


_chunk_date_window = chunk_date_window


def _clamp_span_interval(
    lo: float,
    hi: float,
    abs_min: float,
    abs_max: float,
    target_min_span: float,
) -> tuple[float, float]:
    if (hi - lo) >= target_min_span:
        return lo, hi
    mid = 0.5 * (lo + hi)
    half = 0.5 * target_min_span
    new_lo, new_hi = mid - half, mid + half
    if new_lo < abs_min:
        new_lo = abs_min
        new_hi = min(abs_max, abs_min + target_min_span)
    if new_hi > abs_max:
        new_hi = abs_max
        new_lo = max(abs_min, abs_max - target_min_span)
    return new_lo, new_hi


def _slice_power_axis(
    lo: float,
    hi: float,
    abs_min: float,
    abs_max: float,
    max_span: float = 4.0,
    min_span: float = 2.05,
) -> list[tuple[float, float]]:
    if (hi - lo) <= max_span:
        return [_clamp_span_interval(lo, hi, abs_min, abs_max, min_span)]

    segments: list[tuple[float, float]] = []
    cursor = lo
    while cursor < hi - 1e-9:
        seg_hi = min(hi, cursor + max_span)
        seg_lo = cursor
        if (seg_hi - seg_lo) < 2.0:
            seg_lo = max(abs_min, seg_hi - min_span)
            seg_hi = min(abs_max, seg_lo + min_span)
        segments.append((round(seg_lo, 6), round(seg_hi, 6)))
        if seg_hi >= hi - 1e-9:
            break
        cursor = seg_hi
    return segments


def _snap_merra2_points(bbox: BoundingBox) -> list[tuple[float, float]]:
    lat_start = math.ceil(bbox.south / _MERRA2_LAT_STEP) * _MERRA2_LAT_STEP
    lon_start = math.ceil(bbox.west / _MERRA2_LON_STEP) * _MERRA2_LON_STEP
    lats: list[float] = []
    lat = lat_start
    while lat <= bbox.north + 1e-9:
        lats.append(round(max(-90.0, min(90.0, lat)), 4))
        lat += _MERRA2_LAT_STEP
    lons: list[float] = []
    lon = lon_start
    while lon <= bbox.east + 1e-9:
        lons.append(round(max(-180.0, min(180.0, lon)), 4))
        lon += _MERRA2_LON_STEP
    if not lats or not lons:
        c_lat, c_lon = bbox.center
        return [(round(c_lat, 4), round(c_lon, 4))]
    return [(la, lo) for la in lats for lo in lons]


def _plan_power_tiles(
    shard_id: str,
    bbox: BoundingBox,
    *,
    point_fallback: bool,
) -> list[SpatialTile]:
    is_sub_min = bbox.width_deg < 2.0 or bbox.height_deg < 2.0
    if point_fallback and is_sub_min:
        tiles: list[SpatialTile] = []
        for idx, (pt_lat, pt_lon) in enumerate(_snap_merra2_points(bbox)):
            eps = 0.01
            pt_box = BoundingBox(
                west=max(-180.0, pt_lon - eps),
                south=max(-90.0, pt_lat - eps),
                east=min(180.0, pt_lon + eps),
                north=min(90.0, pt_lat + eps),
            )
            tiles.append(
                SpatialTile(
                    tile_id=f"{shard_id}_point_{idx:03d}",
                    bbox=pt_box,
                    center_lat=pt_lat,
                    center_lon=pt_lon,
                )
            )
        return tiles

    lon_spans = _slice_power_axis(bbox.west, bbox.east, -180.0, 180.0)
    lat_spans = _slice_power_axis(bbox.south, bbox.north, -90.0, 90.0)
    result: list[SpatialTile] = []
    for row_idx, (south, north) in enumerate(lat_spans):
        for col_idx, (west, east) in enumerate(lon_spans):
            sub_box = BoundingBox(west=west, south=south, east=east, north=north)
            c_lat, c_lon = sub_box.center
            result.append(
                SpatialTile(
                    tile_id=f"{shard_id}_pwr_r{row_idx:02d}_c{col_idx:02d}",
                    bbox=sub_box,
                    center_lat=c_lat,
                    center_lon=c_lon,
                )
            )
    return result


def _plan_ornl_tiles(
    shard_id: str,
    bbox: BoundingBox,
    *,
    max_spacing_km: float = 170.0,
) -> list[SpatialTile]:
    mid_lon = 0.5 * (bbox.west + bbox.east)
    _, _, ns_meters = _GEOD.inv(mid_lon, bbox.south, mid_lon, bbox.north)
    _, _, ew_south_m = _GEOD.inv(bbox.west, bbox.south, bbox.east, bbox.south)
    _, _, ew_north_m = _GEOD.inv(bbox.west, bbox.north, bbox.east, bbox.north)
    eq_lat = 0.0 if bbox.south <= 0.0 <= bbox.north else bbox.south
    _, _, ew_eq_m = _GEOD.inv(bbox.west, eq_lat, bbox.east, eq_lat)
    max_ew_km = max(ew_south_m, ew_north_m, ew_eq_m) / 1000.0
    ns_km = ns_meters / 1000.0

    nx = max(1, math.ceil(max_ew_km / max_spacing_km))
    ny = max(1, math.ceil(ns_km / max_spacing_km))
    d_lon = bbox.width_deg / nx
    d_lat = bbox.height_deg / ny

    tiles: list[SpatialTile] = []
    for row_idx in range(ny):
        south = bbox.south + row_idx * d_lat
        north = bbox.north if row_idx == ny - 1 else bbox.south + (row_idx + 1) * d_lat
        for col_idx in range(nx):
            west = bbox.west + col_idx * d_lon
            east = bbox.east if col_idx == nx - 1 else bbox.west + (col_idx + 1) * d_lon
            sub_box = BoundingBox(west=west, south=south, east=east, north=north)
            c_lat, c_lon = sub_box.center
            tiles.append(
                SpatialTile(
                    tile_id=f"{shard_id}_ornl_r{row_idx:02d}_c{col_idx:02d}",
                    bbox=sub_box,
                    center_lat=round(c_lat, 5),
                    center_lon=round(c_lon, 5),
                )
            )
    return tiles


def _build_unit_key(
    source_api: SourceAPI,
    shard_id: str,
    product: str,
    tier: ProcessingTier,
    window: DateWindow,
    tile: SpatialTile | None,
    *,
    is_finalized_sp: bool = False,
) -> str:
    tile_id = tile.tile_id if tile is not None else "full"
    phase = "final" if is_finalized_sp else "interim"
    raw = (
        f"{source_api.value}|{shard_id}|{product}|{tier.value}|"
        f"{window.start.isoformat()}|{window.end.isoformat()}|{tile_id}|{phase}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def split_tier(window: DateWindow, sp_cutoff: date) -> list[tuple[ProcessingTier, DateWindow]]:
    """Splits a DateWindow cleanly across the SP-finalized cutoff date into SP and NRT."""
    if window.end <= sp_cutoff:
        return [(ProcessingTier.SP, window)]
    if window.start > sp_cutoff:
        return [(ProcessingTier.NRT, window)]
    return [
        (ProcessingTier.SP, DateWindow(window.start, sp_cutoff)),
        (ProcessingTier.NRT, DateWindow(sp_cutoff + timedelta(days=1), window.end)),
    ]


_split_tier = split_tier


class PartitionPlanner:
    """Decomposes Medallion date requests into API-compliant space-time work units."""

    def __init__(
        self,
        tile_resolver: SpatialTileResolverPort,
        *,
        merra2_lag_days: int = 3,
        power_point_fallback: bool = False,
        ornl_max_spacing_km: float = 170.0,
        cmr_mask_mode: Literal["gridded_1km", "swath_375m"] = "gridded_1km",
        appeears_products: tuple[str, ...] = ("MCD12Q1.061", "MOD13Q1.061", "MOD44B.061"),
    ) -> None:
        self._tile_resolver = tile_resolver
        self._merra2_lag_days = merra2_lag_days
        self._power_point_fallback = power_point_fallback
        self._ornl_max_spacing_km = ornl_max_spacing_km
        self._cmr_mask_mode = cmr_mask_mode
        self._appeears_products = appeears_products

    def build_plan(
        self,
        shards: Sequence[SpatialShardSpec],
        sensors: Sequence[SensorSpec],
        start_date: date,
        end_date: date,
        sp_cutoffs_by_family: dict[SensorFamily, date],
        *,
        source_apis: Sequence[SourceAPI] | None = None,
        include_static: bool = True,
        today: date | None = None,
    ) -> ExecutionPlan:
        """Builds an ExecutionPlan covering enabled NASA APIs for the requested range."""
        enabled_apis = set(source_apis) if source_apis else set(SourceAPI)
        ref_today = today or datetime.now(UTC).date()
        power_max_date = min(end_date, ref_today - timedelta(days=self._merra2_lag_days))
        units: list[PartitionWorkUnit] = []
        month_windows = iter_month_windows(start_date, end_date)

        for shard in shards:
            if SourceAPI.FIRMS in enabled_apis:
                units.extend(
                    self._plan_firms_units(shard, sensors, month_windows, sp_cutoffs_by_family)
                )
            if SourceAPI.POWER in enabled_apis and start_date <= power_max_date:
                power_months = iter_month_windows(start_date, power_max_date)
                units.extend(self._plan_power_units(shard, power_months))
            if SourceAPI.ORNL_MODIS in enabled_apis:
                units.extend(
                    self._plan_ornl_units(shard, sensors, month_windows, sp_cutoffs_by_family)
                )
            if SourceAPI.CMR_LPDAAC in enabled_apis:
                units.extend(
                    self._plan_cmr_units(shard, sensors, month_windows, sp_cutoffs_by_family)
                )
            if SourceAPI.APPEEARS in enabled_apis and include_static:
                units.extend(self._plan_appeears_units(shard, start_date, end_date))

        return ExecutionPlan(
            units=tuple(units),
            sp_cutoffs_by_family=dict(sp_cutoffs_by_family),
            effective_cutoff_date=end_date,
        )

    def _plan_firms_units(
        self,
        shard: SpatialShardSpec,
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: dict[SensorFamily, date],
    ) -> list[PartitionWorkUnit]:
        units: list[PartitionWorkUnit] = []
        seen_specs: set[tuple[SensorFamily, str, str]] = set()

        for sensor in sensors:
            sp_cutoff = sp_cutoffs_by_family.get(sensor.sensor_family, date(1970, 1, 1))
            dedup_key = (sensor.sensor_family, sensor.firms_sp_source, sensor.firms_nrt_source)
            if dedup_key in seen_specs:
                continue
            seen_specs.add(dedup_key)

            for year, month, m_win in month_windows:
                month_finalized = m_win.end <= sp_cutoff
                part_key = f"shard_id={shard.shard_id}/year={year}/month={month}"
                for tier, tier_win in _split_tier(m_win, sp_cutoff):
                    product = (
                        sensor.firms_sp_source
                        if tier == ProcessingTier.SP
                        else sensor.firms_nrt_source
                    )
                    for chunk in _chunk_date_window(tier_win, MAX_FIRMS_DAYS):
                        is_fin = month_finalized and tier == ProcessingTier.SP
                        units.append(
                            PartitionWorkUnit(
                                unit_key=_build_unit_key(
                                    SourceAPI.FIRMS,
                                    shard.shard_id,
                                    product,
                                    tier,
                                    chunk,
                                    None,
                                    is_finalized_sp=is_fin,
                                ),
                                source_api=SourceAPI.FIRMS,
                                shard_id=shard.shard_id,
                                product=product,
                                tier=tier,
                                window=chunk,
                                tile=None,
                                partition_key=part_key,
                                target_dataset="bronze_firms_hotspots",
                                partition_tuple=(shard.shard_id, year, month),
                                is_finalized_sp=is_fin,
                            )
                        )
        return units

    def _plan_power_units(
        self,
        shard: SpatialShardSpec,
        month_windows: Sequence[tuple[int, int, DateWindow]],
    ) -> list[PartitionWorkUnit]:
        tiles: list[SpatialTile] = []
        for sub_box in shard.span.split_antimeridian():
            tiles.extend(
                _plan_power_tiles(
                    shard.shard_id, sub_box, point_fallback=self._power_point_fallback
                )
            )
        units: list[PartitionWorkUnit] = []
        for year, month, m_win in month_windows:
            part_key = f"shard_id={shard.shard_id}/year={year}/month={month}"
            for tile in tiles:
                units.append(
                    PartitionWorkUnit(
                        unit_key=_build_unit_key(
                            SourceAPI.POWER,
                            shard.shard_id,
                            "POWER_MERRA2",
                            ProcessingTier.REANALYSIS,
                            m_win,
                            tile,
                        ),
                        source_api=SourceAPI.POWER,
                        shard_id=shard.shard_id,
                        product="POWER_MERRA2",
                        tier=ProcessingTier.REANALYSIS,
                        window=m_win,
                        tile=tile,
                        partition_key=part_key,
                        target_dataset="bronze_power_daily",
                        partition_tuple=(shard.shard_id, year, month),
                        is_finalized_sp=False,
                    )
                )
        return units

    def _plan_ornl_units(
        self,
        shard: SpatialShardSpec,
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: dict[SensorFamily, date],
    ) -> list[PartitionWorkUnit]:
        ornl_products = sorted({s.ornl_product for s in sensors if s.ornl_product is not None})
        if not ornl_products:
            return []
        tiles = _plan_ornl_tiles(
            shard.shard_id, shard.primary_bbox, max_spacing_km=self._ornl_max_spacing_km
        )
        modis_cutoff = sp_cutoffs_by_family.get(SensorFamily.MODIS, date(1970, 1, 1))
        units: list[PartitionWorkUnit] = []
        for year, month, m_win in month_windows:
            part_key = f"shard_id={shard.shard_id}/year={year}/month={month}"
            month_finalized = m_win.end <= modis_cutoff
            for product in ornl_products:
                for tile in tiles:
                    units.append(
                        PartitionWorkUnit(
                            unit_key=_build_unit_key(
                                SourceAPI.ORNL_MODIS,
                                shard.shard_id,
                                product,
                                ProcessingTier.SP,
                                m_win,
                                tile,
                                is_finalized_sp=month_finalized,
                            ),
                            source_api=SourceAPI.ORNL_MODIS,
                            shard_id=shard.shard_id,
                            product=product,
                            tier=ProcessingTier.SP,
                            window=m_win,
                            tile=tile,
                            partition_key=part_key,
                            target_dataset="bronze_ornl_modis_subsets",
                            partition_tuple=(shard.shard_id, year, month),
                            is_finalized_sp=month_finalized,
                        )
                    )
        return units

    def _plan_cmr_units(
        self,
        shard: SpatialShardSpec,
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: dict[SensorFamily, date],
    ) -> list[PartitionWorkUnit]:
        if self._cmr_mask_mode == "swath_375m":
            products = sorted(
                {s.cmr_swath_short_name for s in sensors if s.cmr_swath_short_name is not None}
            )
            tiles: list[SpatialTile | None] = [None]
        else:
            products = sorted(
                {s.cmr_gridded_short_name for s in sensors if s.cmr_gridded_short_name is not None}
            )
            c_lat, c_lon = shard.center_lat, shard.center_lon
            sin_ids = self._tile_resolver.resolve_sinusoidal_tiles(shard)
            tiles = (
                [
                    SpatialTile(
                        tile_id=tid,
                        bbox=shard.primary_bbox,
                        center_lat=c_lat,
                        center_lon=c_lon,
                    )
                    for tid in sin_ids
                ]
                if sin_ids
                else [None]
            )

        if not products:
            return []

        viirs_cutoff = sp_cutoffs_by_family.get(SensorFamily.VIIRS, date(1970, 1, 1))
        units: list[PartitionWorkUnit] = []
        for year, month, m_win in month_windows:
            part_key = f"shard_id={shard.shard_id}/year={year}/month={month}"
            month_finalized = m_win.end <= viirs_cutoff
            for product in products:
                for tile in tiles:
                    units.append(
                        PartitionWorkUnit(
                            unit_key=_build_unit_key(
                                SourceAPI.CMR_LPDAAC,
                                shard.shard_id,
                                product,
                                ProcessingTier.SP,
                                m_win,
                                tile,
                                is_finalized_sp=month_finalized,
                            ),
                            source_api=SourceAPI.CMR_LPDAAC,
                            shard_id=shard.shard_id,
                            product=product,
                            tier=ProcessingTier.SP,
                            window=m_win,
                            tile=tile,
                            partition_key=part_key,
                            target_dataset="bronze_cmr_viirs_granules",
                            partition_tuple=(shard.shard_id, year, month),
                            is_finalized_sp=month_finalized,
                        )
                    )
        return units

    def _plan_appeears_units(
        self,
        shard: SpatialShardSpec,
        start_date: date,
        end_date: date,
    ) -> list[PartitionWorkUnit]:
        units: list[PartitionWorkUnit] = [
            PartitionWorkUnit(
                unit_key=_build_unit_key(
                    SourceAPI.APPEEARS,
                    shard.shard_id,
                    "NASADEM_HGT.001",
                    ProcessingTier.STATIC,
                    DateWindow(date(2000, 2, 11), date(2000, 2, 20)),
                    None,
                    is_finalized_sp=True,
                ),
                source_api=SourceAPI.APPEEARS,
                shard_id=shard.shard_id,
                product="NASADEM_HGT.001",
                tier=ProcessingTier.STATIC,
                window=DateWindow(date(2000, 2, 11), date(2000, 2, 20)),
                tile=None,
                partition_key=f"shard_id={shard.shard_id}/year=2000",
                target_dataset="bronze_appeears_rasters",
                partition_tuple=(shard.shard_id, 2000),
                is_finalized_sp=True,
            )
        ]

        for year in range(start_date.year, end_date.year + 1):
            part_key = f"shard_id={shard.shard_id}/year={year}"
            for product in self._appeears_products:
                base_id = product.upper().split(".", 1)[0]
                if base_id == "MCD12Q1":
                    win = DateWindow(date(year, 1, 1), date(year, 1, 1))
                elif base_id == "MOD44B":
                    win = DateWindow(date(year, 1, 1), date(year, 12, 31))
                else:
                    win = DateWindow(
                        max(start_date, date(year, 1, 1)),
                        min(end_date, date(year, 12, 31)),
                    )
                units.append(
                    PartitionWorkUnit(
                        unit_key=_build_unit_key(
                            SourceAPI.APPEEARS,
                            shard.shard_id,
                            product,
                            ProcessingTier.STATIC,
                            win,
                            None,
                        ),
                        source_api=SourceAPI.APPEEARS,
                        shard_id=shard.shard_id,
                        product=product,
                        tier=ProcessingTier.STATIC,
                        window=win,
                        tile=None,
                        partition_key=part_key,
                        target_dataset="bronze_appeears_rasters",
                        partition_tuple=(shard.shard_id, year),
                        is_finalized_sp=False,
                    )
                )
        return units
