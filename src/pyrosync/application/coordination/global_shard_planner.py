"""Global batch shard planner deduplicating planetary API calls across H3 shards."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Literal

from pyrosync.application.coordination.partition_planner import (
    chunk_date_window,
    iter_month_windows,
    split_tier,
)
from pyrosync.application.dto.partition_plan import GlobalExecutionPlan
from pyrosync.domain.models.entities import GlobalWorkUnit, SensorSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, GeoSpan
from pyrosync.domain.policies.global_sharding import (
    CONTINENTAL_BBOXES,
    dem_degree_buckets_for_shards,
)
from pyrosync.domain.ports.sharding import ShardRegistryPort

GLOBAL_LON_BANDS: dict[str, GeoSpan] = {
    "band_w180_w090": GeoSpan(west=-180.0, south=-90.0, east=-90.0, north=90.0),
    "band_w090_e000": GeoSpan(west=-90.0, south=-90.0, east=0.0, north=90.0),
    "band_e000_e090": GeoSpan(west=0.0, south=-90.0, east=90.0, north=90.0),
    "band_e090_e180": GeoSpan(west=90.0, south=-90.0, east=180.0, north=90.0),
}


def _global_unit_id(
    source_api: SourceAPI,
    product: str,
    tier: ProcessingTier,
    window: DateWindow,
    tile_id: str | None,
    target_shards: tuple[str, ...],
) -> str:
    shard_sig = hashlib.sha256(",".join(target_shards).encode("utf-8")).hexdigest()[:12]
    raw = (
        f"{source_api.value}|{product}|{tier.value}|"
        f"{window.start.isoformat()}|{window.end.isoformat()}|{tile_id or 'all'}|{shard_sig}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class GlobalShardPlanner:
    """Plans deduplicated planetary batch work units mapped to target H3 shards."""

    def __init__(
        self,
        shard_registry: ShardRegistryPort,
        *,
        firms_band_days: int = 1,
        power_chunk_days: int = 10,
        merra2_lag_days: int = 3,
        cmr_mask_mode: Literal["gridded_1km", "swath_375m"] = "gridded_1km",
        static_24h_nrt: bool = False,
        land_source: Literal["mpc_cog", "cmr_sinusoidal", "appeears"] = "mpc_cog",
        mod44b_source: Literal["appeears_annual", "cmr_hdf4"] = "appeears_annual",
        dem_batch_size: int = 36,
        appeears_products: tuple[str, ...] = ("MCD12Q1.061", "MOD13Q1.061", "MOD44B.061"),
    ) -> None:
        if not 1 <= firms_band_days <= 5:
            raise ValueError(f"firms_band_days must be between 1 and 5, got {firms_band_days}")
        if power_chunk_days < 1:
            raise ValueError(f"power_chunk_days must be >= 1, got {power_chunk_days}")
        if dem_batch_size < 1:
            raise ValueError(f"dem_batch_size must be >= 1, got {dem_batch_size}")
        self._registry = shard_registry
        self._firms_band_days = firms_band_days
        self._power_chunk_days = power_chunk_days
        self._merra2_lag_days = merra2_lag_days
        self._cmr_mask_mode = cmr_mask_mode
        self._static_24h_nrt = static_24h_nrt
        self._land_source = land_source
        self._mod44b_source = mod44b_source
        self._dem_batch_size = dem_batch_size
        self._appeears_products = appeears_products

    @property
    def registry(self) -> ShardRegistryPort:
        """Returns the backing ShardRegistryPort used by this global planner."""
        return self._registry

    def build_plan(
        self,
        target_shards: Sequence[str],
        sensors: Sequence[SensorSpec],
        start_date: date,
        end_date: date,
        sp_cutoffs_by_family: Mapping[SensorFamily, date],
        *,
        source_apis: Sequence[SourceAPI] | None = None,
        include_static: bool = True,
        today: date | None = None,
    ) -> GlobalExecutionPlan:
        """Builds a deduplicated GlobalExecutionPlan covering the requested shards & dates."""
        resolved_ids = (
            tuple(sorted({self._registry.get_shard(sid).shard_id for sid in target_shards}))
            if target_shards
            else tuple(sorted(s.shard_id for s in self._registry.all_land_shards()))
        )
        enabled_apis = set(source_apis) if source_apis else set(SourceAPI)
        ref_today = today or datetime.now(UTC).date()
        power_max_date = min(end_date, ref_today - timedelta(days=self._merra2_lag_days))

        units: list[GlobalWorkUnit] = []
        month_windows = iter_month_windows(start_date, end_date)
        if SourceAPI.FIRMS in enabled_apis:
            units.extend(
                self._plan_firms_batches(
                    resolved_ids, sensors, month_windows, sp_cutoffs_by_family, ref_today
                )
            )
        if SourceAPI.POWER in enabled_apis and start_date <= power_max_date:
            units.extend(
                self._plan_power_batches(
                    resolved_ids, iter_month_windows(start_date, power_max_date)
                )
            )
        if SourceAPI.ORNL_MODIS in enabled_apis:
            units.extend(
                self._plan_modis_tile_batches(
                    resolved_ids, sensors, month_windows, sp_cutoffs_by_family
                )
            )
        if SourceAPI.CMR_LPDAAC in enabled_apis:
            units.extend(
                self._plan_cmr_tile_batches(
                    resolved_ids, sensors, month_windows, sp_cutoffs_by_family
                )
            )
        if SourceAPI.APPEEARS in enabled_apis and include_static:
            units.extend(self._plan_static_land_batches(resolved_ids, start_date, end_date))

        return GlobalExecutionPlan(
            units=tuple(units),
            sp_cutoffs_by_family=dict(sp_cutoffs_by_family),
            effective_cutoff_date=end_date,
        )

    def _plan_firms_batches(
        self,
        target_shards: tuple[str, ...],
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: Mapping[SensorFamily, date],
        ref_today: date,
    ) -> list[GlobalWorkUnit]:
        target_set = set(target_shards)
        band_targets: list[tuple[str, tuple[str, ...]]] = []
        for band_id, span in GLOBAL_LON_BANDS.items():
            matched = tuple(
                sorted(
                    s.shard_id
                    for s in self._registry.shards_for_bbox(span)
                    if s.shard_id in target_set
                )
            )
            if matched:
                band_targets.append((band_id, matched))

        units: list[GlobalWorkUnit] = []
        seen_specs: set[tuple[SensorFamily, str, str]] = set()
        for sensor in sensors:
            spec_key = (sensor.sensor_family, sensor.firms_sp_source, sensor.firms_nrt_source)
            if spec_key in seen_specs:
                continue
            seen_specs.add(spec_key)

            sp_cutoff = sp_cutoffs_by_family.get(sensor.sensor_family, date(1970, 1, 1))
            for _, _, m_win in month_windows:
                for tier, tier_win in split_tier(m_win, sp_cutoff):
                    product = (
                        sensor.firms_sp_source
                        if tier == ProcessingTier.SP
                        else sensor.firms_nrt_source
                    )
                    if (
                        self._static_24h_nrt
                        and tier == ProcessingTier.NRT
                        and tier_win.days <= 2
                        and tier_win.start >= ref_today - timedelta(days=1)
                    ):
                        units.append(
                            GlobalWorkUnit(
                                unit_id=_global_unit_id(
                                    SourceAPI.FIRMS,
                                    product,
                                    tier,
                                    tier_win,
                                    "global_24h",
                                    target_shards,
                                ),
                                source_api=SourceAPI.FIRMS,
                                product=product,
                                tier=tier,
                                window=tier_win,
                                tile_id="global_24h",
                                target_shards=target_shards,
                            )
                        )
                        continue

                    for chunk in chunk_date_window(tier_win, self._firms_band_days):
                        for band_id, band_shards in band_targets:
                            units.append(
                                GlobalWorkUnit(
                                    unit_id=_global_unit_id(
                                        SourceAPI.FIRMS, product, tier, chunk, band_id, band_shards
                                    ),
                                    source_api=SourceAPI.FIRMS,
                                    product=product,
                                    tier=tier,
                                    window=chunk,
                                    tile_id=band_id,
                                    target_shards=band_shards,
                                )
                            )
        return units

    def _plan_power_batches(
        self,
        target_shards: tuple[str, ...],
        month_windows: Sequence[tuple[int, int, DateWindow]],
    ) -> list[GlobalWorkUnit]:
        units: list[GlobalWorkUnit] = []
        for _, _, m_win in month_windows:
            for chunk in chunk_date_window(m_win, self._power_chunk_days):
                units.append(
                    GlobalWorkUnit(
                        unit_id=_global_unit_id(
                            SourceAPI.POWER,
                            "POWER_MERRA2",
                            ProcessingTier.REANALYSIS,
                            chunk,
                            "global_grid",
                            target_shards,
                        ),
                        source_api=SourceAPI.POWER,
                        product="POWER_MERRA2",
                        tier=ProcessingTier.REANALYSIS,
                        window=chunk,
                        tile_id="global_grid",
                        target_shards=target_shards,
                    )
                )
        return units

    def _plan_modis_tile_batches(
        self,
        target_shards: tuple[str, ...],
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: Mapping[SensorFamily, date],
    ) -> list[GlobalWorkUnit]:
        modis_products = sorted({s.ornl_product for s in sensors if s.ornl_product})
        return self._tile_batches_for_products(
            SourceAPI.ORNL_MODIS,
            target_shards,
            modis_products,
            month_windows,
            sp_cutoffs_by_family.get(SensorFamily.MODIS, date(1970, 1, 1)),
            fixed_tier=None,
        )

    def _plan_cmr_tile_batches(
        self,
        target_shards: tuple[str, ...],
        sensors: Sequence[SensorSpec],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoffs_by_family: Mapping[SensorFamily, date],
    ) -> list[GlobalWorkUnit]:
        if self._cmr_mask_mode == "swath_375m":
            products = sorted({s.cmr_swath_short_name for s in sensors if s.cmr_swath_short_name})
        else:
            products = sorted(
                {
                    s.cmr_gridded_short_name
                    for s in sensors
                    if s.cmr_gridded_short_name and s.sensor_family == SensorFamily.VIIRS
                }
            )
        return self._tile_batches_for_products(
            SourceAPI.CMR_LPDAAC,
            target_shards,
            products,
            month_windows,
            sp_cutoffs_by_family.get(SensorFamily.VIIRS, date(1970, 1, 1)),
            fixed_tier=ProcessingTier.SP,
        )

    def _tile_batches_for_products(
        self,
        source_api: SourceAPI,
        target_shards: tuple[str, ...],
        products: Sequence[str],
        month_windows: Sequence[tuple[int, int, DateWindow]],
        sp_cutoff: date,
        *,
        fixed_tier: ProcessingTier | None,
    ) -> list[GlobalWorkUnit]:
        if not products:
            return []
        target_set = set(target_shards)
        tiles = self._registry.tiles_for_shards(target_shards)
        units: list[GlobalWorkUnit] = []
        for tile_id in tiles:
            tile_shards = tuple(
                sorted(s for s in self._registry.shards_for_tile(tile_id) if s in target_set)
            )
            if not tile_shards:
                continue
            for _, _, m_win in month_windows:
                tiers_and_windows = (
                    [(fixed_tier, m_win)]
                    if fixed_tier is not None
                    else split_tier(m_win, sp_cutoff)
                )
                for tier, tier_win in tiers_and_windows:
                    for product in products:
                        units.append(
                            GlobalWorkUnit(
                                unit_id=_global_unit_id(
                                    source_api, product, tier, tier_win, tile_id, tile_shards
                                ),
                                source_api=source_api,
                                product=product,
                                tier=tier,
                                window=tier_win,
                                tile_id=tile_id,
                                target_shards=tile_shards,
                            )
                        )
        return units

    def _tile_targets(self, target_shards: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
        target_set = set(target_shards)
        targets: list[tuple[str, tuple[str, ...]]] = []
        for tile_id in self._registry.tiles_for_shards(target_shards):
            shards_for_tile = tuple(
                sorted(s for s in self._registry.shards_for_tile(tile_id) if s in target_set)
            )
            if shards_for_tile:
                targets.append((tile_id, shards_for_tile))
        return targets

    def _continent_targets(
        self, target_shards: tuple[str, ...]
    ) -> list[tuple[str, tuple[str, ...]]]:
        target_set = set(target_shards)
        targets: list[tuple[str, tuple[str, ...]]] = []
        for cont_code, bbox in CONTINENTAL_BBOXES.items():
            span = GeoSpan(west=bbox.west, south=bbox.south, east=bbox.east, north=bbox.north)
            matched = tuple(
                sorted(
                    s.shard_id
                    for s in self._registry.shards_for_bbox(span)
                    if s.shard_id in target_set
                )
            )
            if matched:
                targets.append((cont_code, matched))
        return targets

    def _plan_static_land_batches(
        self,
        target_shards: tuple[str, ...],
        start_date: date,
        end_date: date,
    ) -> list[GlobalWorkUnit]:
        dem_win = DateWindow(date(2000, 2, 11), date(2000, 2, 11))
        shard_specs = [self._registry.get_shard(sid) for sid in target_shards]
        units: list[GlobalWorkUnit] = []
        for tile_spec, dem_shards in dem_degree_buckets_for_shards(
            shard_specs, batch_size=self._dem_batch_size
        ):
            units.append(
                GlobalWorkUnit(
                    unit_id=_global_unit_id(
                        SourceAPI.APPEEARS,
                        "COPERNICUS_DEM_90M",
                        ProcessingTier.STATIC,
                        dem_win,
                        tile_spec,
                        dem_shards,
                    ),
                    source_api=SourceAPI.APPEEARS,
                    product="COPERNICUS_DEM_90M",
                    tier=ProcessingTier.STATIC,
                    window=dem_win,
                    tile_id=tile_spec,
                    target_shards=dem_shards,
                )
            )

        sinusoidal_targets = self._tile_targets(target_shards)
        continental_targets = self._continent_targets(target_shards)
        for year in range(start_date.year, end_date.year + 1):
            for product in self._appeears_products:
                base_id = product.upper().split(".", 1)[0]
                if base_id in ("MCD12Q1", "MOD12Q1"):
                    win = DateWindow(date(year, 1, 1), date(year, 1, 1))
                    routed_targets = (
                        continental_targets
                        if self._land_source == "appeears"
                        else sinusoidal_targets
                    )
                elif base_id == "MOD44B":
                    win = DateWindow(date(year, 1, 1), date(year, 12, 31))
                    routed_targets = (
                        sinusoidal_targets
                        if self._mod44b_source == "cmr_hdf4"
                        else continental_targets
                    )
                else:
                    win = DateWindow(
                        max(start_date, date(year, 1, 1)), min(end_date, date(year, 12, 31))
                    )
                    routed_targets = (
                        continental_targets
                        if self._land_source == "appeears"
                        else sinusoidal_targets
                    )
                for zone_id, zone_shards in routed_targets:
                    units.append(
                        GlobalWorkUnit(
                            unit_id=_global_unit_id(
                                SourceAPI.APPEEARS,
                                product,
                                ProcessingTier.STATIC,
                                win,
                                zone_id,
                                zone_shards,
                            ),
                            source_api=SourceAPI.APPEEARS,
                            product=product,
                            tier=ProcessingTier.STATIC,
                            window=win,
                            tile_id=zone_id,
                            target_shards=zone_shards,
                        )
                    )
        return units
