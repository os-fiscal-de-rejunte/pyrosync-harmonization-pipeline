"""Domain entities for AOI regions, satellite sensors, granules, and watermarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, DateWindow, GeoSpan


@dataclass(frozen=True, slots=True)
class SensorEpoch:
    """SCD Type 2 orbital-drift validity epoch for a satellite sensor."""

    nominal_overpass_lst: str
    orbital_drift_flag: bool
    valid_from_date: date
    valid_to_date: date | None = None


@dataclass(frozen=True, slots=True)
class SensorSpec:
    """Authoritative satellite instrument metadata."""

    sensor_code: str
    sensor_family: SensorFamily
    instrument: str
    satellite: str
    firms_sp_source: str
    firms_nrt_source: str
    nadir_res_m: int
    nadir_area_km2: float
    orbital_altitude_km: float
    mir_band_name: str
    tir_band_name: str
    epochs: tuple[SensorEpoch, ...]
    ornl_product: str | None = None
    cmr_gridded_short_name: str | None = None
    cmr_swath_short_name: str | None = None
    cmr_geo_short_name: str | None = None
    cmr_version: str | None = None
    composite_days: int = 1
    mpc_stac_collection: str | None = None
    ornl_fallback_enabled: bool = False


@dataclass(frozen=True, slots=True)
class RegionSpec:
    """Configured Area of Interest (AOI) for harmonization."""

    region_id: str
    display_name: str
    bbox: BoundingBox
    h3_resolution: int
    sub_h3_resolution: int
    timezone_iana: str
    fire_season_months: tuple[int, ...]
    geojson_polygon: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class AoiPresetSpec:
    """Virtual named AOI query preset mapped dynamically to covering shards."""

    preset_id: str
    display_name: str
    bbox: BoundingBox
    timezone_iana: str
    fire_season_months: tuple[int, ...]
    geojson_polygon: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class GranuleRef:
    """Reference to an Earthdata/LP DAAC remote granule asset."""

    granule_id: str
    short_name: str
    download_url: str
    time_start: datetime
    time_end: datetime
    tile_id: str | None = None
    checksum: str | None = None


@dataclass(frozen=True, slots=True)
class PartitionWatermark:
    """Tracks SP finalization and NRT high-watermarks per (sensor_family, region_id)."""

    sensor_family: SensorFamily
    region_id: str
    sp_finalized_watermark: date | None
    nrt_watermark: date | None
    last_availability_max_sp: date | None
    updated_at_utc: datetime


@dataclass(frozen=True, slots=True)
class SpatialShardSpec:
    """Planetary H3 execution shard metadata and neighbor topology."""

    shard_id: str
    shard_resolution: int
    center_lat: float
    center_lon: float
    span: GeoSpan
    neighbor_shard_ids: tuple[str, ...]
    intersecting_tile_ids: tuple[str, ...]
    is_land_bearing: bool
    is_polar_ice: bool

    def __post_init__(self) -> None:
        if not self.shard_id:
            raise ValueError("shard_id must be non-empty")
        if not 0 <= self.shard_resolution <= 15:
            raise ValueError(f"Invalid H3 shard_resolution: {self.shard_resolution}")


@dataclass(frozen=True, slots=True)
class GlobalWorkUnit:
    """Decoupled global ingestion or processing work unit mapped to target shards."""

    unit_id: str
    source_api: SourceAPI
    product: str
    tier: ProcessingTier
    window: DateWindow
    tile_id: str | None
    target_shards: tuple[str, ...]
