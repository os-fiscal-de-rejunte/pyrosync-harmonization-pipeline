"""Pydantic YAML validation models and typed loaders for regions, sensors, and harmonization."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import RegionSpec, SensorEpoch, SensorSpec
from pyrosync.domain.models.enums import SensorFamily
from pyrosync.domain.models.value_objects import BoundingBox


class BBoxConfig(BaseModel):
    """WGS84 geographic bounding box configuration."""

    west: float = Field(..., ge=-180.0, le=180.0)
    south: float = Field(..., ge=-90.0, le=90.0)
    east: float = Field(..., ge=-180.0, le=180.0)
    north: float = Field(..., ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BBoxConfig:
        if self.west >= self.east or self.south >= self.north:
            raise ValueError("Bounding box requires west < east and south < north")
        return self

    def to_domain(self) -> BoundingBox:
        return BoundingBox(west=self.west, south=self.south, east=self.east, north=self.north)


class GeoJsonPolygonConfig(BaseModel):
    """Closed GeoJSON Polygon ring configuration matching WGS84 [lon, lat] coordinates."""

    type: Literal["Polygon"]
    coordinates: list[list[list[float]]] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_closed_rings(self) -> GeoJsonPolygonConfig:
        for ring in self.coordinates:
            if len(ring) < 4:
                raise ValueError("GeoJSON Polygon ring must contain at least 4 coordinate pairs")
            for coord in ring:
                if len(coord) != 2:
                    raise ValueError(f"GeoJSON coordinate must be [lon, lat], got {coord!r}")
                lon, lat = coord
                if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
                    raise ValueError(f"GeoJSON coordinate out of WGS84 bounds: {coord!r}")
            if ring[0] != ring[-1]:
                raise ValueError("GeoJSON Polygon ring must be explicitly closed (ring[0] == [-1])")
        return self


class RegionConfig(BaseModel):
    """Validated AOI region specification from regions.yaml."""

    region_id: str = Field(..., pattern=r"^[a-z0-9_]+$")
    display_name: str = Field(..., min_length=1)
    bbox: BBoxConfig
    geojson_polygon: GeoJsonPolygonConfig | None = None
    h3_resolution: int = Field(default=7, ge=5, le=9)
    sub_h3_resolution: int = Field(default=8, ge=6, le=10)
    timezone_iana: str = Field(..., min_length=1)
    fire_season_months: list[int] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_region_invariants(self) -> RegionConfig:
        if self.sub_h3_resolution < self.h3_resolution:
            raise ValueError("sub_h3_resolution must be >= h3_resolution")
        if any(not 1 <= month <= 12 for month in self.fire_season_months):
            raise ValueError(f"Invalid fire_season_months entries: {self.fire_season_months}")
        return self

    def to_domain(self) -> RegionSpec:
        return RegionSpec(
            region_id=self.region_id,
            display_name=self.display_name,
            bbox=self.bbox.to_domain(),
            h3_resolution=self.h3_resolution,
            sub_h3_resolution=self.sub_h3_resolution,
            timezone_iana=self.timezone_iana,
            fire_season_months=tuple(self.fire_season_months),
            geojson_polygon=(
                self.geojson_polygon.model_dump() if self.geojson_polygon is not None else None
            ),
        )


class RegionsManifest(BaseModel):
    """Root schema for configs/regions.yaml."""

    regions: list[RegionConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_region_ids(self) -> RegionsManifest:
        seen: set[str] = set()
        for region in self.regions:
            if region.region_id == "__sentinel__":
                raise ValueError("region_id '__sentinel__' is reserved")
            if region.region_id in seen:
                raise ValueError(f"Duplicate region_id in regions manifest: {region.region_id!r}")
            seen.add(region.region_id)
        return self


class SensorEpochConfig(BaseModel):
    """Orbital-drift validity epoch from sensors.yaml."""

    nominal_overpass_lst: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    orbital_drift_flag: bool
    valid_from_date: date
    valid_to_date: date | None = None

    @model_validator(mode="after")
    def _validate_dates(self) -> SensorEpochConfig:
        if self.valid_to_date is not None and self.valid_to_date < self.valid_from_date:
            raise ValueError("Sensor epoch valid_to_date must be >= valid_from_date")
        return self

    def to_domain(self) -> SensorEpoch:
        return SensorEpoch(
            nominal_overpass_lst=self.nominal_overpass_lst,
            orbital_drift_flag=self.orbital_drift_flag,
            valid_from_date=self.valid_from_date,
            valid_to_date=self.valid_to_date,
        )


class SensorConfig(BaseModel):
    """Validated sensor specification from sensors.yaml."""

    sensor_code: str = Field(..., min_length=1)
    sensor_family: Literal["MODIS", "VIIRS"]
    instrument: str = Field(..., min_length=1)
    satellite: str = Field(..., min_length=1)
    firms_sp_source: str = Field(..., min_length=1)
    firms_nrt_source: str = Field(..., min_length=1)
    ornl_product: str | None = None
    cmr_gridded_short_name: str | None = None
    cmr_swath_short_name: str | None = None
    cmr_geo_short_name: str | None = None
    nadir_res_m: int = Field(..., gt=0)
    nadir_area_km2: float = Field(..., gt=0.0)
    orbital_altitude_km: float = Field(..., gt=0.0)
    mir_band_name: str = Field(..., min_length=1)
    tir_band_name: str = Field(..., min_length=1)
    epochs: list[SensorEpochConfig] = Field(..., min_length=1)

    def to_domain(self) -> SensorSpec:
        return SensorSpec(
            sensor_code=self.sensor_code,
            sensor_family=SensorFamily(self.sensor_family),
            instrument=self.instrument,
            satellite=self.satellite,
            firms_sp_source=self.firms_sp_source,
            firms_nrt_source=self.firms_nrt_source,
            ornl_product=self.ornl_product,
            cmr_gridded_short_name=self.cmr_gridded_short_name,
            cmr_swath_short_name=self.cmr_swath_short_name,
            cmr_geo_short_name=self.cmr_geo_short_name,
            nadir_res_m=self.nadir_res_m,
            nadir_area_km2=self.nadir_area_km2,
            orbital_altitude_km=self.orbital_altitude_km,
            mir_band_name=self.mir_band_name,
            tir_band_name=self.tir_band_name,
            epochs=tuple(ep.to_domain() for ep in self.epochs),
        )


class SensorsManifest(BaseModel):
    """Root schema for configs/sensors.yaml."""

    sensors: list[SensorConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_sensor_codes(self) -> SensorsManifest:
        seen: set[str] = set()
        for sensor in self.sensors:
            if sensor.sensor_code in seen:
                raise ValueError(
                    f"Duplicate sensor_code in sensors manifest: {sensor.sensor_code!r}"
                )
            seen.add(sensor.sensor_code)
        return self


class FrpCoeffConfig(BaseModel):
    """Power-law FRP cross-calibration coefficients: alpha * (frp^beta) + gamma."""

    alpha: float = Field(..., gt=0.0)
    beta: float = Field(..., gt=0.0)
    gamma: float = Field(default=0.0, ge=0.0)


class StDbscanConfig(BaseModel):
    """ST-DBSCAN spatio-temporal event clustering parameters."""

    eps_spatial_m: float = Field(default=1500.0, gt=0.0)
    eps_temporal_hours: float = Field(default=24.0, gt=0.0)
    min_samples: int = Field(default=2, ge=1)
    halo_hours: int = Field(default=24, ge=1)


class HarmonizationConfig(BaseModel):
    """Validated harmonization rules from harmonization.yaml."""

    sp_safety_lag_days: int = Field(default=2, ge=0, le=14)
    nrt_safety_lag_hours: int = Field(default=6, ge=0, le=48)
    merra2_reanalysis_lag_days: int = Field(default=3, ge=1, le=10)
    spatial_strategy: Literal["h3_grid", "st_dbscan"] = "st_dbscan"
    clear_land_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    min_ipw_clear_fraction: float = Field(default=0.10, gt=0.0, le=1.0)
    modis_equiv_mdl_mw: float = Field(default=7.5, gt=0.0)
    st_dbscan: StDbscanConfig
    frp_calibration: dict[Literal["MODIS", "VIIRS"], FrpCoeffConfig]

    @model_validator(mode="after")
    def _validate_frp_families(self) -> HarmonizationConfig:
        missing = {"MODIS", "VIIRS"} - set(self.frp_calibration)
        if missing:
            raise ValueError(f"frp_calibration missing sensor families: {sorted(missing)}")
        return self


def load_yaml_model[TModel: BaseModel](path: Path, model_cls: type[TModel]) -> TModel:
    """Reads and validates a YAML manifest file into model_cls."""
    try:
        content = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(content)
        return model_cls.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Failed to load configuration from {path}: {exc}") from exc


def load_regions(config_dir: Path) -> list[RegionSpec]:
    """Loads and validates configs/regions.yaml into domain RegionSpec entities."""
    manifest = load_yaml_model(config_dir / "regions.yaml", RegionsManifest)
    return [region.to_domain() for region in manifest.regions]


def load_sensors(config_dir: Path) -> list[SensorSpec]:
    """Loads and validates configs/sensors.yaml into domain SensorSpec entities."""
    manifest = load_yaml_model(config_dir / "sensors.yaml", SensorsManifest)
    return [sensor.to_domain() for sensor in manifest.sensors]


def load_harmonization_config(config_dir: Path) -> HarmonizationConfig:
    """Loads and validates configs/harmonization.yaml."""
    return load_yaml_model(config_dir / "harmonization.yaml", HarmonizationConfig)
