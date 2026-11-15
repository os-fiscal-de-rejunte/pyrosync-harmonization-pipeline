"""Dual-source runtime configuration enforcing init_kwargs > ENV > .env > YAML > defaults."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class PyroSyncSettings(BaseSettings):
    """Runtime settings with deterministic priority: init_kwargs > ENV > .env > YAML > defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    firms_map_key: SecretStr = Field(..., alias="FIRMS_MAP_KEY")
    earthdata_token: SecretStr | None = Field(default=None, alias="EARTHDATA_TOKEN")
    earthdata_username: str | None = Field(default=None, alias="EARTHDATA_USERNAME")
    earthdata_password: SecretStr | None = Field(default=None, alias="EARTHDATA_PASSWORD")

    env: Literal["development", "staging", "production"] = Field(
        default="development", alias="PYROSYNC_ENV"
    )
    data_dir: Path = Field(default=Path("./data"), alias="PYROSYNC_DATA_DIR")
    config_dir: Path = Field(default=Path("./configs"), alias="PYROSYNC_CONFIG_DIR")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", alias="PYROSYNC_LOG_LEVEL"
    )
    log_format: Literal["console", "json"] = Field(default="console", alias="PYROSYNC_LOG_FORMAT")
    max_http_concurrency: int = Field(default=8, ge=1, le=32, alias="PYROSYNC_MAX_HTTP_CONCURRENCY")
    decoder_workers: int = Field(default=4, ge=1, le=32, alias="PYROSYNC_DECODER_WORKERS")
    viirs_mask_mode: Literal["gridded_1km", "swath_375m"] = Field(
        default="gridded_1km", alias="PYROSYNC_VIIRS_MASK_MODE"
    )
    fail_fast: bool = Field(default=False, alias="PYROSYNC_FAIL_FAST")
    database_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "PYROSYNC_DATABASE_URL"),
    )
    cold_store_uri: str | None = Field(default=None, alias="PYROSYNC_COLD_STORE_URI")
    s3_endpoint_url: str | None = Field(default=None, alias="PYROSYNC_S3_ENDPOINT_URL")
    aws_region: str = Field(default="us-east-1", alias="PYROSYNC_AWS_REGION")
    cold_backend: Literal["local", "s3"] = Field(default="local", alias="PYROSYNC_COLD_BACKEND")
    mask_source: Literal["mpc_stac", "cmr_hdf4"] = Field(
        default="mpc_stac", alias="PYROSYNC_MASK_SOURCE"
    )
    weather_source: Literal["power_s3_zarr", "gesdisc_merra2", "power_rest"] = Field(
        default="power_s3_zarr", alias="PYROSYNC_WEATHER_SOURCE"
    )
    land_source: Literal["mpc_cog", "cmr_sinusoidal", "appeears"] = Field(
        default="mpc_cog", alias="PYROSYNC_LAND_SOURCE"
    )
    mod44b_source: Literal["appeears_annual", "cmr_hdf4"] = Field(
        default="appeears_annual", alias="PYROSYNC_MOD44B_SOURCE"
    )
    hot_window_detections_days: int = Field(
        default=30, ge=1, alias="PYROSYNC_HOT_WINDOW_DETECTIONS_DAYS"
    )
    hot_window_events_days: int = Field(default=90, ge=1, alias="PYROSYNC_HOT_WINDOW_EVENTS_DAYS")
    hot_window_grid_alerts_days: int = Field(
        default=7, ge=1, alias="PYROSYNC_HOT_WINDOW_GRID_ALERTS_DAYS"
    )
    hot_window_forecasts_days: int = Field(
        default=7, ge=1, alias="PYROSYNC_HOT_WINDOW_FORECASTS_DAYS"
    )
    hot_forecast_min_prob: float = Field(
        default=0.15, ge=0.0, le=1.0, alias="PYROSYNC_HOT_FORECAST_MIN_PROB"
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        init_kwargs = getattr(init_settings, "init_kwargs", {})
        cfg_override = init_kwargs.get("config_dir") or init_kwargs.get("PYROSYNC_CONFIG_DIR")
        cfg_dir = (
            Path(str(cfg_override))
            if cfg_override is not None
            else Path(os.getenv("PYROSYNC_CONFIG_DIR", "./configs"))
        )
        yaml_path = cfg_dir / "settings.yaml"
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
        ]
        if yaml_path.exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        sources.append(file_secret_settings)
        return tuple(sources)

    @property
    def raw_blobs_dir(self) -> Path:
        return self.data_dir / "raw_blobs"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def checkpoint_db_path(self) -> Path:
        return self.data_dir / "checkpoints" / "pyrosync_state.db"

    @property
    def resolved_database_url(self) -> str | None:
        if self.database_url is None:
            return None
        raw = self.database_url.get_secret_value().strip()
        return raw if raw else None
