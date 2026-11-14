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
