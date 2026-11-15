"""Unit tests for planetary shards manifest, extended sensors/harmonization, and settings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.config.yaml_loader import (
    HarmonizationConfig,
    ShardsManifest,
    load_harmonization_config,
    load_sensors,
    load_shards_manifest,
)


def test_repo_shards_sensors_harmonization_and_settings_load(repo_root: Path) -> None:
    cfg_dir = repo_root / "configs"
    shards = load_shards_manifest(cfg_dir)
    assert isinstance(shards, ShardsManifest)
    assert shards.shard_resolution == 1
    assert shards.grid_resolution == 6
    assert shards.detection_h3_resolution == 7
    assert shards.sub_h3_resolution == 8
    assert shards.exclude_antarctica is True
    assert shards.min_lat == -60.0
    assert shards.max_lat == 85.0
    assert shards.coastal_ring_buffer == 1
    assert shards.lut_dir == Path("data/reference/sinusoidal_h3_lut")
    assert set(shards.aoi_presets) == {
        "cerrado_matopiba",
        "pantanal_basin",
        "california_sierra",
    }
    presets_domain = shards.presets_to_domain()
    assert presets_domain["cerrado_matopiba"].timezone_iana == "America/Sao_Paulo"

    sensors = {s.sensor_code: s for s in load_sensors(cfg_dir)}
    assert sensors["MODIS_TERRA"].cmr_version == "061"
    assert sensors["MODIS_TERRA"].composite_days == 8
    assert sensors["MODIS_TERRA"].mpc_stac_collection == "modis-14A1-061"
    assert sensors["MODIS_TERRA"].ornl_fallback_enabled is False
    assert sensors["VIIRS_NOAA21"].cmr_version == "002"
    assert sensors["VIIRS_NOAA21"].composite_days == 1

    harm = load_harmonization_config(cfg_dir)
    assert harm.spatial_strategy == "st_dbscan"
    assert harm.grid_resolution == 6
    assert harm.ml_features.rolling_windows_days == [7, 14, 30]
    assert harm.ml_features.dry_streak_lookback_days == 180
    assert harm.ml_features.neighbor_k_rings == [1, 2]
    assert harm.ml_features.vi_composite_shift_days == 16
    assert harm.ml_features.sp_train_only is True
    assert harm.ml_features.feature_spec_version == "v1.0"
    assert harm.storage_tiering.hot_window_detections_days == 30
    assert harm.storage_tiering.hot_window_events_days == 90
    assert harm.storage_tiering.hot_window_grid_alerts_days == 7
    assert harm.storage_tiering.hot_window_forecasts_days == 7
    assert harm.storage_tiering.hot_forecast_min_prob == pytest.approx(0.15)

    settings = PyroSyncSettings(firms_map_key="test-key", config_dir=cfg_dir)
    assert settings.mask_source == "mpc_stac"
    assert settings.weather_source == "power_s3_zarr"
    assert settings.land_source == "mpc_cog"
    assert settings.mod44b_source == "appeears_annual"
    assert settings.aws_region == "us-east-1"
    assert settings.cold_backend == "local"
    assert settings.hot_window_detections_days == 30


def test_harmonization_config_preserves_h3_grid_and_rejects_bare_h3() -> None:
    base = {
        "st_dbscan": {
            "eps_spatial_m": 1500.0,
            "eps_temporal_hours": 24.0,
            "min_samples": 2,
            "halo_hours": 24,
        },
        "frp_calibration": {
            "MODIS": {"alpha": 1.0, "beta": 1.0, "gamma": 0.0},
            "VIIRS": {"alpha": 1.12, "beta": 0.96, "gamma": 0.0},
        },
    }
    for valid_strategy in ("st_dbscan", "h3_grid", "unclustered"):
        cfg = HarmonizationConfig.model_validate({**base, "spatial_strategy": valid_strategy})
        assert cfg.spatial_strategy == valid_strategy

    with pytest.raises(ValidationError):
        HarmonizationConfig.model_validate({**base, "spatial_strategy": "h3"})


def test_shards_manifest_rejects_invalid_resolution_hierarchy(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "shards.yaml"
    bad_yaml.write_text(
        "\n".join(
            [
                "shard_resolution: 2",
                "grid_resolution: 2",
                "detection_h3_resolution: 7",
                "sub_h3_resolution: 8",
                "aoi_presets: {}",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_shards_manifest(tmp_path)
