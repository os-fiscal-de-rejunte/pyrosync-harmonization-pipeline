"""Unit tests for PyroSyncSettings precedence, YAML manifest validation, and telemetry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.enums import SensorFamily
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.config.yaml_loader import (
    AoiPresetConfig,
    SensorsManifest,
    ShardsManifest,
    load_harmonization_config,
    load_sensors,
    load_shards_manifest,
    load_yaml_model,
)
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
    configure_structlog,
)


def _clear_pyrosync_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "FIRMS_MAP_KEY",
        "EARTHDATA_TOKEN",
        "EARTHDATA_USERNAME",
        "EARTHDATA_PASSWORD",
        "PYROSYNC_ENV",
        "PYROSYNC_DATA_DIR",
        "PYROSYNC_CONFIG_DIR",
        "PYROSYNC_LOG_LEVEL",
        "PYROSYNC_LOG_FORMAT",
        "PYROSYNC_MAX_HTTP_CONCURRENCY",
        "PYROSYNC_DECODER_WORKERS",
        "PYROSYNC_VIIRS_MASK_MODE",
        "PYROSYNC_FAIL_FAST",
    ):
        monkeypatch.delenv(key, raising=False)


def test_settings_precedence_init_env_dotenv_yaml_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_pyrosync_env(monkeypatch)
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "settings.yaml").write_text(
        "\n".join(
            [
                "env: staging",
                f"data_dir: {(tmp_path / 'yaml_data').as_posix()}",
                "log_level: WARNING",
                "log_format: json",
                "max_http_concurrency: 12",
                "viirs_mask_mode: swath_375m",
            ]
        ),
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "FIRMS_MAP_KEY=dotenv-key",
                "PYROSYNC_LOG_LEVEL=ERROR",
                "PYROSYNC_DECODER_WORKERS=6",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PYROSYNC_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("PYROSYNC_MAX_HTTP_CONCURRENCY", "14")

    settings = PyroSyncSettings(
        _env_file=dotenv_file,
        firms_map_key="init-key",
        config_dir=cfg_dir,
        max_http_concurrency=16,
    )
    # init_kwargs > ENV > .env > YAML > defaults
    assert settings.firms_map_key.get_secret_value() == "init-key"
    assert settings.max_http_concurrency == 16  # init overrides ENV (14) & YAML (12)
    assert settings.log_level == "DEBUG"  # ENV overrides .env (ERROR) & YAML (WARNING)
    assert settings.decoder_workers == 6  # .env overrides default (4)
    assert settings.env == "staging"  # YAML overrides default (development)
    assert settings.viirs_mask_mode == "swath_375m"  # YAML overrides default
    assert settings.fail_fast is False  # schema default

    # Verify derived lakehouse paths and alias construction
    assert settings.raw_blobs_dir == settings.data_dir / "raw_blobs"
    assert settings.bronze_dir == settings.data_dir / "bronze"
    assert settings.silver_dir == settings.data_dir / "silver"
    assert settings.gold_dir == settings.data_dir / "gold"
    assert settings.quarantine_dir == settings.data_dir / "quarantine"
    assert settings.checkpoint_db_path == settings.data_dir / "checkpoints" / "pyrosync_state.db"

    monkeypatch.setenv("PYROSYNC_CONFIG_DIR", str(cfg_dir))
    env_over_yaml = PyroSyncSettings(_env_file=dotenv_file)
    assert env_over_yaml.max_http_concurrency == 14

    monkeypatch.delenv("PYROSYNC_MAX_HTTP_CONCURRENCY")
    alias_settings = PyroSyncSettings(_env_file=dotenv_file)
    assert alias_settings.firms_map_key.get_secret_value() == "dotenv-key"
    assert alias_settings.max_http_concurrency == 12


def test_yaml_loaders_validate_repo_configs_and_reject_invalid(
    repo_root: Path, tmp_path: Path
) -> None:
    cfg_dir = repo_root / "configs"
    shards_manifest = load_shards_manifest(cfg_dir)
    presets = shards_manifest.presets_to_domain()
    sensors = load_sensors(cfg_dir)
    harm = load_harmonization_config(cfg_dir)

    assert shards_manifest.shard_resolution == 1
    assert shards_manifest.grid_resolution == 6
    assert list(presets) == [
        "cerrado_matopiba",
        "pantanal_basin",
        "california_sierra",
    ]
    assert presets["cerrado_matopiba"].geojson_polygon is not None
    assert {s.sensor_code for s in sensors} == {
        "MODIS_TERRA",
        "MODIS_AQUA",
        "VIIRS_SNPP",
        "VIIRS_NOAA20",
        "VIIRS_NOAA21",
    }
    terra = next(s for s in sensors if s.sensor_code == "MODIS_TERRA")
    assert terra.sensor_family == SensorFamily.MODIS
    assert len(terra.epochs) == 2
    assert harm.spatial_strategy == "st_dbscan"
    assert harm.grid_resolution == 6
    assert harm.frp_calibration["VIIRS"].alpha == pytest.approx(1.12)

    # Missing file raises ConfigurationError
    with pytest.raises(ConfigurationError, match="Failed to load configuration"):
        load_shards_manifest(tmp_path / "missing_cfg")

    # Malformed YAML raises ConfigurationError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("aoi_presets: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Failed to load configuration"):
        load_yaml_model(bad_yaml, ShardsManifest)

    # Invalid H3 resolution hierarchy fails validation with ConfigurationError
    bad_manifest = tmp_path / "bad_shards.yaml"
    bad_manifest.write_text(
        "\n".join(
            [
                "shard_resolution: 1",
                "grid_resolution: 8",
                "detection_h3_resolution: 7",
                "sub_h3_resolution: 8",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Resolutions must satisfy"):
        load_yaml_model(bad_manifest, ShardsManifest)

    open_ring = tmp_path / "open_ring.yaml"
    open_ring.write_text(
        "\n".join(
            [
                "display_name: Open Ring",
                "bbox: {west: -10.0, south: -10.0, east: 10.0, north: 10.0}",
                "geojson_polygon:",
                "  type: Polygon",
                "  coordinates:",
                "    - - [-10.0, -10.0]",
                "      - [10.0, -10.0]",
                "      - [10.0, 10.0]",
                "      - [-10.0, 10.0]",
                "timezone_iana: UTC",
                "fire_season_months: [8, 9]",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="closed"):
        load_yaml_model(open_ring, AoiPresetConfig)

    # Empty or null YAML payloads must raise ConfigurationError
    for label, content in (("empty.yaml", ""), ("null.yaml", "null\n")):
        invalid_doc = tmp_path / label
        invalid_doc.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Failed to load configuration"):
            load_yaml_model(invalid_doc, ShardsManifest)

    # Invalid preset_id format and reserved "__sentinel__" must be rejected
    preset_block = "\n".join(
        [
            "    display_name: Cerrado",
            "    bbox: {west: -50.0, south: -18.0, east: -42.0, north: -4.0}",
            "    timezone_iana: America/Sao_Paulo",
            "    fire_season_months: [8, 9, 10]",
        ]
    )
    bad_preset = tmp_path / "bad_preset.yaml"
    bad_preset.write_text(f"aoi_presets:\n  bad-preset!:\n{preset_block}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid aoi_preset key"):
        load_yaml_model(bad_preset, ShardsManifest)

    sentinel_shards = tmp_path / "sentinel_shards.yaml"
    sentinel_shards.write_text(
        f"aoi_presets:\n  __sentinel__:\n{preset_block}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="__sentinel__"):
        load_yaml_model(sentinel_shards, ShardsManifest)

    # Duplicate sensor_code must be rejected
    sensor_block = "\n".join(
        [
            "  - sensor_code: MODIS_TERRA",
            "    sensor_family: MODIS",
            "    instrument: MODIS",
            "    satellite: Terra",
            "    firms_sp_source: MODIS_SP",
            "    firms_nrt_source: MODIS_NRT",
            "    nadir_res_m: 1000",
            "    nadir_area_km2: 1.0",
            "    orbital_altitude_km: 705.0",
            "    mir_band_name: Band_21_22",
            "    tir_band_name: Band_31",
            "    epochs:",
            '      - nominal_overpass_lst: "10:30"',
            "        orbital_drift_flag: false",
            '        valid_from_date: "2000-02-24"',
            "        valid_to_date: null",
        ]
    )
    dup_sensors = tmp_path / "dup_sensors.yaml"
    dup_sensors.write_text(f"sensors:\n{sensor_block}\n{sensor_block}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Duplicate sensor_code"):
        load_yaml_model(dup_sensors, SensorsManifest)


def test_structlog_telemetry_and_threadsafe_metrics(capsys: pytest.CaptureFixture[str]) -> None:
    configure_structlog(log_level="INFO", log_format="json")
    logger = StructlogTelemetryLogger(component="phase2_test")
    logger.info("ingest_done", rows=42)
    logger.warning("retry_notice", attempt=2)
    logger.error("task_failed", code=503)

    captured = capsys.readouterr().out
    assert '"event": "ingest_done"' in captured
    assert '"rows": 42' in captured
    assert '"code": 503' in captured

    with pytest.raises(ConfigurationError, match="Unsupported log level"):
        configure_structlog(log_level="VERBOSE", log_format="json")
    with pytest.raises(ConfigurationError, match="Unsupported log format"):
        configure_structlog(log_level="INFO", log_format="xml")

    metrics = InMemoryMetricsCollector()

    def _worker(idx: int) -> None:
        for _ in range(50):
            metrics.increment("api.requests", 1.0, api="FIRMS")
            metrics.observe("api.latency_ms", float(idx), api="FIRMS")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert metrics.get_counter("api.requests", api="FIRMS") == pytest.approx(400.0)
    assert len(metrics.get_observations("api.latency_ms", api="FIRMS")) == 400


def test_build_container_fails_fast_on_grid_resolution_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FIRMS_MAP_KEY", "dummy-firms")
    monkeypatch.setenv("EARTHDATA_TOKEN", "dummy-earthdata")
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "settings.yaml").write_text("env: development\n", encoding="utf-8")
    (cfg_dir / "shards.yaml").write_text(
        "\n".join(
            [
                "shard_resolution: 1",
                "grid_resolution: 5",
                "detection_h3_resolution: 7",
                "sub_h3_resolution: 8",
                "aoi_presets:",
                "  cerrado_mini:",
                "    display_name: Cerrado Mini",
                "    bbox:",
                "      west: -46.25",
                "      south: -9.40",
                "      east: -45.10",
                "      north: -8.65",
                "    geojson_polygon:",
                "      type: Polygon",
                "      coordinates:",
                "        - - [-46.25, -9.40]",
                "          - [-45.10, -9.40]",
                "          - [-45.10, -8.65]",
                "          - [-46.25, -8.65]",
                "          - [-46.25, -9.40]",
                "    timezone_iana: America/Sao_Paulo",
                "    fire_season_months: [8, 9, 10]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (cfg_dir / "sensors.yaml").write_text(
        "\n".join(
            [
                "sensors:",
                "  - sensor_code: MODIS_TERRA",
                "    sensor_family: MODIS",
                "    instrument: MODIS",
                "    satellite: Terra",
                "    firms_sp_source: MODIS_SP",
                "    firms_nrt_source: MODIS_NRT",
                "    ornl_product: MOD14A1",
                "    cmr_gridded_short_name: null",
                "    cmr_swath_short_name: null",
                "    cmr_geo_short_name: null",
                "    nadir_res_m: 1000",
                "    nadir_area_km2: 1.0",
                "    orbital_altitude_km: 705.0",
                "    mir_band_name: Band_21_22",
                "    tir_band_name: Band_31",
                "    epochs:",
                '      - nominal_overpass_lst: "10:30"',
                "        orbital_drift_flag: false",
                '        valid_from_date: "2000-02-24"',
                "        valid_to_date: null",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (cfg_dir / "harmonization.yaml").write_text(
        "\n".join(
            [
                "sp_safety_lag_days: 2",
                "nrt_safety_lag_hours: 6",
                "merra2_reanalysis_lag_days: 3",
                "spatial_strategy: st_dbscan",
                "grid_resolution: 6",
                "clear_land_threshold: 0.50",
                "min_ipw_clear_fraction: 0.10",
                "modis_equiv_mdl_mw: 7.5",
                "st_dbscan:",
                "  eps_spatial_m: 1500.0",
                "  eps_temporal_hours: 24.0",
                "  min_samples: 2",
                "  halo_hours: 24",
                "frp_calibration:",
                "  MODIS:",
                "    alpha: 1.0",
                "    beta: 1.0",
                "    gamma: 0.0",
                "  VIIRS:",
                "    alpha: 1.12",
                "    beta: 0.96",
                "    gamma: 0.0",
                "ml_features:",
                "  rolling_windows_days: [7, 14, 30]",
                "  dry_streak_lookback_days: 180",
                "  neighbor_k_rings: [1, 2]",
                "  vi_composite_shift_days: 16",
                "  negative_sample_rate_valid_zero: 0.02",
                "  sp_train_only: true",
                "  feature_spec_version: v1.0",
                "storage_tiering:",
                "  cold_backend: local",
                "  hot_window_detections_days: 30",
                "  hot_window_events_days: 90",
                "  hot_window_grid_alerts_days: 7",
                "  hot_window_forecasts_days: 7",
                "  hot_forecast_min_prob: 0.15",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="Mismatched grid_resolution"):
        build_container(
            data_dir=tmp_path / "data",
            config_dir=cfg_dir,
            require_credentials=False,
        )
