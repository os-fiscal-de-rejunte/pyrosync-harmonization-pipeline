"""Unit tests for PyroSyncSettings precedence, YAML manifest validation, and telemetry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.enums import SensorFamily
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.config.yaml_loader import (
    RegionConfig,
    RegionsManifest,
    SensorsManifest,
    load_harmonization_config,
    load_regions,
    load_sensors,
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
    regions = load_regions(cfg_dir)
    sensors = load_sensors(cfg_dir)
    harm = load_harmonization_config(cfg_dir)

    assert [r.region_id for r in regions] == [
        "cerrado_matopiba",
        "pantanal_basin",
        "california_sierra",
    ]
    assert regions[0].geojson_polygon is not None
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
    assert harm.frp_calibration["VIIRS"].alpha == pytest.approx(1.12)

    # Missing file raises ConfigurationError
    with pytest.raises(ConfigurationError, match="Failed to load configuration"):
        load_regions(tmp_path / "missing_cfg")

    # Malformed YAML raises ConfigurationError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("regions: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Failed to load configuration"):
        load_yaml_model(bad_yaml, RegionConfig)

    # Unclosed GeoJSON ring or sub_h3 < h3 fails validation with ConfigurationError
    bad_region = tmp_path / "bad_region.yaml"
    bad_region.write_text(
        "\n".join(
            [
                "region_id: test_aoi",
                "display_name: Bad",
                "bbox: {west: -10.0, south: -10.0, east: 10.0, north: 10.0}",
                "h3_resolution: 8",
                "sub_h3_resolution: 7",
                "timezone_iana: UTC",
                "fire_season_months: [8, 9]",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="sub_h3_resolution"):
        load_yaml_model(bad_region, RegionConfig)

    open_ring = tmp_path / "open_ring.yaml"
    open_ring.write_text(
        "\n".join(
            [
                "region_id: test_aoi",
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
        load_yaml_model(open_ring, RegionConfig)

    # Empty or null YAML payloads must raise ConfigurationError
    for label, content in (("empty.yaml", ""), ("null.yaml", "null\n")):
        invalid_doc = tmp_path / label
        invalid_doc.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Failed to load configuration"):
            load_yaml_model(invalid_doc, RegionsManifest)

    # Duplicate region_id and reserved "__sentinel__" must be rejected
    dup_regions = tmp_path / "dup_regions.yaml"
    region_block = "\n".join(
        [
            "  - region_id: cerrado_matopiba",
            "    display_name: Cerrado",
            "    bbox: {west: -50.0, south: -18.0, east: -42.0, north: -4.0}",
            "    timezone_iana: America/Sao_Paulo",
            "    fire_season_months: [8, 9, 10]",
        ]
    )
    dup_regions.write_text(f"regions:\n{region_block}\n{region_block}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Duplicate region_id"):
        load_yaml_model(dup_regions, RegionsManifest)

    sentinel_regions = tmp_path / "sentinel_regions.yaml"
    sentinel_regions.write_text(
        "regions:\n" + region_block.replace("cerrado_matopiba", "__sentinel__") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="__sentinel__"):
        load_yaml_model(sentinel_regions, RegionsManifest)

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
