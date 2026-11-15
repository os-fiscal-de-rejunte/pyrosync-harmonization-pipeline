"""Contract tests for Arrow schemas, safe hashing, lazy validation, DIP isolation, and YAML."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from pyrosync.domain.contracts.arrow_schemas import (
    DATASET_SCHEMAS,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    arrow_schema_to_polars,
    assert_non_nullable_expressions,
    safe_positive_int64_hash,
)
from pyrosync.domain.contracts.gold_contracts import (
    GOLD_DIMENSION_PKS,
    find_orphaned_foreign_keys,
    has_unique_primary_key,
)
from pyrosync.domain.contracts.raw_contracts import BronzeFirmsContract
from pyrosync.domain.contracts.validation import split_valid_and_quarantine
from pyrosync.domain.exceptions import SchemaDriftError


def test_all_23_dataset_arrow_schemas_convert_to_polars() -> None:
    expected_datasets = {
        "bronze_firms_hotspots",
        "bronze_power_daily",
        "bronze_ornl_modis_subsets",
        "bronze_cmr_viirs_granules",
        "bronze_compact_mask_cells",
        "bronze_appeears_rasters",
        "silver_firms_detections",
        "silver_observation_masks",
        "silver_meteorology_daily",
        "silver_land_context",
        "fact_fire_detections",
        "fact_grid_daily_fire_state",
        "dim_date",
        "dim_h3_cell",
        "dim_merra2_grid",
        "dim_sensor",
        "dim_observation_mask",
        "dim_weather",
        "dim_vegetation_land",
        "dim_fire_event",
        "ml_grid_daily_features",
        "ml_training_samples",
        "ml_hotspot_forecasts",
    }
    assert set(DATASET_SCHEMAS) == expected_datasets
    for schema in DATASET_SCHEMAS.values():
        polars_schema = arrow_schema_to_polars(schema)
        assert list(polars_schema.names()) == list(schema.names)
        assert len(assert_non_nullable_expressions(schema)) > 0

    assert GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA.field("fire_event_key").nullable is False
    assert len(GOLD_DIMENSION_PKS) == 8


def test_safe_positive_int64_hash_zero_overflow_across_uint64_range() -> None:
    boundary_values = [
        0,
        1,
        (1 << 31) - 1,
        (1 << 62),
        (1 << 63) - 1,
        (1 << 63),
        (1 << 63) + 123456789,
        (1 << 64) - 1,
    ]
    lf = pl.LazyFrame(
        {
            "u": pl.Series(boundary_values + list(range(10_000, 15_000)), dtype=pl.UInt64),
            "lat": pl.Series([-10.5] * (len(boundary_values) + 5_000), dtype=pl.Float64),
        }
    )
    out = lf.select(safe_positive_int64_hash(pl.struct(["u", "lat"])).alias("k")).collect()
    assert out.schema["k"] == pl.Int64
    assert int(out["k"].min()) >= 1  # type: ignore[arg-type]
    assert int(out["k"].max()) <= (1 << 63) - 1  # type: ignore[arg-type]
    assert out.filter(pl.col("k") == -1).height == 0


def test_split_valid_and_quarantine_lazy_drift_and_coercion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_collect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("split_valid_and_quarantine must NEVER invoke .collect()")

    monkeypatch.setattr(pl.LazyFrame, "collect", _forbid_collect)

    # 1. Missing required column raises SchemaDriftError
    missing_lf = pl.LazyFrame({"shard_id": ["81817ffffffffff"]})
    with pytest.raises(SchemaDriftError, match="Missing required column"):
        split_valid_and_quarantine(missing_lf, {}, schema_model=BronzeFirmsContract)

    # 2. Incompatible dtype raises SchemaDriftError
    base_data = {
        "shard_id": ["81817ffffffffff", "81817ffffffffff", "81817ffffffffff"],
        "year": pl.Series([2025, 2025, 2025], dtype=pl.Int16),
        "month": pl.Series([9, 9, 9], dtype=pl.Int8),
        "latitude": ["-10.2", "bad_lat", "-11.0"],
        "longitude": [-45.0, -45.1, -45.2],
        "bright_mir_raw_k": pl.Series([320.0, 325.0, 330.0], dtype=pl.Float32),
        "bright_tir_raw_k": pl.Series([295.0, 296.0, 297.0], dtype=pl.Float32),
        "scan": pl.Series([1.0, 1.0, 1.0], dtype=pl.Float32),
        "track": pl.Series([1.0, 1.0, 1.0], dtype=pl.Float32),
        "acq_date": ["2025-09-15", "2025-09-15", "2025-09-15"],
        "acq_time": ["1630", "1630", "1630"],
        "satellite": ["T", "T", "T"],
        "instrument": ["MODIS", "MODIS", "MODIS"],
        "confidence_raw": ["85", "80", "90"],
        "version": ["6.1", "6.1", "6.1"],
        "frp": pl.Series([12.0, 15.0, -5.0], dtype=pl.Float32),
        "daynight": ["D", "D", "D"],
        "type_raw": pl.Series([0, 0, 0], dtype=pl.Int8),
    }
    bad_type_lf = pl.LazyFrame({**base_data, "latitude": [True, False, True]})
    with pytest.raises(SchemaDriftError, match="Incompatible dtype"):
        split_valid_and_quarantine(bad_type_lf, {}, schema_model=BronzeFirmsContract)

    # 3. Coercible Utf8 -> Float64 routes unparseable value + rule violation lazily
    coercible_lf = pl.LazyFrame(base_data)
    valid_lf, quarantine_lf = split_valid_and_quarantine(
        coercible_lf,
        rules={"non_negative_frp": pl.col("frp") >= 0.0},
        schema_model=BronzeFirmsContract,
    )

    # Empty rules edge case must also stay lazy and valid
    empty_valid_lf, empty_q_lf = split_valid_and_quarantine(pl.LazyFrame({"x": [1]}), rules={})
    assert empty_valid_lf.collect_schema().names() == ["x"]
    assert "quarantine_reason" in empty_q_lf.collect_schema().names()

    # 4. All-None nullable column (pl.Null) casts lazily to target dtype; non-nullable fails
    nrt_all_null_type_lf = pl.LazyFrame({**base_data, "type_raw": [None, None, None]})
    assert nrt_all_null_type_lf.collect_schema()["type_raw"] == pl.Null()
    nrt_valid_lf, nrt_q_lf = split_valid_and_quarantine(
        nrt_all_null_type_lf,
        rules={"non_negative_frp": pl.col("frp") >= 0.0},
        schema_model=BronzeFirmsContract,
    )
    assert nrt_valid_lf.collect_schema()["type_raw"] == pl.Int8()
    assert nrt_q_lf.collect_schema()["type_raw"] == pl.Int8()

    bad_all_null_non_null_lf = pl.LazyFrame({**base_data, "frp": [None, None, None]})
    with pytest.raises(SchemaDriftError, match="Incompatible dtype"):
        split_valid_and_quarantine(bad_all_null_non_null_lf, {}, schema_model=BronzeFirmsContract)

    monkeypatch.undo()
    valid_df = valid_lf.collect()
    q_df = quarantine_lf.collect()
    assert valid_df.height == 1
    assert valid_df["latitude"][0] == pytest.approx(-10.2)
    assert q_df.height == 2
    reasons = set(q_df["quarantine_reason"].to_list())
    assert any("dtype_coercion_failed:latitude" in r for r in reasons)
    assert "non_negative_frp" in reasons

    nrt_valid_df = nrt_valid_lf.collect()
    assert nrt_valid_df.height == 1
    assert nrt_valid_df["type_raw"].to_list() == [None]
    assert nrt_q_lf.collect().height == 2


def test_gold_contract_pk_and_fk_helpers() -> None:
    dim_df = pl.DataFrame({"date_key": [-1, 20250915]})
    assert has_unique_primary_key(dim_df, "date_key")
    dup_df = pl.DataFrame({"date_key": [-1, -1]})
    assert not has_unique_primary_key(dup_df, "date_key")

    fact_lf = pl.LazyFrame({"date_key": [20250915, 20250999]})
    orphans = find_orphaned_foreign_keys(fact_lf, dim_df.lazy(), "date_key", "date_key")
    assert orphans["date_key"].to_list() == [20250999]


def test_domain_layer_zero_outbound_dependencies(repo_root: Path) -> None:
    domain_dir = repo_root / "src" / "pyrosync" / "domain"
    forbidden_roots = {
        "httpx",
        "sqlite3",
        "h5py",
        "netCDF4",
        "rasterio",
        "pandas",
        "typer",
        "structlog",
        "psycopg",
        "xarray",
        "zarr",
        "fsspec",
        "s3fs",
        "pystac_client",
        "planetary_computer",
        "duckdb",
        "pyhdf",
    }
    for py_file in domain_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_roots, f"{py_file} imports forbidden '{alias.name}'"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyrosync.application"), py_file
                assert not node.module.startswith("pyrosync.infrastructure"), py_file
                assert not node.module.startswith("pyrosync.cli"), py_file
                top = node.module.split(".")[0]
                assert top not in forbidden_roots, f"{py_file} imports forbidden '{node.module}'"


def test_src_zero_top_level_optional_dep_imports(repo_root: Path) -> None:
    optional_roots = {
        "xarray",
        "zarr",
        "fsspec",
        "s3fs",
        "pystac_client",
        "planetary_computer",
        "duckdb",
        "pyhdf",
    }
    src_dir = repo_root / "src" / "pyrosync"
    for py_file in src_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".")[0]
                    assert top not in optional_roots, (
                        f"{py_file} has top-level optional import '{alias.name}'"
                    )
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                top = stmt.module.split(".")[0]
                assert top not in optional_roots, (
                    f"{py_file} has top-level optional import '{stmt.module}'"
                )


def test_yaml_configs_load_with_approved_defaults(repo_root: Path) -> None:
    cfg_dir = repo_root / "configs"
    settings = yaml.safe_load((cfg_dir / "settings.yaml").read_text(encoding="utf-8"))
    shards = yaml.safe_load((cfg_dir / "shards.yaml").read_text(encoding="utf-8"))
    sensors = yaml.safe_load((cfg_dir / "sensors.yaml").read_text(encoding="utf-8"))
    harmonization = yaml.safe_load((cfg_dir / "harmonization.yaml").read_text(encoding="utf-8"))

    assert settings["viirs_mask_mode"] == "gridded_1km"
    assert shards["shard_resolution"] == 1
    assert shards["grid_resolution"] == 6
    assert list(shards["aoi_presets"].keys()) == [
        "cerrado_matopiba",
        "pantanal_basin",
        "california_sierra",
    ]
    for preset_id, preset in shards["aoi_presets"].items():
        if "geojson_polygon" in preset and preset["geojson_polygon"] is not None:
            ring = preset["geojson_polygon"]["coordinates"][0]
            assert ring[0] == ring[-1], f"Preset {preset_id} GeoJSON ring is not closed"

    sensor_codes = {s["sensor_code"] for s in sensors["sensors"]}
    assert sensor_codes == {
        "MODIS_TERRA",
        "MODIS_AQUA",
        "VIIRS_SNPP",
        "VIIRS_NOAA20",
        "VIIRS_NOAA21",
    }
    assert harmonization["spatial_strategy"] == "st_dbscan"
    assert harmonization["sp_safety_lag_days"] == 2
    assert harmonization["merra2_reanalysis_lag_days"] == 3
    assert harmonization["modis_equiv_mdl_mw"] == 7.5
