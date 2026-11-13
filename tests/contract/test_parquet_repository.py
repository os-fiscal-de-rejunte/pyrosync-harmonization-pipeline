"""Contract tests for AtomicPartitionedParquetRepository ACID staging, scan, and rollback."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    GOLD_DIM_DATE_ARROW_SCHEMA,
)
from pyrosync.domain.exceptions import DatasetNotInitializedError, SchemaContractViolationError
from pyrosync.infrastructure.persistence import parquet_repository
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
    format_hive_relpath,
)


def _sample_bronze_firms_lf(month: int, ingestion_id: str = "ing-1") -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "region_id": ["cerrado_matopiba"],
            "year": [2025],
            "month": [month],
            "latitude": [-10.25],
            "longitude": [-45.50],
            "bright_mir_raw_k": [325.5],
            "bright_tir_raw_k": [296.0],
            "scan": [1.0],
            "track": [1.0],
            "acq_date": [f"2025-{month:02d}-15"],
            "acq_time": ["1630"],
            "satellite": ["T"],
            "instrument": ["MODIS"],
            "confidence_raw": ["85"],
            "version": ["6.1"],
            "frp": [18.4],
            "daynight": ["D"],
            "type_raw": [0],
            "ingestion_id": [ingestion_id],
            "ingested_at_utc": [datetime(2025, month, 15, 17, 0, tzinfo=UTC)],
            "source_api": ["FIRMS"],
            "source_endpoint": ["api/area/csv"],
            "source_product": ["MODIS_SP"],
            "processing_tier": ["SP"],
            "partition_key": [f"region_id=cerrado_matopiba/year=2025/month={month}"],
            "payload_checksum_sha256": ["deadbeef" * 8],
            "raw_blob_uri": ["file:///tmp/blob.csv"],
        }
    ).lazy()


def test_scan_uninitialized_and_partitioned_roundtrip_dtypes(
    lakehouse_dirs: dict[str, Path],
) -> None:
    repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])

    with pytest.raises(DatasetNotInitializedError, match="No Parquet files"):
        repo.scan("bronze_firms_hotspots")

    empty_lf = repo.scan(
        "bronze_firms_hotspots",
        columns=["region_id", "year", "month", "frp"],
        filters=pl.col("year") == 2025,
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
    )
    assert empty_lf.collect_schema() == pl.Schema(
        {"region_id": pl.String, "year": pl.Int16, "month": pl.Int8, "frp": pl.Float32}
    )
    assert empty_lf.collect().height == 0

    rows = repo.write_partitioned_atomic(
        _sample_bronze_firms_lf(month=9),
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-001",
    )
    assert rows == 1
    leaf = (
        lakehouse_dirs["bronze"]
        / "bronze_firms_hotspots"
        / format_hive_relpath(["region_id", "year", "month"], ("cerrado_matopiba", 2025, 9))
    )
    assert leaf.is_dir()
    staging_root = lakehouse_dirs["bronze"] / "bronze_firms_hotspots" / ".staging"
    assert not staging_root.exists() or not list(staging_root.iterdir())

    scanned = repo.scan(
        "bronze_firms_hotspots",
        filters=(pl.col("year") == 2025) & (pl.col("month") == 9),
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
    ).collect()
    assert scanned.height == 1
    assert scanned.schema["year"] == pl.Int16
    assert scanned.schema["month"] == pl.Int8
    assert scanned.columns == list(BRONZE_FIRMS_ARROW_SCHEMA.names)


def test_unpartitioned_roundtrip_and_zero_row_sp_backfill_retirement(
    lakehouse_dirs: dict[str, Path],
) -> None:
    gold_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["gold"])
    dim_date_lf = pl.DataFrame(
        {
            "date_key": [-1, 20250915],
            "date_utc": [date(1970, 1, 1), date(2025, 9, 15)],
            "year": [1970, 2025],
            "month": [1, 9],
            "day": [1, 15],
            "day_of_year": [1, 258],
            "week_of_year": [1, 38],
            "quarter": [1, 3],
            "is_weekend": [False, False],
            "fire_season_phase": ["SENTINEL", "PEAK"],
        }
    ).lazy()
    written = gold_repo.write_partitioned_atomic(
        dim_date_lf,
        dataset_name="dim_date",
        partition_cols=[],
        expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA,
        run_id="run-dim-1",
    )
    assert written == 2
    assert (lakehouse_dirs["gold"] / "dim_date" / "data.parquet").is_file()
    assert (
        gold_repo.scan("dim_date", expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA)
        .collect()
        .height
        == 2
    )

    # Zero-row SP backfill retires stale NRT partition leaf cleanly
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    bronze_repo.write_partitioned_atomic(
        _sample_bronze_firms_lf(month=9, ingestion_id="nrt-only"),
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-nrt",
    )
    empty_sp_lf = _sample_bronze_firms_lf(month=9).limit(0)
    retired_rows = bronze_repo.write_partitioned_atomic(
        empty_sp_lf,
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-sp-empty",
        replace_partitions=True,
        target_partitions=[("cerrado_matopiba", 2025, 9)],
    )
    assert retired_rows == 0
    assert (
        bronze_repo.scan("bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA)
        .collect()
        .height
        == 0
    )


def test_schema_contract_violation_cleans_staging_without_touching_live_leaf(
    lakehouse_dirs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_dtype_pq = tmp_path / "bad_dtype.parquet"
    pl.DataFrame({"date_key": ["not-an-int"], "year": [2025]}).write_parquet(bad_dtype_pq)
    with pytest.raises(SchemaContractViolationError, match="Schema mismatch"):
        parquet_repository._validate_staged_parquet_file(bad_dtype_pq, GOLD_DIM_DATE_ARROW_SCHEMA)

    bad_null_pq = tmp_path / "bad_null.parquet"
    pl.DataFrame(
        {
            "date_key": [None],
            "date_utc": [date(2025, 9, 15)],
            "year": pl.Series([2025], dtype=pl.Int16),
            "month": pl.Series([9], dtype=pl.Int8),
            "day": pl.Series([15], dtype=pl.Int8),
            "day_of_year": pl.Series([258], dtype=pl.Int16),
            "week_of_year": pl.Series([38], dtype=pl.Int8),
            "quarter": pl.Series([3], dtype=pl.Int8),
            "is_weekend": [False],
            "fire_season_phase": ["PEAK"],
        },
        schema={
            "date_key": pl.Int32,
            "date_utc": pl.Date,
            "year": pl.Int16,
            "month": pl.Int8,
            "day": pl.Int8,
            "day_of_year": pl.Int16,
            "week_of_year": pl.Int8,
            "quarter": pl.Int8,
            "is_weekend": pl.Boolean,
            "fire_season_phase": pl.String,
        },
    ).write_parquet(bad_null_pq)
    with pytest.raises(SchemaContractViolationError, match="contains nulls"):
        parquet_repository._validate_staged_parquet_file(bad_null_pq, GOLD_DIM_DATE_ARROW_SCHEMA)

    repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    repo.write_partitioned_atomic(
        _sample_bronze_firms_lf(month=8, ingestion_id="live-v1"),
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-live",
    )

    def _raise_violation(pq_file: Path, non_part_expected: object) -> int:
        raise SchemaContractViolationError(f"Injected mismatch for {pq_file}")

    monkeypatch.setattr(parquet_repository, "_validate_staged_parquet_file", _raise_violation)
    with pytest.raises(SchemaContractViolationError, match="Injected mismatch"):
        repo.write_partitioned_atomic(
            _sample_bronze_firms_lf(month=8, ingestion_id="bad-v2"),
            dataset_name="bronze_firms_hotspots",
            partition_cols=["region_id", "year", "month"],
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="run-bad",
        )

    assert not (
        lakehouse_dirs["bronze"] / "bronze_firms_hotspots" / ".staging" / "run-bad"
    ).exists()
    live = repo.scan(
        "bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA
    ).collect()
    assert live["ingestion_id"].to_list() == ["live-v1"]


def test_multi_leaf_failure_triggers_reverse_rollback(
    lakehouse_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    initial = pl.concat(
        [
            _sample_bronze_firms_lf(8, "orig-8"),
            _sample_bronze_firms_lf(9, "orig-9"),
            _sample_bronze_firms_lf(10, "orig-10"),
        ]
    )
    repo.write_partitioned_atomic(
        initial,
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-init",
    )

    real_replace = os.replace
    promotion_calls = 0

    def _fail_second_promotion(src: Path | str, dst: Path | str) -> None:
        nonlocal promotion_calls
        if ".staging" in Path(src).parts:
            promotion_calls += 1
            if promotion_calls == 2:
                raise OSError("Simulated crash on second leaf promotion")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_promotion)

    two_leaf_update = pl.concat(
        [_sample_bronze_firms_lf(8, "new-8"), _sample_bronze_firms_lf(9, "new-9")]
    )
    with pytest.raises(OSError, match="Simulated crash"):
        repo.write_partitioned_atomic(
            two_leaf_update,
            dataset_name="bronze_firms_hotspots",
            partition_cols=["region_id", "year", "month"],
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="run-fail-two-leaves",
            replace_partitions=True,
            target_partitions=[
                ("cerrado_matopiba", 2025, 8),
                ("cerrado_matopiba", 2025, 9),
                ("cerrado_matopiba", 2025, 10),
            ],
        )

    restored = (
        repo.scan("bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA)
        .sort("month")
        .collect()
    )
    assert restored["month"].to_list() == [8, 9, 10]
    assert restored["ingestion_id"].to_list() == ["orig-8", "orig-9", "orig-10"]


def test_non_nullable_partition_and_data_nulls_raise_without_clobbering_live(
    lakehouse_dirs: dict[str, Path],
) -> None:
    repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    repo.write_partitioned_atomic(
        _sample_bronze_firms_lf(month=8, ingestion_id="live-v1"),
        dataset_name="bronze_firms_hotspots",
        partition_cols=["region_id", "year", "month"],
        expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
        run_id="run-live",
    )

    null_lat_lf = _sample_bronze_firms_lf(month=8, ingestion_id="bad-lat").with_columns(
        pl.lit(None, dtype=pl.Float64).alias("latitude")
    )
    with pytest.raises(SchemaContractViolationError, match="latitude.*contains nulls"):
        repo.write_partitioned_atomic(
            null_lat_lf,
            dataset_name="bronze_firms_hotspots",
            partition_cols=["region_id", "year", "month"],
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="run-null-lat",
        )

    null_year_lf = _sample_bronze_firms_lf(month=8, ingestion_id="bad-year").with_columns(
        pl.lit(None, dtype=pl.Int32).alias("year")
    )
    with pytest.raises(
        SchemaContractViolationError, match="partition column 'year' contains nulls"
    ):
        repo.write_partitioned_atomic(
            null_year_lf,
            dataset_name="bronze_firms_hotspots",
            partition_cols=["region_id", "year", "month"],
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="run-null-year",
            replace_partitions=True,
            target_partitions=[("cerrado_matopiba", 2025, 8)],
        )

    dataset_root = lakehouse_dirs["bronze"] / "bronze_firms_hotspots"
    assert list((dataset_root / ".staging").iterdir()) == []
    assert list((dataset_root / ".trash").iterdir()) == []
    live = repo.scan(
        "bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA
    ).collect()
    assert live["ingestion_id"].to_list() == ["live-v1"]


def test_append_mode_guard_and_multi_batch_same_run_id(
    lakehouse_dirs: dict[str, Path],
) -> None:
    repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])

    empty_dim = pl.DataFrame(
        {
            "date_key": [20250915],
            "date_utc": [date(2025, 9, 15)],
            "year": [2025],
            "month": [9],
            "day": [15],
            "day_of_year": [258],
            "week_of_year": [38],
            "quarter": [3],
            "is_weekend": [False],
            "fire_season_phase": ["PEAK"],
        }
    ).lazy()
    with pytest.raises(
        ValueError, match="replace_partitions=False is not supported for unpartitioned datasets"
    ):
        repo.write_partitioned_atomic(
            empty_dim,
            dataset_name="dim_date",
            partition_cols=[],
            expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA,
            run_id="run-invalid-append",
            replace_partitions=False,
        )

    for batch_id in ("b1", "b2", "b3"):
        repo.write_partitioned_atomic(
            _sample_bronze_firms_lf(month=9, ingestion_id=batch_id),
            dataset_name="bronze_firms_hotspots",
            partition_cols=["region_id", "year", "month"],
            expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="same-run",
            replace_partitions=False,
        )

    scanned = repo.scan(
        "bronze_firms_hotspots", expected_arrow_schema=BRONZE_FIRMS_ARROW_SCHEMA
    ).collect()
    assert sorted(scanned["ingestion_id"].to_list()) == ["b1", "b2", "b3"]
