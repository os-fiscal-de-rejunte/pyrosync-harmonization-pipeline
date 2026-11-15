"""Unit & contract tests for planetary domain ports and partitioned scan_partitions."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pyarrow as pa
import pytest

from pyrosync.domain.exceptions import DatasetNotInitializedError
from pyrosync.domain.ports import (
    GlobalBatchExtractorPort,
    HotTierSyncPolicyPort,
    PartitionedParquetRepositoryPort,
    ShardRegistryPort,
    TileCacheLedgerPort,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import (
    MirroringPartitionedParquetRepository,
)


def test_new_planetary_ports_enforce_abc_contract() -> None:
    for port_cls in (
        ShardRegistryPort,
        GlobalBatchExtractorPort,
        TileCacheLedgerPort,
        HotTierSyncPolicyPort,
        PartitionedParquetRepositoryPort,
    ):
        with pytest.raises(TypeError):
            port_cls()  # type: ignore[abstract]

    class _IncompleteRepo(PartitionedParquetRepositoryPort):
        def scan(self, *args: Any, **kwargs: Any) -> pl.LazyFrame:
            return pl.LazyFrame()

        def write_partitioned_atomic(self, *args: Any, **kwargs: Any) -> int:
            return 0

    with pytest.raises(TypeError):
        _IncompleteRepo()  # type: ignore[abstract]


def test_domain_ports_have_zero_outbound_imports(repo_root: Path) -> None:
    ports_dir = repo_root / "src" / "pyrosync" / "domain" / "ports"
    for py_file in ports_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyrosync.application"), py_file
                assert not node.module.startswith("pyrosync.infrastructure"), py_file
                assert not node.module.startswith("pyrosync.cli"), py_file


def test_atomic_and_mirroring_repo_scan_partitions(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            pa.field("shard_id", pa.string(), nullable=False),
            pa.field("year", pa.int16(), nullable=False),
            pa.field("month", pa.int8(), nullable=False),
            pa.field("obs_count", pa.int32(), nullable=False),
            pa.field("obs_date", pa.date32(), nullable=False),
        ]
    )
    rows = pl.DataFrame(
        {
            "shard_id": ["81a8fffffffffff", "81a8fffffffffff", "81a9fffffffffff"],
            "year": [2025, 2025, 2025],
            "month": [8, 9, 9],
            "obs_count": [10, 20, 30],
            "obs_date": [
                datetime(2025, 8, 1, tzinfo=UTC).date(),
                datetime(2025, 9, 1, tzinfo=UTC).date(),
                datetime(2025, 9, 2, tzinfo=UTC).date(),
            ],
        }
    ).cast({"year": pl.Int16, "month": pl.Int8, "obs_count": pl.Int32})

    repo = AtomicPartitionedParquetRepository(tmp_path)
    repo.write_partitioned_atomic(
        rows.lazy(),
        dataset_name="sample_ds",
        partition_cols=("shard_id", "year", "month"),
        expected_arrow_schema=schema,
        run_id="run-1",
    )

    selected = repo.scan_partitions(
        "sample_ds",
        partition_cols=("shard_id", "year", "month"),
        partitions=[("81a8fffffffffff", 2025, 9)],
        expected_arrow_schema=schema,
    ).collect()
    assert selected.height == 1
    assert selected["obs_count"].to_list() == [20]

    filtered = repo.scan_partitions(
        "sample_ds",
        partition_cols=("shard_id", "year", "month"),
        partitions=[("81a8fffffffffff", 2025, 8), ("81a8fffffffffff", 2025, 9)],
        filters=pl.col("obs_date") >= date(2025, 9, 1),
        columns=("shard_id", "obs_count"),
        expected_arrow_schema=schema,
    ).collect()
    assert filtered.to_dicts() == [{"shard_id": "81a8fffffffffff", "obs_count": 20}]

    empty_df = repo.scan_partitions(
        "sample_ds",
        partition_cols=("shard_id", "year", "month"),
        partitions=[("81aafffffffffff", 2025, 1)],
        expected_arrow_schema=schema,
    ).collect()
    assert empty_df.is_empty()

    with pytest.raises(DatasetNotInitializedError):
        repo.scan_partitions(
            "sample_ds",
            partition_cols=("shard_id", "year", "month"),
            partitions=[("81aafffffffffff", 2025, 1)],
        )

    mock_sink = MagicMock()
    mirroring = MirroringPartitionedParquetRepository(inner=repo, db_sink=mock_sink)
    mirrored = mirroring.scan_partitions(
        "sample_ds",
        partition_cols=("shard_id", "year", "month"),
        partitions=[("81a9fffffffffff", 2025, 9)],
        expected_arrow_schema=schema,
    ).collect()
    assert mirrored["obs_count"].to_list() == [30]
