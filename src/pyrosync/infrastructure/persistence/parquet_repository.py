"""Crash-safe atomic Hive-partitioned Parquet repository backed by Polars streaming."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from pyrosync.domain.contracts.arrow_schemas import arrow_schema_to_polars
from pyrosync.domain.exceptions import DatasetNotInitializedError, SchemaContractViolationError
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort


def format_hive_relpath(partition_cols: Sequence[str], part_tuple: Sequence[str | int]) -> Path:
    """Formats Hive partition leaf path (e.g. year=2025/month=9)."""
    if not partition_cols:
        raise ValueError("partition_cols must be non-empty when formatting Hive relative path")
    return Path(*[f"{col}={val}" for col, val in zip(partition_cols, part_tuple, strict=True)])


def parse_hive_relpath(
    rel_leaf: Path,
    partition_cols: Sequence[str],
    expected_arrow_schema: pa.Schema,
) -> tuple[str | int, ...]:
    """Parses a Hive partition directory relative path into typed partition values."""
    values: list[str | int] = []
    for col_name, part in zip(partition_cols, rel_leaf.parts, strict=True):
        prefix = f"{col_name}="
        if not part.startswith(prefix):
            raise SchemaContractViolationError(
                f"Unexpected Hive partition segment {part!r} for column {col_name!r}"
            )
        raw_val = part[len(prefix) :]
        field_type = expected_arrow_schema.field(col_name).type
        values.append(int(raw_val) if pa.types.is_integer(field_type) else raw_val)
    return tuple(values)


def _normalize_arrow_type(dt: pa.DataType) -> pa.DataType:
    if pa.types.is_large_string(dt):
        return pa.string()
    if pa.types.is_large_binary(dt):
        return pa.binary()
    if pa.types.is_large_list(dt) and hasattr(dt, "value_type"):
        return pa.list_(_normalize_arrow_type(dt.value_type))
    return dt


def _normalize_arrow_schema(schema: pa.Schema) -> pa.Schema:
    return pa.schema(
        [pa.field(f.name, _normalize_arrow_type(f.type), nullable=True) for f in schema]
    )


def _validate_staged_parquet_file(pq_file: Path, non_part_expected: pa.Schema) -> int:
    """Validates staged Parquet schema & non-null stats while closing file handles promptly."""
    expected_norm = _normalize_arrow_schema(non_part_expected)
    non_null_cols = {f.name for f in non_part_expected if not f.nullable}
    with pq.ParquetFile(pq_file, memory_map=False) as pf:
        actual_norm = _normalize_arrow_schema(pf.schema_arrow)
        if not actual_norm.equals(expected_norm, check_metadata=False):
            raise SchemaContractViolationError(
                f"Schema mismatch in {pq_file}: actual={pf.schema_arrow}, "
                f"expected={non_part_expected}"
            )
        meta = pf.metadata
        for rg_idx in range(meta.num_row_groups):
            rg = meta.row_group(rg_idx)
            for col_idx in range(rg.num_columns):
                col_meta = rg.column(col_idx)
                col_name = col_meta.path_in_schema
                if (
                    col_name in non_null_cols
                    and col_meta.is_stats_set
                    and col_meta.statistics.null_count is not None
                    and col_meta.statistics.null_count > 0
                ):
                    raise SchemaContractViolationError(
                        f"Non-nullable column '{col_name}' contains nulls in {pq_file}"
                    )
        return int(meta.num_rows)


class AtomicPartitionedParquetRepository(PartitionedParquetRepositoryPort):
    """ACID staging/promotion Hive-partitioned Parquet repository with multi-leaf rollback."""

    def __init__(self, base_layer_dir: Path) -> None:
        self._base_dir = base_layer_dir

    def scan(
        self,
        dataset_name: str,
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        dataset_dir = self._base_dir / dataset_name
        data_files = (
            [
                str(p)
                for p in sorted(dataset_dir.rglob("*.parquet"))
                if ".staging" not in p.parts and ".trash" not in p.parts
            ]
            if dataset_dir.exists()
            else []
        )
        return self._scan_files(
            dataset_dir=dataset_dir,
            data_files=data_files,
            columns=columns,
            filters=filters,
            expected_arrow_schema=expected_arrow_schema,
        )

    def scan_partitions(
        self,
        dataset_name: str,
        partition_cols: Sequence[str],
        partitions: Sequence[tuple[str | int, ...]],
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        if not partition_cols:
            return self.scan(
                dataset_name=dataset_name,
                columns=columns,
                filters=filters,
                expected_arrow_schema=expected_arrow_schema,
            )
        dataset_dir = self._base_dir / dataset_name
        data_files: list[str] = []
        if dataset_dir.exists():
            seen_leaves: set[Path] = set()
            for part_tuple in partitions:
                leaf_dir = dataset_dir / format_hive_relpath(partition_cols, part_tuple)
                if leaf_dir in seen_leaves or not leaf_dir.exists():
                    continue
                seen_leaves.add(leaf_dir)
                data_files.extend(str(p) for p in sorted(leaf_dir.glob("*.parquet")))
        return self._scan_files(
            dataset_dir=dataset_dir,
            data_files=data_files,
            columns=columns,
            filters=filters,
            expected_arrow_schema=expected_arrow_schema,
        )

    def _scan_files(
        self,
        *,
        dataset_dir: Path,
        data_files: list[str],
        columns: Sequence[str] | None,
        filters: pl.Expr | None,
        expected_arrow_schema: pa.Schema | None,
    ) -> pl.LazyFrame:
        if not data_files:
            if expected_arrow_schema is not None:
                empty_lf = pl.LazyFrame(schema=arrow_schema_to_polars(expected_arrow_schema))
                if filters is not None:
                    empty_lf = empty_lf.filter(filters)
                return empty_lf.select(list(columns)) if columns is not None else empty_lf
            raise DatasetNotInitializedError(f"No Parquet files under {dataset_dir}")

        hive_schema = (
            dict(arrow_schema_to_polars(expected_arrow_schema))
            if expected_arrow_schema is not None
            else None
        )
        lf = pl.scan_parquet(data_files, hive_partitioning=True, hive_schema=hive_schema)
        if filters is not None:
            lf = lf.filter(filters)
        if columns is not None:
            lf = lf.select(list(columns))
        elif expected_arrow_schema is not None:
            lf = lf.select(list(expected_arrow_schema.names))
        return lf

    def write_partitioned_atomic(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> int:
        total_rows, _ = self.write_partitioned_atomic_tracked(
            lf=lf,
            dataset_name=dataset_name,
            partition_cols=partition_cols,
            expected_arrow_schema=expected_arrow_schema,
            run_id=run_id,
            replace_partitions=replace_partitions,
            target_partitions=target_partitions,
        )
        return total_rows

    def write_partitioned_atomic_tracked(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> tuple[int, tuple[tuple[str | int, ...], ...]]:
        """Atomically writes Parquet and returns (total_rows, touched_or_retired_partitions)."""
        if not replace_partitions and not partition_cols:
            raise ValueError("replace_partitions=False is not supported for unpartitioned datasets")

        dataset_dir = self._base_dir / dataset_name
        staging_dir = dataset_dir / ".staging" / run_id
        trash_dir = dataset_dir / ".trash" / run_id
        shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.rmtree(trash_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        trash_dir.mkdir(parents=True, exist_ok=True)

        polars_schema = arrow_schema_to_polars(expected_arrow_schema)
        aligned_lf = lf.select(list(polars_schema.names())).cast(polars_schema)

        staged_files: list[Path] = []
        total_rows = 0
        touched_partitions: set[tuple[str | int, ...]] = set()
        if partition_cols and replace_partitions and target_partitions is not None:
            touched_partitions.update(tuple(pt) for pt in target_partitions)

        try:
            is_empty = aligned_lf.limit(1).collect(engine="streaming").is_empty()
            if not is_empty:
                part_col_set = set(partition_cols)
                non_null_part_cols = [
                    f.name
                    for f in expected_arrow_schema
                    if not f.nullable and f.name in part_col_set
                ]
                if non_null_part_cols:
                    part_nulls = aligned_lf.select(
                        [pl.col(col).null_count().alias(col) for col in non_null_part_cols]
                    ).collect(engine="streaming")
                    for col_name in non_null_part_cols:
                        if int(part_nulls[col_name][0]) > 0:
                            raise SchemaContractViolationError(
                                f"Non-nullable partition column '{col_name}' "
                                f"contains nulls in {dataset_name}"
                            )

                if partition_cols:
                    aligned_lf.sink_parquet(
                        pl.PartitionBy(
                            base_path=staging_dir,
                            key=list(partition_cols),
                            include_key=False,
                        ),
                        compression="zstd",
                        compression_level=3,
                        mkdir=True,
                        engine="streaming",
                    )
                else:
                    aligned_lf.sink_parquet(
                        staging_dir / "data.parquet",
                        compression="zstd",
                        compression_level=3,
                        mkdir=True,
                        engine="streaming",
                    )
                staged_files = sorted(staging_dir.rglob("*.parquet"))
                if partition_cols:
                    for leaf_dir in {p.parent for p in staged_files}:
                        touched_partitions.add(
                            parse_hive_relpath(
                                leaf_dir.relative_to(staging_dir),
                                partition_cols,
                                expected_arrow_schema,
                            )
                        )
                non_part_expected = pa.schema(
                    [f for f in expected_arrow_schema if f.name not in part_col_set]
                )
                for pq_file in staged_files:
                    total_rows += _validate_staged_parquet_file(pq_file, non_part_expected)

            self._commit_staged(
                dataset_dir=dataset_dir,
                staging_dir=staging_dir,
                trash_dir=trash_dir,
                partition_cols=partition_cols,
                staged_files=staged_files,
                run_id=run_id,
                replace_partitions=replace_partitions,
                target_partitions=target_partitions,
            )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(trash_dir, ignore_errors=True)

        ordered_partitions = tuple(
            sorted(touched_partitions, key=lambda pt: tuple(str(v) for v in pt))
        )
        return total_rows, ordered_partitions

    def _commit_staged(
        self,
        *,
        dataset_dir: Path,
        staging_dir: Path,
        trash_dir: Path,
        partition_cols: Sequence[str],
        staged_files: list[Path],
        run_id: str,
        replace_partitions: bool,
        target_partitions: Sequence[tuple[str | int, ...]] | None,
    ) -> None:
        if not partition_cols:
            leaves_to_retire = {dataset_dir / "data.parquet"}
            staged_items = [staging_dir / "data.parquet"] if staged_files else []
        else:
            staged_leaves = {p.parent for p in staged_files}
            leaves_to_retire = {dataset_dir / s.relative_to(staging_dir) for s in staged_leaves}
            if replace_partitions and target_partitions is not None:
                leaves_to_retire |= {
                    dataset_dir / format_hive_relpath(partition_cols, pt)
                    for pt in target_partitions
                }
            staged_items = sorted(staged_leaves)

        retired_map: dict[Path, Path] = {}
        promoted: list[Path] = []
        batch_token = uuid.uuid4().hex[:8]
        try:
            if replace_partitions:
                for target_item in sorted(leaves_to_retire):
                    if target_item.exists():
                        rel = target_item.relative_to(dataset_dir)
                        trash_item = trash_dir / rel
                        if trash_item.exists():
                            shutil.rmtree(
                                trash_item
                            ) if trash_item.is_dir() else trash_item.unlink()
                        trash_item.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(target_item, trash_item)
                        retired_map[target_item] = trash_item

            for staged_item in staged_items:
                rel = staged_item.relative_to(staging_dir)
                target_item = dataset_dir / rel
                if not replace_partitions and target_item.exists() and target_item.is_dir():
                    for pq_file in sorted(staged_item.glob("*.parquet")):
                        dest_file = target_item / f"{run_id}_{batch_token}_{pq_file.name}"
                        os.replace(pq_file, dest_file)
                        promoted.append(dest_file)
                else:
                    target_item.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_item, target_item)
                    promoted.append(target_item)
        except Exception:
            for new_item in reversed(promoted):
                if new_item.exists():
                    shutil.rmtree(
                        new_item, ignore_errors=True
                    ) if new_item.is_dir() else new_item.unlink()
            for orig_target, trash_item in reversed(list(retired_map.items())):
                if trash_item.exists():
                    orig_target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(trash_item, orig_target)
            raise
