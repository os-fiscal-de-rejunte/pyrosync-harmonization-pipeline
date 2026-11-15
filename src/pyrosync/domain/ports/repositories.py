"""Persistence ports for partitioned Parquet lakehouse, quarantine, and raw blobs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl
import pyarrow as pa


class PartitionedParquetRepositoryPort(ABC):
    """Atomic Hive-partitioned Parquet repository port."""

    @abstractmethod
    def scan(
        self,
        dataset_name: str,
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        """Lazily scans Parquet partitions matching optional column projection and filters."""

    @abstractmethod
    def scan_partitions(
        self,
        dataset_name: str,
        partition_cols: Sequence[str],
        partitions: Sequence[tuple[str | int, ...]],
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        """Lazily scans only explicit Hive partition leaves without full directory traversal."""

    @abstractmethod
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
        """Atomically writes staged Parquet files and retires stale leaves cleanly."""


class QuarantineSinkPort(ABC):
    """Dead-letter persistence port for invalid or drift-quarantined rows."""

    @abstractmethod
    def write_quarantine(self, quarantine_lf: pl.LazyFrame, dataset_name: str, run_id: str) -> int:
        """Persists quarantined records lazily and returns quarantined row count."""


class RawBlobStorePort(ABC):
    """Immutable SHA-256 raw payload archive port."""

    @abstractmethod
    def put_bytes(self, relative_key: str, data: bytes) -> tuple[str, str]:
        """Stores bytes under raw_blobs and returns (uri, sha256_hex)."""

    @abstractmethod
    def put_file(self, relative_key: str, src_path: Path) -> tuple[str, str]:
        """Atomically archives a local file under raw_blobs and returns (uri, sha256_hex)."""

    @abstractmethod
    def verify_checksum(self, uri: str, expected_sha256: str) -> bool:
        """Verifies SHA-256 digest of a stored raw blob."""


class MedallionDatabaseSinkPort(ABC):
    """Database synchronization port mirroring Medallion datasets into SQL storage."""

    @abstractmethod
    def sync_dataset(
        self,
        dataset_name: str,
        arrow_schema: pa.Schema,
        partition_cols: Sequence[str],
        partition_tuples: Sequence[tuple[str | int, ...]] | None,
        lf: pl.LazyFrame,
    ) -> int:
        """Replaces touched/retired partitions (or full table) and returns rows synced."""

    @abstractmethod
    def close(self) -> None:
        """Closes underlying database connections cleanly."""


class HotTierSyncPolicyPort(ABC):
    """Policy governing bounded hot-tier SQL mirroring and schema projection."""

    @abstractmethod
    def should_sync_dataset(self, dataset_name: str, force_cold_sync: bool = False) -> bool:
        """Returns True if dataset_name belongs in hot SQL serving."""

    @abstractmethod
    def filter_hot_rows(
        self, dataset_name: str, lf: pl.LazyFrame, as_of_date: date
    ) -> pl.LazyFrame:
        """Filters rows to bounded hot serving window (active alerts / recent detections)."""

    @abstractmethod
    def project_hot_schema(self, dataset_name: str, arrow_schema: pa.Schema) -> pa.Schema:
        """Returns the target hot SQL Arrow schema for column-pruned sync."""

    @abstractmethod
    def ttl_cutoff_date(self, dataset_name: str, as_of_date: date) -> date | None:
        """Returns inclusive retention boundary for hot-tier TTL pruning, or None."""
