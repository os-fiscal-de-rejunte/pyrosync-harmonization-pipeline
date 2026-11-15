"""Checkpoint, watermark, manifest, and async task ledger port."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from pyrosync.domain.models.entities import PartitionWatermark
from pyrosync.domain.models.enums import SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import PartitionScope


class CheckpointStorePort(ABC):
    """ACID state ledger port for watermarks, work units, manifests, and AppEEARS tasks."""

    @abstractmethod
    def get_work_unit_status(self, unit_key: str) -> WorkUnitStatus | None:
        """Returns the persisted work-unit status, or None if unseen."""

    @abstractmethod
    def upsert_work_unit(
        self,
        unit_key: str,
        source_api: SourceAPI,
        region_id: str,
        partition_key: str,
        status: WorkUnitStatus,
        *,
        external_job_id: str | None = None,
        payload_sha256: str | None = None,
        row_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Atomically inserts or updates a partitioned ingestion work unit."""

    @abstractmethod
    def get_watermark(
        self, sensor_family: SensorFamily, region_id: str
    ) -> PartitionWatermark | None:
        """Returns the persisted SP/NRT watermark for (sensor_family, region_id)."""

    @abstractmethod
    def upsert_watermark(self, watermark: PartitionWatermark) -> None:
        """Persists updated SP and NRT watermarks atomically."""

    @abstractmethod
    def record_partition_manifest(
        self,
        layer: str,
        dataset_name: str,
        scope: PartitionScope,
        manifest_hash: str,
        row_count: int,
        is_sp_finalized: bool,
    ) -> None:
        """Records committed partition metadata and SP finalization status."""

    @abstractmethod
    def is_partition_finalized(self, layer: str, dataset_name: str, scope: PartitionScope) -> bool:
        """Returns True when the target partition is already committed as finalized SP."""

    @abstractmethod
    def get_appeears_task(self, task_name: str) -> tuple[str, str] | None:
        """Returns (task_id, status) for an existing AppEEARS task_name, if recorded."""

    @abstractmethod
    def save_appeears_task(
        self,
        task_name: str,
        task_id: str,
        region_id: str,
        product_bundle: str,
        date_window: str,
        status: str,
    ) -> None:
        """Persists AppEEARS task_id immediately upon submission before polling."""


class TileCacheLedgerPort(ABC):
    """Segregated port for atomic tile granule deduplication and continental AppEEARS cursors."""

    @abstractmethod
    def has_tile_granule(self, tile_id: str, product: str, obs_date: date) -> bool:
        """Returns True when tile_granules records a completed granule for (tile, product, date)."""

    @abstractmethod
    def claim_tile_granule(
        self,
        tile_id: str,
        product: str,
        obs_date: date,
        source_uri: str,
        status: WorkUnitStatus,
    ) -> bool:
        """Atomically claims a tile granule; returns False if already claimed or completed."""

    @abstractmethod
    def mark_tile_granule_status(
        self,
        tile_id: str,
        product: str,
        obs_date: date,
        status: WorkUnitStatus,
        *,
        sha256: str | None = None,
        row_count: int = 0,
    ) -> None:
        """Updates tile_granules status, digest, and row count."""

    @abstractmethod
    def get_continental_appeears_task(
        self,
        continent_code: str,
        year: int,
        product: str,
    ) -> tuple[str, str] | None:
        """Returns (task_id, status) for a continental AppEEARS batch job, if recorded."""

    @abstractmethod
    def save_continental_appeears_task(
        self,
        continent_code: str,
        year: int,
        product: str,
        task_id: str,
        status: str,
    ) -> None:
        """Persists continental AppEEARS job submission cursor atomically."""
