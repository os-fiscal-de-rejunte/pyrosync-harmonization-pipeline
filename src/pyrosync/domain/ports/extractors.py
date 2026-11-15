"""Data extraction and availability ports for external NASA APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import polars as pl

from pyrosync.domain.models.entities import GlobalWorkUnit, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, IngestionAudit, SpatialTile


class DataExtractorPort(ABC):
    """Port implemented by each partitioned NASA API extractor."""

    @property
    @abstractmethod
    def source_api(self) -> SourceAPI:
        """Identifies the external NASA API handled by this extractor."""

    @abstractmethod
    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Extracts a single bounded space-time partition into Bronze LazyFrame + audit."""


class GlobalBatchExtractorPort(ABC):
    """Port implemented by global tile/band fan-out extractors emitting multi-shard LazyFrames."""

    @property
    @abstractmethod
    def source_api(self) -> SourceAPI:
        """Identifies the external NASA API handled by this global extractor."""

    @abstractmethod
    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Extracts one global work unit into a shard-tagged Bronze LazyFrame + audit."""


class DataAvailabilityPort(ABC):
    """Port for querying per-product SP availability boundaries (e.g. FIRMS)."""

    @abstractmethod
    async def fetch_sp_max_dates(self) -> dict[str, date]:
        """Returns mapping of source_product -> maximum available SP date."""
