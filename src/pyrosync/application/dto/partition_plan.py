"""Partitioned ingestion work-unit and execution plan DTOs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, SpatialTile


@dataclass(frozen=True, slots=True)
class PartitionWorkUnit:
    """Single API-bounded space-time extraction task targeting one Hive partition."""

    unit_key: str
    source_api: SourceAPI
    shard_id: str
    product: str
    tier: ProcessingTier
    window: DateWindow
    tile: SpatialTile | None
    partition_key: str
    target_dataset: str
    partition_tuple: tuple[str | int, ...]
    is_finalized_sp: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Planned extraction units and resolved temporal cutoffs."""

    units: tuple[PartitionWorkUnit, ...]
    sp_cutoffs_by_family: dict[SensorFamily, date]
    effective_cutoff_date: date
    skipped_finalized_count: int = 0

    @property
    def total_units(self) -> int:
        return len(self.units)


@dataclass(frozen=True, slots=True)
class GlobalExecutionPlan:
    """Planned deduplicated global fan-out batch units and resolved temporal cutoffs."""

    units: tuple[GlobalWorkUnit, ...]
    sp_cutoffs_by_family: dict[SensorFamily, date]
    effective_cutoff_date: date

    @property
    def total_units(self) -> int:
        return len(self.units)
