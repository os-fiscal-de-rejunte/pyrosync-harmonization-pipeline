"""Application execution result, partition commit, and pipeline report DTOs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pyrosync.domain.models.value_objects import GoldBuildResult


@dataclass(frozen=True, slots=True)
class PartitionCommitResult:
    """Outcome for a single atomic Hive partition commit."""

    dataset_name: str
    partition_key: str
    rows_written: int
    quarantined_rows: int = 0
    is_sp_finalized: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class LayerExecutionSummary:
    """Aggregated execution statistics for one Medallion layer or reconciliation pass."""

    layer: str
    units_succeeded: int = 0
    units_failed: int = 0
    units_skipped: int = 0
    total_rows_written: int = 0
    total_quarantined_rows: int = 0
    duration_seconds: float = 0.0
    commits: tuple[PartitionCommitResult, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineRunReport:
    """Complete Medallion Bronze -> Silver -> Gold execution report."""

    run_id: str
    started_at_utc: datetime
    finished_at_utc: datetime
    bronze: LayerExecutionSummary
    silver: LayerExecutionSummary
    gold: LayerExecutionSummary
    errors: tuple[str, ...] = ()
    ml_features: LayerExecutionSummary | None = None

    @property
    def succeeded(self) -> bool:
        return (
            not self.errors
            and self.bronze.units_failed == 0
            and self.silver.units_failed == 0
            and self.gold.units_failed == 0
            and (self.ml_features is None or self.ml_features.units_failed == 0)
        )


__all__ = [
    "GoldBuildResult",
    "LayerExecutionSummary",
    "PartitionCommitResult",
    "PipelineRunReport",
]
