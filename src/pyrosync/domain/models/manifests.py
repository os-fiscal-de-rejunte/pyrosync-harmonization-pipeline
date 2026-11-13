"""Batch, reconciliation, and quarantine manifest domain objects."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI


@dataclass(frozen=True, slots=True)
class BronzeBatchManifest:
    """Audit record for a single committed Bronze extraction partition."""

    unit_key: str
    source_api: SourceAPI
    region_id: str
    partition_key: str
    processing_tier: ProcessingTier
    row_count: int
    payload_checksum_sha256: str
    committed_at_utc: datetime


@dataclass(frozen=True, slots=True)
class ReconciliationPlan:
    """Computed SP vs. NRT replacement windows per sensor family."""

    region_id: str
    sensor_family: SensorFamily
    sp_confirmed_cutoff: date
    target_months: tuple[tuple[int, int], ...]
    effective_cutoff_date: date


@dataclass(frozen=True, slots=True)
class QuarantineReport:
    """Summary of records diverted into dead-letter quarantine."""

    dataset_name: str
    run_id: str
    quarantined_rows: int
    reason_counts: dict[str, int]
