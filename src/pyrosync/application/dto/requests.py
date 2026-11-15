"""Validated application request DTOs for Bronze, Silver, Gold, and full pipeline runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from pyrosync.domain.models.enums import SourceAPI


def _validate_date_range(start_date: date, end_date: date) -> None:
    if start_date > end_date:
        raise ValueError(f"start_date {start_date} must not exceed end_date {end_date}")


@dataclass(frozen=True, slots=True)
class IngestRequest:
    """Request parameters for Bronze ingestion across configured shards and NASA APIs."""

    start_date: date
    end_date: date
    shard_ids: tuple[str, ...] = ()
    source_apis: tuple[SourceAPI, ...] = ()
    include_static: bool = True
    force_reingest_sp: bool = False
    global_fanout: bool = False
    run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_date_range(self.start_date, self.end_date)


@dataclass(frozen=True, slots=True)
class CleanRequest:
    """Request parameters for Silver validation, standardization, and quarantine routing."""

    start_date: date
    end_date: date
    shard_ids: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_date_range(self.start_date, self.end_date)


@dataclass(frozen=True, slots=True)
class HarmonizeRequest:
    """Request parameters for Gold Star/Snowflake mart construction."""

    start_date: date
    end_date: date
    shard_ids: tuple[str, ...] = ()
    effective_cutoff_date: date | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_date_range(self.start_date, self.end_date)


@dataclass(frozen=True, slots=True)
class ReconcileSPRequest:
    """Request parameters for incremental SP-over-NRT backfill reconciliation."""

    shard_ids: tuple[str, ...] = ()
    lookback_days: int = 120
    as_of_date: date | None = None
    global_fanout: bool = False
    run_id: str | None = None

    def __post_init__(self) -> None:
        if self.lookback_days < 1:
            raise ValueError(f"lookback_days must be >= 1, got {self.lookback_days}")


@dataclass(frozen=True, slots=True)
class RunPipelineRequest:
    """End-to-end Bronze -> Silver -> Gold Medallion execution request."""

    start_date: date
    end_date: date
    shard_ids: tuple[str, ...] = ()
    source_apis: tuple[SourceAPI, ...] = ()
    include_static: bool = True
    fail_fast: bool = False
    effective_cutoff_date: date | None = None
    global_fanout: bool = False
    run_id: str | None = None

    def __post_init__(self) -> None:
        _validate_date_range(self.start_date, self.end_date)
