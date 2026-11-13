"""Gold harmonization strategy and mart builder ports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import polars as pl


class SpatialGridStrategyPort(ABC):
    """Port for discrete spatial grid assignment and density enrichment."""

    @abstractmethod
    def enrich_grid(
        self,
        detections_lf: pl.LazyFrame,
        h3_resolution: int,
        sub_h3_resolution: int,
    ) -> pl.LazyFrame:
        """Assigns H3 cell keys and footprint-normalized density columns."""


class FireEventClusteringStrategyPort(ABC):
    """Port for wildfire event clustering returning detections + touched event keys."""

    @abstractmethod
    def cluster_events(
        self,
        detections_lf: pl.LazyFrame,
        halo_lf: pl.LazyFrame,
        region_id: str,
        year: int,
        month: int,
        prior_committed_events_lf: pl.LazyFrame | None = None,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """Returns (detections_with_fire_event_key_lf, touched_keys_lf[fire_event_key])."""


class TemporalReconciliationStrategy(ABC):
    """Port for SP-over-NRT temporal superseding."""

    @abstractmethod
    def reconcile_sp_and_nrt(
        self, detections_lf: pl.LazyFrame, sp_confirmed_cutoffs: dict[str, date]
    ) -> pl.LazyFrame:
        """Supersedes NRT partitions with confirmed SP detections."""


class FrpCalibrationStrategy(ABC):
    """Port for cross-sensor FRP calibration and MODIS-equivalent MDL flagging."""

    @abstractmethod
    def calibrate_frp(self, detections_lf: pl.LazyFrame) -> pl.LazyFrame:
        """Applies cross-sensor FRP calibration and MODIS-equivalent MDL flag."""


class GoldMartBuilderPort(ABC):
    """Port for building Gold Star/Snowflake partitions atomically."""

    @abstractmethod
    def build_partition(
        self,
        region_id: str,
        year: int,
        month: int,
        sp_cutoffs: dict[str, date],
        effective_cutoff_date: date,
        run_id: str,
    ) -> tuple[int, int]:
        """Builds Gold facts and dim_fire_event for a single partition."""
