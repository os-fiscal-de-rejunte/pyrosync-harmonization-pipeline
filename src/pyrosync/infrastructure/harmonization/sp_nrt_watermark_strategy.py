"""Partition-level Science Quality (SP) over Near Real-Time (NRT) reconciliation."""

from __future__ import annotations

from datetime import date

import polars as pl

from pyrosync.domain.policies.sp_nrt_reconciliation import reconcile_sp_and_nrt_lazy
from pyrosync.domain.ports.harmonization import TemporalReconciliationStrategy


class WatermarkSupersedingStrategy(TemporalReconciliationStrategy):
    """Supersedes provisional NRT partitions with SP detections at (sensor_family, acq_date)."""

    def reconcile_sp_and_nrt(
        self, detections_lf: pl.LazyFrame, sp_confirmed_cutoffs: dict[str, date]
    ) -> pl.LazyFrame:
        return reconcile_sp_and_nrt_lazy(detections_lf, sp_confirmed_cutoffs)
