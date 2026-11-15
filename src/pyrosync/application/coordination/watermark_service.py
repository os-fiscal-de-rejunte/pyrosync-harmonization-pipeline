"""SP vs. NRT availability resolution and monotonic watermark progression service."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta

from pyrosync.domain.models.entities import PartitionWatermark, SensorSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily
from pyrosync.domain.models.value_objects import DateWindow
from pyrosync.domain.policies.sp_nrt_reconciliation import compute_sp_cutoff_date
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.extractors import DataAvailabilityPort


def _max_optional_date(a: date | None, b: date | None) -> date | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


class WatermarkService:
    """Resolves SP availability boundaries and maintains SQLite partition watermarks."""

    def __init__(
        self,
        checkpoint_store: CheckpointStorePort,
        availability_port: DataAvailabilityPort | None = None,
        *,
        sp_safety_lag_days: int = 2,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._checkpoints = checkpoint_store
        self._availability = availability_port
        self._safety_lag_days = sp_safety_lag_days
        self._now_fn = now_fn or (lambda: datetime.now(UTC))

    async def resolve_sp_cutoffs(
        self,
        sensors: Sequence[SensorSpec],
    ) -> tuple[dict[SensorFamily, date], dict[str, date]]:
        """Queries SP max dates and computes lag-adjusted SP cutoffs per SensorFamily."""
        max_sp_by_product: dict[str, date] = (
            await self._availability.fetch_sp_max_dates() if self._availability is not None else {}
        )

        cutoffs_by_family: dict[SensorFamily, date] = {}
        for family in {s.sensor_family for s in sensors}:
            family_dates = [
                max_sp_by_product[s.firms_sp_source]
                for s in sensors
                if s.sensor_family == family and s.firms_sp_source in max_sp_by_product
            ]
            if family_dates:
                cutoffs_by_family[family] = compute_sp_cutoff_date(
                    min(family_dates), safety_lag_days=self._safety_lag_days
                )
            else:
                cutoffs_by_family[family] = date(1970, 1, 1)

        return cutoffs_by_family, max_sp_by_product

    def finalized_cutoffs_for_shards(
        self,
        shard_ids: Sequence[str],
        families: Sequence[SensorFamily],
    ) -> dict[str, dict[str, date]]:
        """Returns currently committed SQLite SP watermark cutoffs keyed by shard_id."""
        result: dict[str, dict[str, date]] = {}
        for sid in shard_ids:
            fam_map: dict[str, date] = {}
            for fam in families:
                wm = self._checkpoints.get_watermark(fam, sid)
                fam_map[fam.value] = (
                    wm.sp_finalized_watermark
                    if wm is not None and wm.sp_finalized_watermark is not None
                    else date(1970, 1, 1)
                )
            result[sid] = fam_map
        return result

    def split_window_by_tier(
        self,
        window: DateWindow,
        sp_cutoff: date,
    ) -> list[tuple[ProcessingTier, DateWindow]]:
        """Splits an inclusive DateWindow into confirmed SP and NRT sub-windows."""
        if window.end <= sp_cutoff:
            return [(ProcessingTier.SP, window)]
        if window.start > sp_cutoff:
            return [(ProcessingTier.NRT, window)]
        return [
            (ProcessingTier.SP, DateWindow(window.start, sp_cutoff)),
            (ProcessingTier.NRT, DateWindow(sp_cutoff + timedelta(days=1), window.end)),
        ]

    def detect_backfill_scope(
        self,
        sensor_family: SensorFamily,
        shard_id: str,
        new_sp_cutoff: date,
        *,
        default_lookback_days: int = 120,
    ) -> DateWindow | None:
        """Returns newly confirmed SP DateWindow requiring NRT replacement, or None."""
        if new_sp_cutoff <= date(1970, 1, 1):
            return None

        existing = self._checkpoints.get_watermark(sensor_family, shard_id)
        if existing is None:
            start = max(date(1970, 1, 2), new_sp_cutoff - timedelta(days=default_lookback_days))
            return DateWindow(min(start, new_sp_cutoff), new_sp_cutoff)

        prev_sp = existing.sp_finalized_watermark
        if prev_sp is not None and new_sp_cutoff <= prev_sp:
            return None

        if prev_sp is not None:
            start = prev_sp + timedelta(days=1)
        elif existing.nrt_watermark is not None:
            start = max(
                date(1970, 1, 2), existing.nrt_watermark - timedelta(days=default_lookback_days)
            )
        else:
            start = max(date(1970, 1, 2), new_sp_cutoff - timedelta(days=default_lookback_days))

        return DateWindow(min(start, new_sp_cutoff), new_sp_cutoff)

    def advance_watermark(
        self,
        sensor_family: SensorFamily,
        shard_id: str,
        *,
        sp_finalized: date | None = None,
        nrt_end: date | None = None,
        availability_max_sp: date | None = None,
    ) -> PartitionWatermark:
        """Monotonically advances persisted SP and NRT watermarks for (sensor_family, shard)."""
        existing = self._checkpoints.get_watermark(sensor_family, shard_id)
        updated = PartitionWatermark(
            sensor_family=sensor_family,
            shard_id=shard_id,
            sp_finalized_watermark=_max_optional_date(
                existing.sp_finalized_watermark if existing else None,
                sp_finalized,
            ),
            nrt_watermark=_max_optional_date(
                existing.nrt_watermark if existing else None,
                nrt_end,
            ),
            last_availability_max_sp=_max_optional_date(
                existing.last_availability_max_sp if existing else None,
                availability_max_sp,
            ),
            updated_at_utc=self._now_fn(),
        )
        self._checkpoints.upsert_watermark(updated)
        return updated
