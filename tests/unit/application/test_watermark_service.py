"""Unit tests for WatermarkService SP/NRT boundary resolution and monotonicity."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.domain.models.entities import PartitionWatermark, SensorEpoch, SensorSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import DateWindow, PartitionScope
from pyrosync.domain.ports.checkpoints import CheckpointStorePort
from pyrosync.domain.ports.extractors import DataAvailabilityPort


class _MemoryCheckpointStore(CheckpointStorePort):
    def __init__(self) -> None:
        self.watermarks: dict[tuple[SensorFamily, str], PartitionWatermark] = {}

    def get_work_unit_status(self, unit_key: str) -> WorkUnitStatus | None:
        return None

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
        return None

    def get_watermark(
        self, sensor_family: SensorFamily, region_id: str
    ) -> PartitionWatermark | None:
        return self.watermarks.get((sensor_family, region_id))

    def upsert_watermark(self, watermark: PartitionWatermark) -> None:
        self.watermarks[(watermark.sensor_family, watermark.region_id)] = watermark

    def record_partition_manifest(
        self,
        layer: str,
        dataset_name: str,
        scope: PartitionScope,
        manifest_hash: str,
        row_count: int,
        is_sp_finalized: bool,
    ) -> None:
        return None

    def is_partition_finalized(self, layer: str, dataset_name: str, scope: PartitionScope) -> bool:
        return False

    def get_appeears_task(self, task_name: str) -> tuple[str, str] | None:
        return None

    def save_appeears_task(
        self,
        task_name: str,
        task_id: str,
        region_id: str,
        product_bundle: str,
        date_window: str,
        status: str,
    ) -> None:
        return None


class _StubAvailability(DataAvailabilityPort):
    def __init__(self, dates: dict[str, date]) -> None:
        self._dates = dates

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return dict(self._dates)


def _sample_sensors() -> list[SensorSpec]:
    ep = (SensorEpoch("13:30", False, date(2000, 1, 1)),)
    return [
        SensorSpec(
            sensor_code="MODIS_AQUA",
            sensor_family=SensorFamily.MODIS,
            instrument="MODIS",
            satellite="Aqua",
            firms_sp_source="MODIS_SP",
            firms_nrt_source="MODIS_NRT",
            nadir_res_m=1000,
            nadir_area_km2=1.0,
            orbital_altitude_km=705.0,
            mir_band_name="Band21",
            tir_band_name="Band31",
            epochs=ep,
        ),
        SensorSpec(
            sensor_code="VIIRS_SNPP",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="S-NPP",
            firms_sp_source="VIIRS_SNPP_SP",
            firms_nrt_source="VIIRS_SNPP_NRT",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=ep,
        ),
        SensorSpec(
            sensor_code="VIIRS_NOAA20",
            sensor_family=SensorFamily.VIIRS,
            instrument="VIIRS",
            satellite="NOAA-20",
            firms_sp_source="VIIRS_NOAA20_SP",
            firms_nrt_source="VIIRS_NOAA20_NRT",
            nadir_res_m=375,
            nadir_area_km2=0.140625,
            orbital_altitude_km=824.0,
            mir_band_name="I4",
            tir_band_name="I5",
            epochs=ep,
        ),
    ]


@pytest.mark.asyncio
async def test_resolve_sp_cutoffs_applies_min_and_safety_lag() -> None:
    store = _MemoryCheckpointStore()
    avail = _StubAvailability(
        {
            "MODIS_SP": date(2025, 9, 10),
            "VIIRS_SNPP_SP": date(2025, 9, 12),
            "VIIRS_NOAA20_SP": date(2025, 9, 8),
        }
    )
    svc = WatermarkService(store, avail, sp_safety_lag_days=2)
    cutoffs, raw_max = await svc.resolve_sp_cutoffs(_sample_sensors())

    assert raw_max["VIIRS_NOAA20_SP"] == date(2025, 9, 8)
    assert cutoffs[SensorFamily.MODIS] == date(2025, 9, 8)
    # VIIRS takes min(Sep 12, Sep 8) - 2d = Sep 6
    assert cutoffs[SensorFamily.VIIRS] == date(2025, 9, 6)

    # Without availability port -> conservative 1970-01-01 sentinel
    no_avail = WatermarkService(store, None)
    empty_cutoffs, empty_raw = await no_avail.resolve_sp_cutoffs(_sample_sensors())
    assert empty_raw == {}
    assert empty_cutoffs == {
        SensorFamily.MODIS: date(1970, 1, 1),
        SensorFamily.VIIRS: date(1970, 1, 1),
    }


def test_split_window_by_tier_handles_sp_nrt_and_straddle() -> None:
    svc = WatermarkService(_MemoryCheckpointStore())
    cutoff = date(2025, 9, 5)

    assert svc.split_window_by_tier(DateWindow(date(2025, 9, 1), date(2025, 9, 5)), cutoff) == [
        (ProcessingTier.SP, DateWindow(date(2025, 9, 1), date(2025, 9, 5)))
    ]
    assert svc.split_window_by_tier(DateWindow(date(2025, 9, 6), date(2025, 9, 10)), cutoff) == [
        (ProcessingTier.NRT, DateWindow(date(2025, 9, 6), date(2025, 9, 10)))
    ]
    assert svc.split_window_by_tier(DateWindow(date(2025, 9, 3), date(2025, 9, 8)), cutoff) == [
        (ProcessingTier.SP, DateWindow(date(2025, 9, 3), date(2025, 9, 5))),
        (ProcessingTier.NRT, DateWindow(date(2025, 9, 6), date(2025, 9, 8))),
    ]


def test_detect_backfill_scope_and_monotonic_advance() -> None:
    fixed_now = datetime(2025, 10, 1, 12, 0, tzinfo=UTC)
    store = _MemoryCheckpointStore()
    svc = WatermarkService(store, now_fn=lambda: fixed_now)

    # Sentinel 1970-01-01 produces no backfill
    assert svc.detect_backfill_scope(SensorFamily.VIIRS, "cerrado", date(1970, 1, 1)) is None

    # Unseen watermark falls back to lookback window
    first = svc.detect_backfill_scope(
        SensorFamily.VIIRS, "cerrado", date(2025, 9, 20), default_lookback_days=10
    )
    assert first == DateWindow(date(2025, 9, 10), date(2025, 9, 20))

    # Advance monotonically and verify regressions do not overwrite newer dates
    wm1 = svc.advance_watermark(
        SensorFamily.VIIRS,
        "cerrado",
        sp_finalized=date(2025, 9, 20),
        nrt_end=date(2025, 9, 30),
        availability_max_sp=date(2025, 9, 22),
    )
    assert wm1.sp_finalized_watermark == date(2025, 9, 20)
    assert wm1.updated_at_utc == fixed_now

    # Regression ignored
    wm2 = svc.advance_watermark(
        SensorFamily.VIIRS,
        "cerrado",
        sp_finalized=date(2025, 9, 15),
        nrt_end=date(2025, 9, 25),
        availability_max_sp=date(2025, 9, 18),
    )
    assert wm2.sp_finalized_watermark == date(2025, 9, 20)
    assert wm2.nrt_watermark == date(2025, 9, 30)
    assert wm2.last_availability_max_sp == date(2025, 9, 22)

    # Cutoff unchanged -> no backfill; cutoff advanced -> incremental [prev+1 .. new]
    assert svc.detect_backfill_scope(SensorFamily.VIIRS, "cerrado", date(2025, 9, 20)) is None
    assert svc.detect_backfill_scope(
        SensorFamily.VIIRS, "cerrado", date(2025, 9, 25)
    ) == DateWindow(date(2025, 9, 21), date(2025, 9, 25))
