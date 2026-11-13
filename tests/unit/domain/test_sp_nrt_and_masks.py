"""Unit tests for SP/NRT reconciliation, FireMask precedence, IPW, and QA bitmasks."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from pyrosync.domain.models.enums import ObservationStatus
from pyrosync.domain.policies.observation_mask import (
    classify_observation_status_expr,
    detection_opportunity_weight_expr,
    dominant_obs_mask_key_expr,
)
from pyrosync.domain.policies.qa_bitmask import (
    modis_qa_is_valid_expr,
    modis_qa_is_water_expr,
    vnp14a1_qa_has_adjacent_cloud_expr,
    vnp14a1_qa_has_adjacent_water_expr,
    vnp14a1_qa_has_glint_expr,
    vnp14a1_qa_is_valid_land_expr,
    vnp14a1_qa_is_water_expr,
    vnp14img_qa_has_bowtie_expr,
    vnp14img_qa_has_glint_expr,
    vnp14img_qa_is_nominal_expr,
)
from pyrosync.domain.policies.sp_nrt_reconciliation import (
    compute_sp_cutoff_date,
    is_sp_finalized_expr,
    reconcile_sp_and_nrt_lazy,
)


def test_sp_nrt_reconciliation_partition_superseding_and_zero_false_alarm() -> None:
    cutoff = compute_sp_cutoff_date(date(2025, 9, 12), safety_lag_days=2)
    assert cutoff == date(2025, 9, 10)

    t0 = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)
    t1 = datetime(2025, 9, 10, 13, 0, tzinfo=UTC)
    lf = pl.LazyFrame(
        {
            "detection_nk": [1, 1, 2, 3, 4],
            "sensor_family": ["MODIS", "MODIS", "MODIS", "MODIS", "MODIS"],
            "acq_date": [
                date(2025, 9, 8),
                date(2025, 9, 8),
                date(2025, 9, 9),  # Inside SP cutoff: NRT-only false alarm dropped
                date(2025, 9, 11),  # Transition window with NRT-only -> kept!
                date(2025, 9, 12),  # Transition window with SP -> SP kept!
            ],
            "processing_tier": ["NRT", "SP", "NRT", "NRT", "SP"],
            "confidence_pct": [90, 70, 85, 80, 75],
            "ingested_at_utc": [t1, t0, t0, t0, t0],
        }
    )
    out = reconcile_sp_and_nrt_lazy(lf, {"MODIS": cutoff}).sort("detection_nk").collect()
    assert out["detection_nk"].to_list() == [1, 3, 4]
    assert out["processing_tier"].to_list() == ["SP", "NRT", "SP"]

    finalized = (
        pl.LazyFrame({"acq_date": [date(2025, 9, 10), date(2025, 9, 11)]})
        .select(is_sp_finalized_expr("acq_date", cutoff).alias("is_sp_finalized"))
        .collect()
    )
    assert finalized["is_sp_finalized"].to_list() == [True, False]


def test_observation_mask_precedence_and_ipw() -> None:
    lf = pl.LazyFrame(
        {
            "total_detections_raw": [1, 0, 0, 0, 0, 0],
            "static_water_mask": [True, True, False, False, False, False],
            "valid_sensor_passes": [1, 1, 2, 0, 1, 1],
            "clear_land_fraction": [0.4, 1.0, 0.60, 0.0, 0.10, 0.02],
            "cloud_fraction": [0.5, 0.0, 0.40, 0.0, 0.70, 0.20],
            "bowtie_glint_fraction": [0.1, 0.0, 0.0, 0.0, 0.20, 0.78],
            "max_fire_mask_code": [9, 3, 5, None, 4, 1],
        }
    )
    out = (
        lf.with_columns(
            classify_observation_status_expr().alias("observation_status_code"),
            detection_opportunity_weight_expr().alias("ipw"),
        )
        .with_columns(dominant_obs_mask_key_expr().alias("dominant_obs_mask_key"))
        .collect()
    )
    assert out["observation_status_code"].to_list() == [
        ObservationStatus.OBSERVED_FIRE.value,
        ObservationStatus.NON_BURNABLE_WATER.value,
        ObservationStatus.OBSERVED_NO_FIRE.value,
        ObservationStatus.UNOBSERVED_NO_PASS.value,
        ObservationStatus.UNOBSERVED_CLOUD.value,
        ObservationStatus.UNOBSERVED_BOWTIE_GLINT.value,
    ]
    assert out["dominant_obs_mask_key"].to_list() == [9, 3, 5, -1, 4, 1]
    assert out["ipw"][5] == pytest.approx(10.0, abs=1e-4)  # Clipped at 0.10 floor -> weight 10.0


def test_modis_and_viirs_qa_bitmask_expressions() -> None:
    # MOD14A1/MYD14A1 QA: bits 0..1=land/water (0=water, 1=coast, 2=land, 3=missing), bit 2=day
    modis_lf = pl.LazyFrame({"qa_raw": pl.Series([0b00, 0b01, 0b10, 0b11, 0b110], dtype=pl.UInt32)})
    modis_out = modis_lf.select(
        modis_qa_is_valid_expr().alias("valid"),
        modis_qa_is_water_expr().alias("water"),
    ).collect()
    assert modis_out["valid"].to_list() == [False, True, True, False, True]
    assert modis_out["water"].to_list() == [True, False, False, False, False]

    # L3 Gridded VNP14A1 QA: bits 0..1 land/water, bit 20 adj_cloud, bit 21 adj_water, 22..23 glint
    vnp14a1_lf = pl.LazyFrame(
        {
            "qa_raw": pl.Series(
                [0b10, 0b00, 0x100002, 0x200002, 0x400002, 0x03],
                dtype=pl.UInt32,
            )
        }
    )
    vnp14a1_out = vnp14a1_lf.select(
        vnp14a1_qa_is_valid_land_expr().alias("valid_land"),
        vnp14a1_qa_is_water_expr().alias("water"),
        vnp14a1_qa_has_adjacent_cloud_expr().alias("adj_cloud"),
        vnp14a1_qa_has_adjacent_water_expr().alias("adj_water"),
        vnp14a1_qa_has_glint_expr().alias("glint"),
    ).collect()
    assert vnp14a1_out["valid_land"].to_list() == [True, False, True, True, True, False]
    assert vnp14a1_out["water"].to_list() == [False, True, False, False, False, False]
    assert vnp14a1_out["adj_cloud"].to_list() == [False, False, True, False, False, False]
    assert vnp14a1_out["adj_water"].to_list() == [False, False, False, True, False, False]
    assert vnp14a1_out["glint"].to_list() == [False, False, False, False, True, False]

    # L2 Swath VNP14IMG algorithm QA: bits 0..5 == 0 nominal, bit 17 glint, bit 22 bow-tie
    vnp14img_lf = pl.LazyFrame(
        {
            "qa_raw": pl.Series(
                [0x00000000, 0x00000001, 0x00020000, 0x00400000],
                dtype=pl.UInt32,
            )
        }
    )
    vnp14img_out = vnp14img_lf.select(
        vnp14img_qa_is_nominal_expr().alias("nominal"),
        vnp14img_qa_has_glint_expr().alias("glint"),
        vnp14img_qa_has_bowtie_expr().alias("bowtie"),
    ).collect()
    assert vnp14img_out["nominal"].to_list() == [True, False, True, True]
    assert vnp14img_out["glint"].to_list() == [False, False, True, False]
    assert vnp14img_out["bowtie"].to_list() == [False, False, False, True]
