"""Unit tests for Gold harmonization strategies (H3, SP/NRT, FRP, ST-DBSCAN, Unclustered)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import h3
import polars as pl
import pytest

from pyrosync.domain.contracts.gold_contracts import SENTINEL_STR_KEY
from pyrosync.infrastructure.harmonization import (
    EmpiricalPowerLawFrpStrategy,
    H3HexGridStrategy,
    STDBSCANEventStrategy,
    UnclusteredEventStrategy,
    WatermarkSupersedingStrategy,
)


def test_h3_hex_grid_strategy_and_density() -> None:
    detections_lf = pl.DataFrame(
        {
            "detection_nk": [1, 2],
            "latitude": [-8.75, -9.10],
            "longitude": [-45.50, -45.20],
            "scan_km": [1.0, 0.5],
            "track_km": [1.0, 0.5],
            "frp_mw": [20.0, 10.0],
        }
    ).lazy()

    df = (
        H3HexGridStrategy()
        .enrich_grid(detections_lf, h3_resolution=7, sub_h3_resolution=8)
        .collect()
    )
    assert df["h3_cell_sk"].dtype == pl.UInt64
    assert df["h3_index_res7"][0] == h3.latlng_to_cell(-8.75, -45.50, 7)
    assert df["h3_index_res8"][0] == h3.latlng_to_cell(-8.75, -45.50, 8)
    assert df["pixel_area_km2"].to_list() == pytest.approx([1.0, 0.25])
    assert df["frp_density_mw_km2"].to_list() == pytest.approx([20.0, 40.0])


def test_watermark_superseding_strategy_partition_replacement_and_zero_false_alarms() -> None:
    ts1 = datetime(2025, 9, 10, 12, 0, tzinfo=UTC)
    ts2 = datetime(2025, 9, 10, 18, 0, tzinfo=UTC)
    detections_lf = pl.DataFrame(
        {
            "detection_nk": [101, 102, 102, 103],
            "sensor_family": ["VIIRS", "VIIRS", "VIIRS", "VIIRS"],
            "acq_date": [date(2025, 9, 5), date(2025, 9, 10), date(2025, 9, 10), date(2025, 9, 11)],
            "processing_tier": ["NRT", "NRT", "SP", "NRT"],
            "confidence_pct": [90, 90, 55, 80],
            "ingested_at_utc": [ts1, ts1, ts2, ts1],
        }
    ).lazy()

    # Cutoff 2025-09-08: 2025-09-05 NRT had 0 SP detections -> retired completely!
    # 2025-09-10 is in transition window with both NRT & SP -> SP wins despite lower confidence
    # 2025-09-11 is NRT-only -> retained cleanly
    reconciled = (
        WatermarkSupersedingStrategy()
        .reconcile_sp_and_nrt(detections_lf, {"VIIRS": date(2025, 9, 8)})
        .sort("detection_nk")
        .collect()
    )
    assert reconciled["detection_nk"].to_list() == [102, 103]
    assert reconciled["processing_tier"].to_list() == ["SP", "NRT"]


def test_empirical_power_law_frp_strategy_and_mdl_boundary() -> None:
    detections_lf = pl.DataFrame(
        {
            "detection_nk": [1, 2, 3, 4],
            "sensor_family": ["MODIS", "MODIS", "VIIRS", "VIIRS"],
            "frp_mw": [7.5, 7.49, 0.0, 25.0],
        }
    ).lazy()

    df = EmpiricalPowerLawFrpStrategy().calibrate_frp(detections_lf).sort("detection_nk").collect()
    assert df["frp_raw_mw"].to_list() == pytest.approx([7.5, 7.49, 0.0, 25.0], rel=1e-4)
    assert df["frp_harmonized_mw"][0] == pytest.approx(7.5)
    assert df["frp_harmonized_mw"][2] == pytest.approx(0.0)
    assert df["frp_harmonized_mw"][3] == pytest.approx(1.12 * (25.0**0.96), rel=1e-4)
    assert df["above_modis_equiv_mdl"].to_list() == [True, False, False, True]


def test_st_dbscan_strategy_empty_noise_clusters_and_cross_month_inheritance() -> None:
    strategy = STDBSCANEventStrategy(eps_spatial_m=1500.0, eps_temporal_hours=24.0, min_samples=2)

    # 1. Empty halo guard -> non-null SENTINEL_STR_KEY ('-1') & empty touched_keys_lf
    empty_det = pl.DataFrame(
        schema={
            "detection_nk": pl.UInt64,
            "acq_datetime_utc": pl.Datetime("us", "UTC"),
            "latitude": pl.Float64,
            "longitude": pl.Float64,
        }
    ).lazy()
    out_empty, keys_empty = strategy.cluster_events(empty_det, empty_det, "cerrado", 2025, 9)
    assert out_empty.collect().schema["fire_event_key"] == pl.Utf8
    assert keys_empty.collect().schema == {"fire_event_key": pl.Utf8}
    assert keys_empty.collect().height == 0

    # 2. Cross-month halo bridging Aug 31 committed detection into Sep 1 + noise + 2nd Sep cluster
    halo_rows = [
        # Aug 31 committed event point (will inherit 'cerrado_20250831_1')
        {
            "detection_nk": 1,
            "acq_datetime_utc": datetime(2025, 8, 31, 22, 0, tzinfo=UTC),
            "latitude": -8.7500,
            "longitude": -45.5000,
        },
        # Aug 31 prior NOISE ('-1') adjacent to a new Sep cluster -> must NEVER pollute _prior_key
        {
            "detection_nk": 2,
            "acq_datetime_utc": datetime(2025, 8, 31, 23, 0, tzinfo=UTC),
            "latitude": -9.2000,
            "longitude": -46.0000,
        },
        # Sep 1 within ~200m and 5h of det 1 -> joins cluster 1 and inherits prior key
        {
            "detection_nk": 10,
            "acq_datetime_utc": datetime(2025, 9, 1, 3, 0, tzinfo=UTC),
            "latitude": -8.7510,
            "longitude": -45.5010,
        },
        # Sep 1 within 200m of det 2 & 4h later -> forms cluster 2 with det 2, new key (not '-1')
        {
            "detection_nk": 20,
            "acq_datetime_utc": datetime(2025, 9, 1, 3, 0, tzinfo=UTC),
            "latitude": -9.2010,
            "longitude": -46.0010,
        },
        # Sep 10 spatially close to det 10 (>10 days later -> exceeds 24h) -> noise '-1'
        {
            "detection_nk": 30,
            "acq_datetime_utc": datetime(2025, 9, 10, 12, 0, tzinfo=UTC),
            "latitude": -8.7505,
            "longitude": -45.5005,
        },
        # Sep 12 isolated singleton -> noise '-1'
        {
            "detection_nk": 40,
            "acq_datetime_utc": datetime(2025, 9, 12, 12, 0, tzinfo=UTC),
            "latitude": -10.5000,
            "longitude": -44.0000,
        },
    ]
    halo_lf = pl.DataFrame(halo_rows).cast({"detection_nk": pl.UInt64}).lazy()
    target_lf = halo_lf.filter(pl.col("acq_datetime_utc") >= datetime(2025, 9, 1, tzinfo=UTC))
    prior_lf = pl.DataFrame(
        {
            "detection_sk": [1, 2],
            "fire_event_key": ["cerrado_20250831_1", SENTINEL_STR_KEY],
        },
        schema={"detection_sk": pl.UInt64, "fire_event_key": pl.Utf8},
    ).lazy()

    clustered_lf, touched_lf = strategy.cluster_events(
        target_lf, halo_lf, "cerrado", 2025, 9, prior_committed_events_lf=prior_lf
    )
    clustered = clustered_lf.sort("detection_nk").collect()
    touched = sorted(touched_lf.collect()["fire_event_key"].to_list())

    by_id = dict(
        zip(clustered["detection_nk"].to_list(), clustered["fire_event_key"].to_list(), strict=True)
    )
    assert clustered["fire_event_key"].null_count() == 0
    assert by_id[10] == "cerrado_20250831_1"
    assert by_id[20] == "cerrado_20250831_2"
    assert by_id[30] == SENTINEL_STR_KEY
    assert by_id[40] == SENTINEL_STR_KEY
    assert touched == ["cerrado_20250831_1", "cerrado_20250831_2"]
    assert SENTINEL_STR_KEY not in touched


def test_unclustered_event_strategy_schema_parity() -> None:
    detections_lf = pl.DataFrame(
        {
            "detection_nk": [1, 2],
            "acq_datetime_utc": [
                datetime(2025, 9, 1, 10, 0, tzinfo=UTC),
                datetime(2025, 9, 1, 10, 5, tzinfo=UTC),
            ],
            "latitude": [-8.75, -8.7501],
            "longitude": [-45.50, -45.5001],
        },
        schema={
            "detection_nk": pl.UInt64,
            "acq_datetime_utc": pl.Datetime("us", "UTC"),
            "latitude": pl.Float64,
            "longitude": pl.Float64,
        },
    ).lazy()

    out_lf, touched_lf = UnclusteredEventStrategy().cluster_events(
        detections_lf, detections_lf, "cerrado", 2025, 9
    )
    out_df = out_lf.collect()
    touched_df = touched_lf.collect()

    assert out_df.schema["fire_event_key"] == pl.Utf8
    assert out_df["fire_event_key"].to_list() == [SENTINEL_STR_KEY, SENTINEL_STR_KEY]
    assert touched_df.schema == {"fire_event_key": pl.Utf8}
    assert touched_df.height == 0
