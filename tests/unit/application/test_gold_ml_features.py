"""TDD tests for causal ML feature engineering, SP leakage guard, and sparse ring neighbors."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import h3
import polars as pl
import pyarrow as pa
import pytest

from pyrosync.application.use_cases.gold_ml_features import GoldMLFeatureUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import SENTINEL_END_DATE
from pyrosync.domain.policies.global_sharding import shard_owner_for_cell
from pyrosync.domain.policies.sp_leakage_guard import (
    assign_sample_weight_expr,
    build_train_eligibility_expr,
    calibrate_prior_logit,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)


def _date_row(d: date) -> dict[str, object]:
    return {
        "date_key": int(d.strftime("%Y%m%d")),
        "date_utc": d,
        "year": d.year,
        "month": d.month,
        "day": d.day,
        "day_of_year": d.timetuple().tm_yday,
        "week_of_year": int(d.strftime("%W")) + 1,
        "quarter": (d.month - 1) // 3 + 1,
        "is_weekend": d.weekday() >= 5,
        "fire_season_phase": "PEAK_DRY" if d.month in (7, 8, 9, 10) else "TRANSITION",
    }


def _seed_dim_dates(
    gold_repo: AtomicPartitionedParquetRepository, dates: list[date], run_id: str
) -> None:
    schema = arrow_schema_to_polars(GOLD_DIM_DATE_ARROW_SCHEMA)
    rows = [_date_row(d) for d in sorted(set(dates))]
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(rows, schema=schema).lazy(),
        "dim_date",
        [],
        GOLD_DIM_DATE_ARROW_SCHEMA,
        run_id,
    )


def _h3_row(
    h3_index: str, *, biome: str = "TROPICAL_SAVANNA", water: bool = False
) -> dict[str, object]:
    lat, lon = h3.cell_to_latlng(h3_index)
    sk = h3.str_to_int(h3_index)
    shard_id = shard_owner_for_cell(sk, shard_res=1)
    return {
        "h3_cell_sk": sk,
        "shard_id": shard_id,
        "h3_index": h3_index,
        "grid_resolution": h3.get_resolution(h3_index),
        "h3_index_res5_parent": h3.cell_to_parent(h3_index, 5),
        "h3_index_res6_parent": h3.cell_to_parent(h3_index, 6),
        "centroid_lat": float(lat),
        "centroid_lon": float(lon),
        "cell_area_km2": 36.1,
        "merra2_cell_key": 1001,
        "biome_group": biome,
        "is_polar_ice": False,
        "static_water_mask": water,
    }


def _assert_matches_arrow_contract(table_dir: Path, expected_schema: pa.Schema) -> None:
    files = sorted(table_dir.rglob("*.parquet"))
    assert files, f"Expected parquet files in {table_dir}"
    expected_pl = arrow_schema_to_polars(expected_schema)
    df = pl.scan_parquet(
        table_dir / "**/*.parquet",
        hive_partitioning=True,
        hive_schema=dict(expected_pl),
    ).collect()
    actual_pl = df.schema
    assert set(actual_pl.names()) == set(expected_pl.names())
    for field in expected_schema:
        assert actual_pl[field.name] == expected_pl[field.name], field.name
        if not field.nullable:
            assert df[field.name].null_count() == 0, f"Unexpected nulls in {field.name}"


def test_sp_leakage_guard_eligibility_weights_and_prior_logit_calibration() -> None:
    df = pl.DataFrame(
        {
            "is_censored_unobserved": [False, True, False, False],
            "is_sp_finalized": [True, True, False, True],
            "static_water_mask": [False, False, False, True],
            "valid_sensor_passes": [2, 0, 1, 2],
            "clear_land_fraction": [0.8, 0.0, 0.9, 1.0],
        }
    ).with_columns(
        build_train_eligibility_expr(sp_train_only=True).alias("elig_sp"),
        build_train_eligibility_expr(sp_train_only=False).alias("elig_all"),
        assign_sample_weight_expr(sp_train_only=True).alias("w_sp"),
    )
    assert df["elig_sp"].to_list() == [True, False, False, False]
    assert df["elig_all"].to_list() == [True, False, True, False]
    assert df["w_sp"].to_list() == pytest.approx([0.8, 0.0, 0.0, 0.0], abs=1e-6)

    # Prior logit Bayes correction recovers population base rate and obeys identity at rate=1.0
    pop_pi = 0.015
    neg_rate = 0.02
    sample_base = pop_pi / (pop_pi + (1.0 - pop_pi) * neg_rate)
    assert calibrate_prior_logit(sample_base, neg_rate, pop_pi) == pytest.approx(pop_pi, rel=1e-5)
    assert calibrate_prior_logit(0.42, 1.0, pop_pi) == pytest.approx(0.42, rel=1e-6)
    assert calibrate_prior_logit(0.5, 0.02, pop_pi) == pytest.approx(0.02 / 1.02, rel=1e-5)

    expr_out = pl.DataFrame({"p": [sample_base, 0.5]}).select(
        calibrate_prior_logit(pl.col("p"), neg_rate, pop_pi).alias("cal")
    )["cal"]
    assert expr_out.to_list() == pytest.approx([pop_pi, 0.02 / 1.02], rel=1e-5)


def test_causal_ml_features_zero_future_leakage_16d_shift_180d_dry_and_january_prior_year(
    tmp_path: Path,
) -> None:
    gold_repo = AtomicPartitionedParquetRepository(tmp_path / "gold")
    cell_a = h3.latlng_to_cell(-15.5, -47.5, 6)
    cell_b = h3.grid_ring(cell_a, 1)[0]
    row_a = _h3_row(cell_a, biome="TROPICAL_SAVANNA")
    row_b = _h3_row(cell_b, biome="TROPICAL_SAVANNA")
    shard_id = str(row_a["shard_id"])
    assert row_b["shard_id"] == shard_id

    h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    gold_repo.write_partitioned_atomic(
        pl.DataFrame([row_a, row_b], schema=h3_schema).lazy(),
        "dim_h3_cell",
        ["shard_id"],
        GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(shard_id,)],
    )

    # 60 continuous dry days ending 2025-01-04 + extreme spike on 2025-01-05 (must NOT leak!)
    dry_dates = pl.date_range(date(2024, 11, 6), date(2025, 1, 4), "1d", eager=True).to_list()
    all_dates = [*dry_dates, date(2025, 1, 5), date(2025, 1, 17)]
    _seed_dim_dates(gold_repo, all_dates, "seed")

    weather_schema = arrow_schema_to_polars(GOLD_DIM_WEATHER_ARROW_SCHEMA)
    for yr, mo in [(2024, 11), (2024, 12), (2025, 1)]:
        w_rows = []
        for idx, d in enumerate(d for d in all_dates if d.year == yr and d.month == mo):
            is_future_target = d == date(2025, 1, 5)
            w_rows.append(
                {
                    "weather_key": 1000 + idx,
                    "shard_id": shard_id,
                    "year": yr,
                    "month": mo,
                    "merra2_cell_key": 1001,
                    "date_key": int(d.strftime("%Y%m%d")),
                    "t2m_c": 99.0 if is_future_target else 30.0,
                    "rh2m_pct": 10.0 if is_future_target else 40.0,
                    "ws10m_ms": 50.0 if is_future_target else 4.0,
                    "wd10m_deg": 90.0 if is_future_target else 180.0,
                    "prectotcorr_mm_day": 150.0 if is_future_target else 0.0,
                    "gwettop_frac": 0.99 if is_future_target else 0.25,
                    "gwetroot_frac": 0.99 if is_future_target else 0.40,
                    "vpd_kpa": 12.0 if is_future_target else 2.5,
                    "dryness_index_composite": 1.0,
                    "processing_tier": "SP",
                }
            )
        gold_repo.write_partitioned_atomic(
            pl.DataFrame(w_rows, schema=weather_schema).lazy(),
            "dim_weather",
            ["shard_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            "seed",
            replace_partitions=True,
            target_partitions=[(shard_id, yr, mo)],
        )

    # Prior year 2024 dim_vegetation_land (valid_from=2024-12-10 -> available 2024-12-26)
    # Current year 2025 row starts 2025-01-01 -> available 2025-01-17 (MUST NOT leak on 2025-01-05)
    veg_schema = arrow_schema_to_polars(GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA)
    veg_2024 = [
        {
            "veg_land_key": 1,
            "shard_id": shard_id,
            "year": 2024,
            "lc_source_year": 2024,
            "h3_cell_sk": row_a["h3_cell_sk"],
            "lc_type1_igbp_code": 8,
            "lc_type1_label": "Woody Savannas",
            "fuel_group": "SAVANNA",
            "ndvi_16d": 0.40,
            "evi_16d": 0.30,
            "percent_tree_cover": 25.0,
            "percent_non_tree_veg": 75.0,
            "elevation_m": 850.0,
            "slope_deg": 4.0,
            "aspect_deg": 90.0,
            "valid_from_date": date(2024, 12, 10),
            "valid_to_date": date(2025, 1, 1),
            "is_current": False,
        },
        {
            "veg_land_key": 2,
            "shard_id": shard_id,
            "year": 2024,
            "lc_source_year": 2024,
            "h3_cell_sk": row_b["h3_cell_sk"],
            "lc_type1_igbp_code": 8,
            "lc_type1_label": "Woody Savannas",
            "fuel_group": "SAVANNA",
            "ndvi_16d": 0.60,
            "evi_16d": 0.40,
            "percent_tree_cover": 30.0,
            "percent_non_tree_veg": 70.0,
            "elevation_m": 860.0,
            "slope_deg": 5.0,
            "aspect_deg": 180.0,
            "valid_from_date": date(2024, 12, 10),
            "valid_to_date": date(2025, 1, 1),
            "is_current": False,
        },
    ]
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(veg_2024, schema=veg_schema).lazy(),
        "dim_vegetation_land",
        ["shard_id", "year"],
        GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(shard_id, 2024)],
    )
    veg_2025 = [
        {
            "veg_land_key": 3,
            "shard_id": shard_id,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": row_a["h3_cell_sk"],
            "lc_type1_igbp_code": 2,
            "lc_type1_label": "Evergreen Broadleaf Forests",
            "fuel_group": "TROPICAL_FOREST",
            "ndvi_16d": 0.90,
            "evi_16d": 0.70,
            "percent_tree_cover": 85.0,
            "percent_non_tree_veg": 15.0,
            "elevation_m": 850.0,
            "slope_deg": 4.0,
            "aspect_deg": 90.0,
            "valid_from_date": date(2025, 1, 1),
            "valid_to_date": SENTINEL_END_DATE,
            "is_current": True,
        }
    ]
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(veg_2025, schema=veg_schema).lazy(),
        "dim_vegetation_land",
        ["shard_id", "year"],
        GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(shard_id, 2025)],
    )

    grid_schema = arrow_schema_to_polars(GOLD_FACT_GRID_DAILY_ARROW_SCHEMA)
    det_schema = arrow_schema_to_polars(GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA)
    grid_rows = []
    for d, cell_row, n_det, frp in [
        (date(2025, 1, 5), row_a, 1, 18.0),
        (date(2025, 1, 5), row_b, 0, 0.0),
        (date(2025, 1, 17), row_a, 0, 0.0),
    ]:
        grid_rows.append(
            {
                "h3_cell_sk": cell_row["h3_cell_sk"],
                "date_key": int(d.strftime("%Y%m%d")),
                "shard_id": shard_id,
                "year": 2025,
                "month": 1,
                "dominant_obs_mask_key": 8 if n_det > 0 else 5,
                "weather_key": 1000,
                "veg_land_key": 1,
                "observation_status_code": "FIRE_DETECTED" if n_det > 0 else "VALID_ZERO",
                "is_valid_zero_fire": n_det == 0,
                "is_censored_unobserved": False,
                "is_sp_finalized": True,
                "total_detections_raw": n_det,
                "modis_detections": 0,
                "viirs_detections": n_det,
                "valid_sensor_passes": 2,
                "clear_land_fraction": 0.90,
                "cloud_fraction": 0.05,
                "bowtie_glint_fraction": 0.05,
                "sum_frp_raw_mw": frp,
                "sum_frp_harmonized_mw": frp,
                "bias_corrected_frp_mw": frp,
                "pass_normalized_frp_mw": frp / 2.0,
                "max_frp_density_mw_km2": frp / 36.1,
                "mean_confidence_pct": 85.0 if n_det > 0 else None,
            }
        )
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(grid_rows, schema=grid_schema).lazy(),
        "fact_grid_daily_fire_state",
        ["shard_id", "year", "month"],
        GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(shard_id, 2025, 1)],
    )
    det_rows = [
        {
            "detection_sk": 9001,
            "shard_id": shard_id,
            "year": 2025,
            "month": 1,
            "date_key": 20250105,
            "h3_cell_sk": row_a["h3_cell_sk"],
            "sensor_key": 1,
            "obs_mask_key": 8,
            "weather_key": 1000,
            "veg_land_key": 1,
            "fire_event_key": f"{shard_id}_20250105_1",
            "acq_datetime_utc": datetime(2025, 1, 5, 17, 0, tzinfo=UTC),
            "local_solar_hour": 13.8,
            "diurnal_window": "DAY",
            "h3_index_res7": h3.latlng_to_cell(-15.5, -47.5, 7),
            "h3_index_res8": h3.latlng_to_cell(-15.5, -47.5, 8),
            "latitude": -15.5,
            "longitude": -47.5,
            "source_product": "VIIRS_SNPP_SP",
            "processing_tier": "SP",
            "is_provisional": False,
            "thermal_anomaly_type": 0,
            "confidence_pct": 85,
            "confidence_tier": "HIGH",
            "bright_mir_k": 330.0,
            "bright_tir_k": 295.0,
            "scan_km": 0.4,
            "track_km": 0.4,
            "pixel_area_km2": 0.16,
            "est_scan_angle_deg": 5.0,
            "frp_raw_mw": 18.0,
            "frp_harmonized_mw": 18.0,
            "frp_density_mw_km2": 18.0 / 0.16,
            "above_modis_equiv_mdl": True,
            "clear_land_fraction": 0.9,
            "detection_opportunity_weight": 0.9,
            "ingestion_id": "seed",
            "ingested_at_utc": datetime(2025, 1, 5, 18, 0, tzinfo=UTC),
        }
    ]
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(det_rows, schema=det_schema).lazy(),
        "fact_fire_detections",
        ["shard_id", "year", "month"],
        GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(shard_id, 2025, 1)],
    )

    ml_uc = GoldMLFeatureUseCase(gold_repo=gold_repo)
    rows_written = ml_uc.build_month_features(shard_id, 2025, 1, "ml-run-1")
    assert rows_written == 3

    _assert_matches_arrow_contract(
        tmp_path / "gold" / "ml_grid_daily_features",
        GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    )
    feats = gold_repo.scan(
        "ml_grid_daily_features",
        expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    ).collect()
    jan5_a = feats.filter(
        (pl.col("h3_cell_sk") == row_a["h3_cell_sk"]) & (pl.col("date_key") == 20250105)
    )
    assert jan5_a["has_fire_label"].item() is True
    assert jan5_a["has_modis_equiv_fire_label"].item() is True
    assert jan5_a["train_eligible"].item() is True
    # Strict zero leakage: t=2025-01-05 rainfall=150mm & t2m=99C must NOT affect features
    assert jan5_a["consec_dry_days"].item() == 60
    assert jan5_a["t2m_c_lag1"].item() == pytest.approx(30.0)
    assert jan5_a["t2m_c_mean_7d"].item() == pytest.approx(30.0)
    assert jan5_a["vpd_kpa_max_14d"].item() == pytest.approx(2.5)
    assert jan5_a["precip_sum_7d_mm"].item() == pytest.approx(0.0)
    assert jan5_a["precip_sum_30d_mm"].item() == pytest.approx(0.0)
    # Wind blows from 180 deg (South) -> Northward +v_ms == +4.0, u_ms == ~0.0
    assert jan5_a["wind_u_ms_lag1"].item() == pytest.approx(0.0, abs=1e-4)
    assert jan5_a["wind_v_ms_lag1"].item() == pytest.approx(4.0, abs=1e-4)
    # January reads year-1 dim_vegetation_land cleanly (16d shift blocks 2025-01-01 until Jan 17)
    assert jan5_a["lc_source_year"].item() == 2024
    assert jan5_a["igbp_code"].item() == 8
    assert jan5_a["ndvi_16d_shifted_lag"].item() == pytest.approx(0.40, abs=1e-5)
    assert jan5_a["ndvi_biome_zscore"].item() < 0.0  # 0.40 < biome mean (0.50)

    # On 2025-01-17 (valid_from=2025-01-01 + 16d), 2025 vegetation interval becomes visible!
    jan17_a = feats.filter(
        (pl.col("h3_cell_sk") == row_a["h3_cell_sk"]) & (pl.col("date_key") == 20250117)
    )
    assert jan17_a["ndvi_16d_shifted_lag"].item() == pytest.approx(0.90, abs=1e-5)


def test_sparse_inverted_ring_neighbors_pentagon_and_training_samples(tmp_path: Path) -> None:
    gold_repo = AtomicPartitionedParquetRepository(tmp_path / "gold")
    pent = h3.get_pentagons(6)[0]
    ring1_cells = [c for c in h3.grid_disk(pent, 1) if c != pent]
    assert len(ring1_cells) == 5
    ring2_cells = [c for c in h3.grid_disk(pent, 2) if c not in h3.grid_disk(pent, 1)]
    r2_cell = ring2_cells[0]
    r1_a, r1_b = ring1_cells[0], ring1_cells[1]

    cell_rows = [_h3_row(pent), _h3_row(r1_a), _h3_row(r1_b), _h3_row(r2_cell)]
    shards_seen = sorted({str(r["shard_id"]) for r in cell_rows})
    target_shard = str(cell_rows[0]["shard_id"])

    h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
    for sid in shards_seen:
        part_cells = [r for r in cell_rows if str(r["shard_id"]) == sid]
        gold_repo.write_partitioned_atomic(
            pl.DataFrame(part_cells, schema=h3_schema).lazy(),
            "dim_h3_cell",
            ["shard_id"],
            GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            "seed",
            replace_partitions=True,
            target_partitions=[(sid,)],
        )

    dates = [
        date(2025, 9, 6),
        date(2025, 9, 7),
        date(2025, 9, 8),
        date(2025, 9, 9),
        date(2025, 9, 10),
    ]
    _seed_dim_dates(gold_repo, dates, "seed")
    gold_repo.write_partitioned_atomic(
        pl.DataFrame(schema=arrow_schema_to_polars(GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA)).lazy(),
        "fact_fire_detections",
        ["shard_id", "year", "month"],
        GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        "seed",
        replace_partitions=True,
        target_partitions=[(target_shard, 2025, 9)],
    )

    grid_schema = arrow_schema_to_polars(GOLD_FACT_GRID_DAILY_ARROW_SCHEMA)
    # Construct causal neighbor events around pentagon + 50 extra valid-zero cells for sampling
    grid_rows: list[dict[str, object]] = []

    def _add_grid(
        d: date,
        cell_idx: str,
        *,
        n_det: int,
        frp: float,
        censored: bool = False,
        is_sp: bool = True,
    ) -> None:
        sk = h3.str_to_int(cell_idx)
        sid = shard_owner_for_cell(sk, shard_res=1)
        grid_rows.append(
            {
                "h3_cell_sk": sk,
                "date_key": int(d.strftime("%Y%m%d")),
                "shard_id": sid,
                "year": 2025,
                "month": 9,
                "dominant_obs_mask_key": 8 if n_det > 0 else (4 if censored else 5),
                "weather_key": -1,
                "veg_land_key": -1,
                "observation_status_code": (
                    "FIRE_DETECTED"
                    if n_det > 0
                    else ("CENSORED_CLOUD" if censored else "VALID_ZERO")
                ),
                "is_valid_zero_fire": (n_det == 0 and not censored),
                "is_censored_unobserved": censored,
                "is_sp_finalized": is_sp,
                "total_detections_raw": n_det,
                "modis_detections": 0,
                "viirs_detections": n_det,
                "valid_sensor_passes": 0 if censored else 2,
                "clear_land_fraction": 0.0 if censored else 0.95,
                "cloud_fraction": 1.0 if censored else 0.05,
                "bowtie_glint_fraction": 0.0,
                "sum_frp_raw_mw": frp,
                "sum_frp_harmonized_mw": frp,
                "bias_corrected_frp_mw": frp,
                "pass_normalized_frp_mw": frp / 2.0,
                "max_frp_density_mw_km2": frp / 36.1,
                "mean_confidence_pct": 80.0 if n_det > 0 else None,
            }
        )

    # Ring-1 fires on 09-09 (t-1): r1_a (25 MW) & r1_b (70 MW)
    _add_grid(date(2025, 9, 9), r1_a, n_det=1, frp=25.0)
    _add_grid(date(2025, 9, 9), r1_b, n_det=1, frp=70.0)
    # Same-day Ring-1 fire on 09-10 MUST NOT leak into 09-10 neighbor features!
    _add_grid(date(2025, 9, 10), r1_a, n_det=2, frp=200.0)
    # Ring-2 cell fires twice inside [t-3, t-1] (09-07 and 09-08) -> counts as 1 unique cell!
    # Plus fire on 09-06 (t-4) outside 3-day window!
    _add_grid(date(2025, 9, 6), r2_cell, n_det=1, frp=40.0)
    _add_grid(date(2025, 9, 7), r2_cell, n_det=1, frp=45.0)
    _add_grid(date(2025, 9, 8), r2_cell, n_det=1, frp=50.0)
    # Target pentagon on 09-09 (clear prior obs) and 09-10 (own fire + censored NRT sibling check)
    _add_grid(date(2025, 9, 9), pent, n_det=0, frp=0.0)
    _add_grid(date(2025, 9, 10), pent, n_det=1, frp=30.0)
    # Censored row & unfinalized NRT row on 09-08/09-07 (must NOT be train_eligible)
    _add_grid(date(2025, 9, 8), pent, n_det=0, frp=0.0, censored=True, is_sp=True)
    _add_grid(date(2025, 9, 7), pent, n_det=0, frp=0.0, censored=False, is_sp=False)

    by_sid: dict[str, list[dict[str, object]]] = {}
    for gr in grid_rows:
        by_sid.setdefault(str(gr["shard_id"]), []).append(gr)
    for sid, rows in by_sid.items():
        gold_repo.write_partitioned_atomic(
            pl.DataFrame(rows, schema=grid_schema).lazy(),
            "fact_grid_daily_fire_state",
            ["shard_id", "year", "month"],
            GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
            "seed",
            replace_partitions=True,
            target_partitions=[(sid, 2025, 9)],
        )

    ml_uc = GoldMLFeatureUseCase(gold_repo=gold_repo, negative_sample_rate_valid_zero=0.5)
    ml_uc.build_month_features(target_shard, 2025, 9, "ml-pent-1")

    pent_sk = h3.str_to_int(pent)
    pent_0910 = gold_repo.scan(
        "ml_grid_daily_features",
        filters=(pl.col("h3_cell_sk") == pent_sk) & (pl.col("date_key") == 20250910),
        expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    ).collect()
    assert pent_0910.height == 1
    assert pent_0910["neighbor_ring1_fire_cells_t1"].item() == 2
    assert pent_0910["neighbor_ring1_max_frp_t1"].item() == pytest.approx(70.0)
    assert pent_0910["neighbor_ring2_fire_cells_t3"].item() == 1
    assert pent_0910["valid_sensor_passes_t1"].item() == 2
    assert pent_0910["clear_land_fraction_t1"].item() == pytest.approx(0.95)

    # Ring-2 fire at 09-06 must NOT be included on 09-10 (09-10 only checks [07,08,09])
    # Wait: check 09-09 had 09-06,07,08 fires on Ring-2 AND 09-08 had only 09-06,07 (1 cell)
    pent_0909 = gold_repo.scan(
        "ml_grid_daily_features",
        filters=(pl.col("h3_cell_sk") == pent_sk) & (pl.col("date_key") == 20250909),
        expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    ).collect()
    assert pent_0909["neighbor_ring2_fire_cells_t3"].item() == 1

    # Stratified training set excludes censored & unfinalized NRT rows and computes base rate
    written_samples = ml_uc.build_training_samples([target_shard], 2025, "ml-train-1")
    assert written_samples > 0
    _assert_matches_arrow_contract(
        tmp_path / "gold" / "ml_training_samples",
        GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    )
    samples = gold_repo.scan(
        "ml_training_samples",
        expected_arrow_schema=GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    ).collect()
    assert samples.filter(~pl.col("train_eligible")).is_empty()
    assert samples.filter(pl.col("is_positive_event"))["sampling_prob"].to_list() == pytest.approx(
        [1.0] * samples.filter(pl.col("is_positive_event")).height
    )
    eligible_feats = gold_repo.scan(
        "ml_grid_daily_features",
        filters=pl.col("train_eligible"),
        expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    ).collect()
    expected_base_rate = (
        eligible_feats.filter(pl.col("has_fire_label")).height / eligible_feats.height
    )
    assert 0.0 < expected_base_rate < 1.0
    assert samples["population_base_rate"].to_list() == pytest.approx(
        [expected_base_rate] * samples.height, rel=1e-5
    )

    # Zero-eligible or empty recomputation must cleanly retire stale ml_training_samples leaves
    stale_part = (
        tmp_path / "gold" / "ml_training_samples" / f"shard_id={target_shard}" / "year=2025"
    )
    assert stale_part.exists()
    empty_feats = pl.LazyFrame(
        schema=arrow_schema_to_polars(GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA)
    )
    gold_repo.write_partitioned_atomic(
        empty_feats,
        "ml_grid_daily_features",
        ["shard_id", "year", "month"],
        GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
        "ml-zero-feats",
        replace_partitions=True,
        target_partitions=[(target_shard, 2025, 9)],
    )
    retired_written = ml_uc.build_training_samples([target_shard], 2025, "ml-train-retire")
    assert retired_written == 0
    assert not stale_part.exists()
    assert (
        gold_repo.scan(
            "ml_training_samples",
            expected_arrow_schema=GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
        )
        .collect()
        .is_empty()
    )
