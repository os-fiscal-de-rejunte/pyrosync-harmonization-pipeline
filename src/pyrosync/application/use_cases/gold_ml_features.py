"""Gold ML feature store and stratified training sample builder use case."""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from datetime import date, timedelta

import polars as pl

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
from pyrosync.domain.policies.global_sharding import shard_halo_ids
from pyrosync.domain.policies.ml_features import (
    compute_causal_vegetation_features,
    compute_causal_weather_features,
    compute_cyclic_solar_expressions,
    compute_sparse_neighbor_fire_features,
)
from pyrosync.domain.policies.sp_leakage_guard import (
    assign_sample_weight_expr,
    build_train_eligibility_expr,
)
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort

_PART_COLS_MONTHLY: tuple[str, ...] = ("shard_id", "year", "month")
_PART_COLS_YEARLY: tuple[str, ...] = ("shard_id", "year")


def _month_pairs_between(start_date: date, end_date: date) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    yr, mo = start_date.year, start_date.month
    while (yr, mo) <= (end_date.year, end_date.month):
        pairs.append((yr, mo))
        yr, mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    return pairs


class GoldMLFeatureUseCase:
    """Assembles causal Gold ML feature partitions and stratified training sets."""

    def __init__(
        self,
        gold_repo: PartitionedParquetRepositoryPort,
        *,
        dry_streak_lookback_days: int = 180,
        vi_composite_shift_days: int = 16,
        negative_sample_rate_valid_zero: float = 0.02,
        sp_train_only: bool = True,
        feature_spec_version: str = "v1.0",
    ) -> None:
        if dry_streak_lookback_days < 1:
            raise ValueError(
                f"dry_streak_lookback_days must be >= 1, got {dry_streak_lookback_days}"
            )
        if not 0.0 < negative_sample_rate_valid_zero <= 1.0:
            raise ValueError(
                "negative_sample_rate_valid_zero must be in (0, 1], "
                f"got {negative_sample_rate_valid_zero}"
            )
        self._gold = gold_repo
        self._dry_lookback = dry_streak_lookback_days
        self._vi_shift = vi_composite_shift_days
        self._neg_sample_rate = negative_sample_rate_valid_zero
        self._sp_train_only = sp_train_only
        self._feature_spec_version = feature_spec_version

    def build_month_features(self, shard_id: str, year: int, month: int, run_id: str) -> int:
        """Builds causal ml_grid_daily_features partition for (shard_id, year, month)."""
        _, last_dom = calendar.monthrange(year, month)
        month_start = date(year, month, 1)
        month_end = date(year, month, last_dom)

        grid_schema = arrow_schema_to_polars(GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA)
        target_part = [(shard_id, year, month)]
        fact_grid_lf = self._gold.scan_partitions(
            "fact_grid_daily_fire_state",
            _PART_COLS_MONTHLY,
            target_part,
            expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        )
        if fact_grid_lf.limit(1).collect(engine="streaming").is_empty():
            empty_lf = pl.LazyFrame(schema=grid_schema)
            return self._gold.write_partitioned_atomic(
                empty_lf,
                "ml_grid_daily_features",
                list(_PART_COLS_MONTHLY),
                GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
                run_id,
                replace_partitions=True,
                target_partitions=target_part,
            )

        # Target-month MODIS-equivalent detection flag aggregated lazily from fire detections
        mdl_lf = (
            self._gold.scan_partitions(
                "fact_fire_detections",
                _PART_COLS_MONTHLY,
                target_part,
                columns=["h3_cell_sk", "date_key", "above_modis_equiv_mdl"],
                expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
            )
            .filter(pl.col("h3_cell_sk") != 0)
            .group_by(["h3_cell_sk", "date_key"])
            .agg(pl.col("above_modis_equiv_mdl").any().alias("has_modis_equiv_fire_label"))
        )

        # Static spatial attributes per H3 cell (sentinel excluded)
        h3_cells_lf = self._gold.scan_partitions(
            "dim_h3_cell",
            ["shard_id"],
            [(shard_id,)],
            columns=[
                "h3_cell_sk",
                "merra2_cell_key",
                "centroid_lat",
                "biome_group",
                "static_water_mask",
            ],
            filters=pl.col("h3_cell_sk") != 0,
            expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        ).unique(subset=["h3_cell_sk"], keep="last")

        dim_date_lf = self._gold.scan(
            "dim_date",
            columns=["date_key", "date_utc", "day_of_year"],
            expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA,
        )

        # Base grid-day frame enriched with date + spatial attributes + MDL label
        base_lf = (
            fact_grid_lf.join(mdl_lf, on=["h3_cell_sk", "date_key"], how="left")
            .join(h3_cells_lf, on="h3_cell_sk", how="left")
            .join(dim_date_lf, on="date_key", how="left")
            .with_columns(
                pl.col("has_modis_equiv_fire_label").fill_null(False),
                pl.col("static_water_mask").fill_null(False),
                pl.col("biome_group").fill_null("UNKNOWN"),
                pl.col("centroid_lat").fill_null(0.0).cast(pl.Float64),
                pl.col("merra2_cell_key").fill_null(-1).cast(pl.Int64),
                pl.col("date_utc")
                .fill_null(pl.col("date_key").cast(pl.Utf8).str.to_date("%Y%m%d"))
                .alias("date_utc"),
            )
            .with_columns(
                pl.col("day_of_year")
                .fill_null(pl.col("date_utc").dt.ordinal_day().cast(pl.Int16))
                .alias("day_of_year"),
            )
        )

        # Causal weather lookback across active MERRA-2 cells only
        weather_lookback_start = month_start - timedelta(days=self._dry_lookback + 1)
        weather_months = _month_pairs_between(weather_lookback_start, month_end)
        weather_parts = [(shard_id, yr, mo) for yr, mo in weather_months]
        weather_lf = self._gold.scan_partitions(
            "dim_weather",
            _PART_COLS_MONTHLY,
            weather_parts,
            columns=[
                "merra2_cell_key",
                "date_key",
                "t2m_c",
                "ws10m_ms",
                "wd10m_deg",
                "prectotcorr_mm_day",
                "gwettop_frac",
                "gwetroot_frac",
                "vpd_kpa",
            ],
            filters=pl.col("merra2_cell_key") != -1,
            expected_arrow_schema=GOLD_DIM_WEATHER_ARROW_SCHEMA,
        )
        active_merra_lf = base_lf.filter(pl.col("merra2_cell_key") != -1).select("merra2_cell_key")
        causal_weather_lf = compute_causal_weather_features(
            weather_lf,
            active_merra_lf,
            start_date=month_start,
            end_date=month_end,
            dry_streak_lookback_days=self._dry_lookback,
        )

        # Causal t-1 own-cell observation opportunity + depth-1 halo sparse ring fires
        ring_lookback_start = month_start - timedelta(days=3)
        ring_months = _month_pairs_between(ring_lookback_start, month_end)
        own_prior_parts = [(shard_id, yr, mo) for yr, mo in ring_months]
        prior_obs_lf = (
            self._gold.scan_partitions(
                "fact_grid_daily_fire_state",
                _PART_COLS_MONTHLY,
                own_prior_parts,
                columns=["h3_cell_sk", "date_key", "valid_sensor_passes", "clear_land_fraction"],
                expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
            )
            .with_columns(
                (
                    pl.col("date_key").cast(pl.Utf8).str.to_date("%Y%m%d") + pl.duration(days=1)
                ).alias("_target_date")
            )
            .filter((pl.col("_target_date") >= month_start) & (pl.col("_target_date") <= month_end))
            .with_columns(
                pl.col("_target_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key")
            )
            .group_by(["h3_cell_sk", "date_key"])
            .agg(
                pl.col("valid_sensor_passes").max().cast(pl.UInt8).alias("valid_sensor_passes_t1"),
                pl.col("clear_land_fraction")
                .max()
                .cast(pl.Float32)
                .alias("clear_land_fraction_t1"),
            )
        )

        halo_shards = shard_halo_ids(shard_id, k=1)
        halo_parts = [(sid, yr, mo) for sid in halo_shards for yr, mo in ring_months]
        halo_grid_lf = self._gold.scan_partitions(
            "fact_grid_daily_fire_state",
            _PART_COLS_MONTHLY,
            halo_parts,
            columns=["h3_cell_sk", "date_key", "total_detections_raw", "sum_frp_harmonized_mw"],
            expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        )
        sparse_ring_lf = compute_sparse_neighbor_fire_features(
            halo_grid_lf, start_date=month_start, end_date=month_end
        )

        # Causal shifted vegetation/land + DEM across [year - 1, year]
        veg_parts = [(shard_id, year - 1), (shard_id, year)]
        dim_veg_lf = self._gold.scan_partitions(
            "dim_vegetation_land",
            _PART_COLS_YEARLY,
            veg_parts,
            expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        )
        veg_features_lf = compute_causal_vegetation_features(
            base_lf.select(["h3_cell_sk", "date_key", "date_utc", "biome_group"]).unique(
                subset=["h3_cell_sk", "date_key"]
            ),
            dim_veg_lf,
            year=year,
            vi_composite_shift_days=self._vi_shift,
        ).select(
            [
                "h3_cell_sk",
                "date_key",
                "igbp_code",
                "lc_source_year",
                "fuel_group",
                "ndvi_16d_shifted_lag",
                "ndvi_biome_zscore",
                "percent_tree_cover",
                "elevation_m",
                "slope_deg",
                "aspect_sin",
                "aspect_cos",
            ]
        )

        assembled_lf = (
            base_lf.join(causal_weather_lf, on=["merra2_cell_key", "date_key"], how="left")
            .join(sparse_ring_lf, on=["h3_cell_sk", "date_key"], how="left")
            .join(prior_obs_lf, on=["h3_cell_sk", "date_key"], how="left")
            .join(veg_features_lf, on=["h3_cell_sk", "date_key"], how="left")
            .with_columns(
                (pl.col("total_detections_raw") > 0).alias("has_fire_label"),
                pl.col("sum_frp_harmonized_mw").cast(pl.Float32).alias("frp_harmonized_mw_label"),
                build_train_eligibility_expr(sp_train_only=self._sp_train_only).alias(
                    "train_eligible"
                ),
                assign_sample_weight_expr(sp_train_only=self._sp_train_only).alias("sample_weight"),
                pl.col("consec_dry_days").fill_null(0).cast(pl.Int16),
                pl.col("neighbor_ring1_fire_cells_t1").fill_null(0).cast(pl.UInt16),
                pl.col("neighbor_ring1_max_frp_t1").fill_null(0.0).cast(pl.Float32),
                pl.col("neighbor_ring2_fire_cells_t3").fill_null(0).cast(pl.UInt16),
                pl.col("valid_sensor_passes_t1").fill_null(0).cast(pl.UInt8),
                pl.col("clear_land_fraction_t1").fill_null(0.0).cast(pl.Float32),
                pl.col("igbp_code").fill_null(-1).cast(pl.Int8),
                pl.col("lc_source_year").fill_null(year - 1).cast(pl.Int16),
                pl.col("fuel_group").fill_null("UNKNOWN"),
                *compute_cyclic_solar_expressions(),
                pl.lit(self._feature_spec_version).alias("feature_spec_version"),
            )
            .select(list(grid_schema.names()))
            .cast(grid_schema)
        )

        return self._gold.write_partitioned_atomic(
            assembled_lf,
            "ml_grid_daily_features",
            list(_PART_COLS_MONTHLY),
            GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=target_part,
        )

    def build_training_samples(
        self,
        shard_ids: Sequence[str],
        year: int,
        run_id: str,
        *,
        seed: int = 42,
    ) -> int:
        """Builds stratified (all positives + sampled valid-zero negatives) ml_training_samples."""
        target_shards = sorted(set(shard_ids))
        if not target_shards:
            return 0
        target_parts = [(sid, year, mo) for sid in target_shards for mo in range(1, 13)]
        eligible_lf = self._gold.scan_partitions(
            "ml_grid_daily_features",
            _PART_COLS_MONTHLY,
            target_parts,
            filters=pl.col("train_eligible"),
            expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
        )
        counts = eligible_lf.select(
            pl.len().alias("total"),
            pl.col("has_fire_label").cast(pl.Int64).sum().alias("pos"),
        ).collect(engine="streaming")
        samples_schema = arrow_schema_to_polars(GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA)
        out_parts = [(sid, year) for sid in target_shards]
        total = int(counts["total"].item() or 0)
        if total == 0:
            return self._gold.write_partitioned_atomic(
                pl.LazyFrame(schema=samples_schema),
                "ml_training_samples",
                list(_PART_COLS_YEARLY),
                GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
                run_id,
                replace_partitions=True,
                target_partitions=out_parts,
            )
        pos = int(counts["pos"].item() or 0)
        pop_base_rate = float(pos / total)

        scale = 1_000_000_000
        neg_threshold = max(1, min(scale, round(self._neg_sample_rate * scale)))
        is_sampled_neg = (
            pl.struct(["h3_cell_sk", "date_key"]).hash(seed=seed) % scale
        ) < neg_threshold

        sampled_lf = (
            eligible_lf.filter(pl.col("has_fire_label") | is_sampled_neg)
            .with_columns(
                pl.when(pl.col("has_fire_label"))
                .then(pl.lit("positive_fire"))
                .otherwise(pl.lit("valid_zero_neg"))
                .alias("sampling_stratum"),
                pl.when(pl.col("has_fire_label"))
                .then(pl.lit(1.0, dtype=pl.Float32))
                .otherwise(pl.lit(self._neg_sample_rate, dtype=pl.Float32))
                .alias("sampling_prob"),
                pl.col("has_fire_label").alias("is_positive_event"),
                pl.lit(pop_base_rate, dtype=pl.Float32).alias("population_base_rate"),
            )
            .select(list(samples_schema.names()))
            .cast(samples_schema)
        )

        return self._gold.write_partitioned_atomic(
            sampled_lf,
            "ml_training_samples",
            list(_PART_COLS_YEARLY),
            GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=out_parts,
        )
