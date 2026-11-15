"""Gold Star/Snowflake harmonization builder with rolling-halo clustering and ghost retirement."""

from __future__ import annotations

import calendar
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import (
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    SENTINEL_H3_SK,
    SENTINEL_INT_KEY,
    SENTINEL_STR_KEY,
)
from pyrosync.domain.models.enums import ObservationStatus, SensorFamily
from pyrosync.domain.models.value_objects import GoldBuildResult
from pyrosync.domain.policies.global_sharding import (
    is_valid_h3_shard,
    shard_halo_ids,
    shard_owner_expr,
)
from pyrosync.domain.policies.observation_mask import (
    DEFAULT_CLEAR_LAND_THRESHOLD,
    DEFAULT_MIN_IPW_CLEAR_FRACTION,
    classify_observation_status_expr,
    detection_opportunity_weight_expr,
    dominant_obs_mask_key_expr,
)
from pyrosync.domain.ports.harmonization import (
    FireEventClusteringStrategyPort,
    FrpCalibrationStrategy,
    GoldMartBuilderPort,
    SpatialGridStrategyPort,
    TemporalReconciliationStrategy,
)
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort


class GoldHarmonizationUseCase(GoldMartBuilderPort):
    """Builds Gold facts and maintains dim_fire_event atomically via Polars streaming."""

    def __init__(
        self,
        silver_repo: PartitionedParquetRepositoryPort,
        gold_repo: PartitionedParquetRepositoryPort,
        temporal_strategy: TemporalReconciliationStrategy,
        spatial_grid_strategy: SpatialGridStrategyPort,
        frp_calibration_strategy: FrpCalibrationStrategy,
        clustering_strategy: FireEventClusteringStrategyPort,
        *,
        h3_resolution: int = 6,
        sub_h3_resolution: int = 8,
        shard_res: int = 1,
        halo_hours: int = 24,
        clear_land_threshold: float = DEFAULT_CLEAR_LAND_THRESHOLD,
        min_ipw_clear_fraction: float = DEFAULT_MIN_IPW_CLEAR_FRACTION,
    ) -> None:
        self._silver = silver_repo
        self._gold = gold_repo
        self._temporal = temporal_strategy
        self._spatial = spatial_grid_strategy
        self._frp = frp_calibration_strategy
        self._clustering = clustering_strategy
        self._h3_res = h3_resolution
        self._sub_h3_res = sub_h3_resolution
        self._shard_res = shard_res
        self._halo_hours = halo_hours
        self._clear_land_threshold = clear_land_threshold
        self._min_ipw_clear_fraction = min_ipw_clear_fraction

    def _capture_prior_event_years(
        self,
        shard_id: str,
        part_filter: pl.Expr,
    ) -> set[int]:
        prior_keys_df = (
            self._gold.scan(
                "fact_fire_detections",
                columns=["fire_event_key"],
                filters=part_filter & (pl.col("fire_event_key") != SENTINEL_STR_KEY),
                expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
            )
            .unique()
            .collect(engine="streaming")
        )
        if prior_keys_df.height == 0:
            return set()
        years_df = (
            self._gold.scan(
                "dim_fire_event",
                columns=["fire_event_key", "year"],
                filters=pl.col("shard_id") == shard_id,
                expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            )
            .join(prior_keys_df.lazy(), on="fire_event_key", how="semi")
            .select("year")
            .unique()
            .collect(engine="streaming")
        )
        return {int(y) for y in years_df["year"].to_list()}

    def build_partition(
        self,
        shard_id: str,
        year: int,
        month: int,
        sp_cutoffs: dict[str, date],
        effective_cutoff_date: date,
        run_id: str,
        *,
        propagate_neighbors: bool = True,
        neighbor_sp_cutoffs: Mapping[str, Mapping[str, date]] | None = None,
    ) -> GoldBuildResult:
        """Builds Gold fact partitions and reconciles dim_fire_event across affected years."""
        halo_shards = shard_halo_ids(shard_id, k=1)
        neighbor_shards = tuple(s for s in halo_shards if s != shard_id)
        part_filter = (
            (pl.col("shard_id") == shard_id) & (pl.col("year") == year) & (pl.col("month") == month)
        )
        _, last_dom = calendar.monthrange(year, month)
        month_start = date(year, month, 1)
        month_end = min(date(year, month, last_dom), effective_cutoff_date)
        halo_start_dt = datetime(year, month, 1, 0, 0, tzinfo=UTC) - timedelta(
            hours=self._halo_hours
        )
        month_start_dt = datetime(year, month, 1, 0, 0, tzinfo=UTC)
        month_end_dt = datetime(
            month_end.year, month_end.month, month_end.day, 23, 59, 59, 999999, tzinfo=UTC
        )

        # Capture prior fire_event_keys & origin years BEFORE overwriting fact_fire_detections
        prior_event_years = self._capture_prior_event_years(shard_id, part_filter)

        # 1. Scan 1-shard halo Silver detections, reconcile SP/NRT, calibrate FRP, enrich grid
        halo_raw_lf = self._silver.scan(
            "silver_firms_detections",
            filters=(
                pl.col("shard_id").is_in(halo_shards)
                & (pl.col("acq_date") >= halo_start_dt.date())
                & (pl.col("acq_date") <= month_end)
            ),
            expected_arrow_schema=SILVER_FIRMS_ARROW_SCHEMA,
        )
        if neighbor_sp_cutoffs:
            override_shards = [nb for nb in neighbor_shards if nb in neighbor_sp_cutoffs]
            if override_shards:
                base_shards = [
                    s for s in halo_shards if s == shard_id or s not in neighbor_sp_cutoffs
                ]
                parts = [
                    self._temporal.reconcile_sp_and_nrt(
                        halo_raw_lf.filter(pl.col("shard_id").is_in(base_shards)),
                        sp_cutoffs,
                    )
                ]
                for nb in override_shards:
                    parts.append(
                        self._temporal.reconcile_sp_and_nrt(
                            halo_raw_lf.filter(pl.col("shard_id") == nb),
                            dict(neighbor_sp_cutoffs[nb]),
                        )
                    )
                reconciled_halo = pl.concat(parts, how="vertical")
            else:
                reconciled_halo = self._temporal.reconcile_sp_and_nrt(halo_raw_lf, sp_cutoffs)
        else:
            reconciled_halo = self._temporal.reconcile_sp_and_nrt(halo_raw_lf, sp_cutoffs)
        calibrated_halo = self._frp.calibrate_frp(reconciled_halo)
        grid_halo = self._spatial.enrich_grid(
            calibrated_halo, h3_resolution=self._h3_res, sub_h3_resolution=self._sub_h3_res
        ).filter(pl.col("acq_datetime_utc").is_between(halo_start_dt, month_end_dt))

        halo_target_lf = grid_halo.filter(
            (pl.col("year") == year)
            & (pl.col("month") == month)
            & (pl.col("acq_date") <= month_end)
        )

        # Strictly acq_date < month_start across the 1-shard halo (no same-month stale leakage)
        prior_committed_events_lf = self._gold.scan(
            "fact_fire_detections",
            columns=["detection_sk", "fire_event_key"],
            filters=(
                pl.col("shard_id").is_in(halo_shards)
                & (pl.col("acq_datetime_utc") >= halo_start_dt)
                & (pl.col("acq_datetime_utc") < month_start_dt)
                & (pl.col("fire_event_key") != SENTINEL_STR_KEY)
            ),
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        )

        clustered_halo_lf, touched_keys_lf = self._clustering.cluster_events(
            halo_target_lf,
            grid_halo,
            shard_id,
            year,
            month,
            prior_committed_events_lf,
        )
        clustered_lf = clustered_halo_lf.filter(pl.col("shard_id") == shard_id)

        dirty_neighbors_set: set[str] = set()
        if propagate_neighbors and neighbor_shards:
            existing_nb_facts = self._gold.scan(
                "fact_fire_detections",
                columns=["detection_sk", "shard_id", "fire_event_key"],
                filters=(
                    pl.col("shard_id").is_in(neighbor_shards)
                    & (pl.col("year") == year)
                    & (pl.col("month") == month)
                ),
                expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
            )
            mismatched_nb_df = (
                existing_nb_facts.join(
                    clustered_halo_lf.filter(pl.col("shard_id") != shard_id).select(
                        [
                            pl.col("detection_nk").cast(pl.UInt64).alias("detection_sk"),
                            pl.col("shard_id"),
                            pl.col("fire_event_key").alias("_new_key"),
                        ]
                    ),
                    on=["detection_sk", "shard_id"],
                    how="inner",
                )
                .filter(pl.col("fire_event_key") != pl.col("_new_key"))
                .select("shard_id")
                .unique()
                .collect(engine="streaming")
            )
            dirty_neighbors_set.update(mismatched_nb_df["shard_id"].to_list())

        touched_years_df = (
            self._gold.scan(
                "dim_fire_event",
                columns=["fire_event_key", "year"],
                filters=pl.col("shard_id") == shard_id,
                expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            )
            .join(
                touched_keys_lf.select(pl.col("fire_event_key").cast(pl.Utf8)).unique(),
                on="fire_event_key",
                how="semi",
            )
            .select("year")
            .unique()
            .collect(engine="streaming")
        )
        touched_event_years = {int(y) for y in touched_years_df["year"].to_list()}

        # 2. Scan conformed & partitioned dimensions + Silver masks
        masks_lf = self._silver.scan(
            "silver_observation_masks",
            filters=part_filter,
            expected_arrow_schema=SILVER_MASKS_ARROW_SCHEMA,
        )
        weather_lf = self._gold.scan(
            "dim_weather",
            filters=part_filter,
            expected_arrow_schema=GOLD_DIM_WEATHER_ARROW_SCHEMA,
        )
        veg_lf = self._gold.scan(
            "dim_vegetation_land",
            filters=(pl.col("shard_id") == shard_id) & (pl.col("year") == year),
            expected_arrow_schema=GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        )
        h3_dim_halo_lf = self._gold.scan(
            "dim_h3_cell",
            filters=pl.col("shard_id").is_in(halo_shards),
            expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        )
        h3_dim_lf = h3_dim_halo_lf.filter(pl.col("shard_id") == shard_id)
        h3_dim_lookup_lf = (
            h3_dim_halo_lf.with_columns((pl.col("shard_id") == shard_id).alias("_is_self"))
            .sort("_is_self", descending=True)
            .unique(subset=["h3_cell_sk"], keep="first")
            .drop("_is_self")
        )
        sensor_dim_lf = self._gold.scan(
            "dim_sensor",
            expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA,
        )
        dim_date_lf = self._gold.scan(
            "dim_date",
            expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA,
        )

        # 3. Aggregate daily observation mask metrics
        daily_mask_lf = (
            masks_lf.group_by(["shard_id", "year", "month", "h3_cell_sk", "obs_date"])
            .agg(
                [
                    pl.col("clear_land_px").sum(),
                    pl.col("fire_px").sum(),
                    pl.col("cloud_px").sum(),
                    (pl.col("bowtie_px") + pl.col("glint_px")).sum().alias("geometry_censored_px"),
                    pl.col("water_px").sum(),
                    pl.col("total_px").sum(),
                    pl.when(pl.col("clear_land_fraction") >= self._clear_land_threshold)
                    .then(1)
                    .otherwise(0)
                    .sum()
                    .cast(pl.UInt8)
                    .alias("valid_sensor_passes"),
                    pl.col("max_fire_mask_code").max().cast(pl.Int8).alias("max_fire_mask_code"),
                ]
            )
            .with_columns(
                ((pl.col("clear_land_px") + pl.col("fire_px")) / pl.col("total_px").clip(1))
                .cast(pl.Float32)
                .alias("clear_land_fraction"),
                (pl.col("cloud_px") / pl.col("total_px").clip(1))
                .cast(pl.Float32)
                .alias("cloud_fraction"),
                (pl.col("geometry_censored_px") / pl.col("total_px").clip(1))
                .cast(pl.Float32)
                .alias("bowtie_glint_fraction"),
            )
            .with_columns(
                detection_opportunity_weight_expr(
                    "clear_land_fraction", self._min_ipw_clear_fraction
                ).alias("detection_opportunity_weight")
            )
        )

        # 4. Join Fact Detections strictly with sorted SCD Type 2 join_asof and sentinel fallbacks
        veg_right = veg_lf.select(
            [
                "h3_cell_sk",
                "veg_land_key",
                "lc_type1_igbp_code",
                "valid_from_date",
                "valid_to_date",
            ]
        ).sort(["valid_from_date", "h3_cell_sk"])
        sensor_right = sensor_dim_lf.select(
            ["sensor_code", "sensor_key", "valid_from_date", "valid_to_date"]
        ).sort(["valid_from_date", "sensor_code"])

        fact_det_schema = arrow_schema_to_polars(GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA)
        enriched_detections = (
            clustered_lf.join(
                h3_dim_lookup_lf.select(
                    [
                        "h3_cell_sk",
                        "merra2_cell_key",
                        pl.col("h3_cell_sk").alias("_matched_h3"),
                    ]
                ),
                on="h3_cell_sk",
                how="left",
            )
            .with_columns(
                pl.col("_matched_h3")
                .fill_null(pl.lit(SENTINEL_H3_SK, dtype=pl.UInt64))
                .alias("h3_cell_sk")
            )
            .drop("_matched_h3")
            .join(
                daily_mask_lf.select(
                    [
                        "h3_cell_sk",
                        "obs_date",
                        "clear_land_fraction",
                        "detection_opportunity_weight",
                    ]
                ),
                left_on=["h3_cell_sk", "acq_date"],
                right_on=["h3_cell_sk", "obs_date"],
                how="left",
            )
            .with_columns(
                pl.col("acq_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key"),
                pl.col("clear_land_fraction").fill_null(1.0).cast(pl.Float32),
                pl.col("detection_opportunity_weight").fill_null(1.0).cast(pl.Float32),
                pl.when(pl.col("confidence_pct") >= 80)
                .then(pl.lit(9, dtype=pl.Int16))
                .when(pl.col("confidence_pct") >= 30)
                .then(pl.lit(8, dtype=pl.Int16))
                .otherwise(pl.lit(7, dtype=pl.Int16))
                .alias("obs_mask_key"),
            )
            .join(
                weather_lf.select(["merra2_cell_key", "date_key", "weather_key"]),
                on=["merra2_cell_key", "date_key"],
                how="left",
            )
            .sort(["acq_date", "sensor_code"])
            .join_asof(
                sensor_right,
                left_on="acq_date",
                right_on="valid_from_date",
                by="sensor_code",
                strategy="backward",
            )
            .with_columns(
                pl.when(
                    pl.col("sensor_key").is_not_null()
                    & (pl.col("acq_date") <= pl.col("valid_to_date"))
                )
                .then(pl.col("sensor_key"))
                .otherwise(pl.lit(SENTINEL_INT_KEY, dtype=pl.Int16))
                .alias("sensor_key")
            )
            .drop(["valid_from_date", "valid_to_date"])
            .sort(["acq_date", "h3_cell_sk"])
            .join_asof(
                veg_right.select(
                    ["h3_cell_sk", "veg_land_key", "valid_from_date", "valid_to_date"]
                ),
                left_on="acq_date",
                right_on="valid_from_date",
                by="h3_cell_sk",
                strategy="backward",
            )
            .with_columns(
                pl.when(
                    pl.col("veg_land_key").is_not_null()
                    & (pl.col("acq_date") < pl.col("valid_to_date"))
                )
                .then(pl.col("veg_land_key"))
                .otherwise(pl.lit(SENTINEL_INT_KEY, dtype=pl.Int64))
                .alias("veg_land_key"),
                pl.col("weather_key").fill_null(SENTINEL_INT_KEY).cast(pl.Int64),
                pl.col("fire_event_key").fill_null(SENTINEL_STR_KEY).cast(pl.Utf8),
                pl.col("detection_nk").alias("detection_sk"),
            )
            .drop(["valid_from_date", "valid_to_date"])
            .select(list(fact_det_schema.names()))
            .cast(fact_det_schema)
        )

        # 5. Build Fact Grid Daily Fire State across (dim_h3_cell x dim_date)
        all_sp_cutoff = (
            min(sp_cutoffs.get(fam.value, date(1970, 1, 1)) for fam in SensorFamily)
            if sp_cutoffs
            else date(1970, 1, 1)
        )
        month_dates_lf = dim_date_lf.filter(
            (pl.col("date_key") != SENTINEL_INT_KEY)
            & (pl.col("year") == year)
            & (pl.col("month") == month)
            & (pl.col("date_utc") >= month_start)
            & (pl.col("date_utc") <= month_end)
        ).select(["date_key", "date_utc", "year", "month"])

        grid_scaffold_lf = h3_dim_lf.select(
            ["h3_cell_sk", "shard_id", "merra2_cell_key", "static_water_mask"]
        ).join(month_dates_lf, how="cross")

        det_daily_agg = enriched_detections.group_by(["h3_cell_sk", "date_key"]).agg(
            [
                pl.len().cast(pl.UInt32).alias("total_detections_raw"),
                pl.col("source_product")
                .str.starts_with("MODIS")
                .sum()
                .cast(pl.UInt32)
                .alias("modis_detections"),
                pl.col("source_product")
                .str.starts_with("VIIRS")
                .sum()
                .cast(pl.UInt32)
                .alias("viirs_detections"),
                pl.col("frp_raw_mw").sum().cast(pl.Float32).alias("sum_frp_raw_mw"),
                pl.col("frp_harmonized_mw").sum().cast(pl.Float32).alias("sum_frp_harmonized_mw"),
                pl.col("frp_density_mw_km2").max().cast(pl.Float32).alias("max_frp_density_mw_km2"),
                pl.col("confidence_pct")
                .cast(pl.Float32)
                .mean()
                .cast(pl.Float32)
                .alias("mean_confidence_pct"),
            ]
        )

        fact_grid_schema = arrow_schema_to_polars(GOLD_FACT_GRID_DAILY_ARROW_SCHEMA)
        grid_daily_state_lf = (
            grid_scaffold_lf.join(
                det_daily_agg,
                on=["h3_cell_sk", "date_key"],
                how="left",
            )
            .join(
                daily_mask_lf,
                left_on=["shard_id", "year", "month", "h3_cell_sk", "date_utc"],
                right_on=["shard_id", "year", "month", "h3_cell_sk", "obs_date"],
                how="left",
            )
            .join(
                weather_lf.select(["merra2_cell_key", "date_key", "weather_key"]),
                on=["merra2_cell_key", "date_key"],
                how="left",
            )
            .sort(["date_utc", "h3_cell_sk"])
            .join_asof(
                veg_right,
                left_on="date_utc",
                right_on="valid_from_date",
                by="h3_cell_sk",
                strategy="backward",
            )
            .with_columns(
                pl.when(
                    pl.col("veg_land_key").is_not_null()
                    & (pl.col("date_utc") < pl.col("valid_to_date"))
                )
                .then(pl.col("veg_land_key"))
                .otherwise(pl.lit(SENTINEL_INT_KEY, dtype=pl.Int64))
                .alias("veg_land_key"),
                (
                    pl.col("static_water_mask")
                    | (
                        pl.when(
                            pl.col("veg_land_key").is_not_null()
                            & (pl.col("date_utc") < pl.col("valid_to_date"))
                        )
                        .then(pl.col("lc_type1_igbp_code"))
                        .otherwise(pl.lit(16, dtype=pl.Int8))
                        .is_in([0, 17])
                    )
                ).alias("static_water_mask"),
                pl.col("weather_key").fill_null(SENTINEL_INT_KEY).cast(pl.Int64),
                pl.col("total_detections_raw").fill_null(0).cast(pl.UInt32),
                pl.col("modis_detections").fill_null(0).cast(pl.UInt32),
                pl.col("viirs_detections").fill_null(0).cast(pl.UInt32),
                pl.col("valid_sensor_passes").fill_null(0).cast(pl.UInt8),
                pl.col("clear_land_fraction").fill_null(0.0).cast(pl.Float32),
                pl.col("cloud_fraction").fill_null(0.0).cast(pl.Float32),
                pl.col("bowtie_glint_fraction").fill_null(0.0).cast(pl.Float32),
                pl.col("detection_opportunity_weight").fill_null(1.0).cast(pl.Float32),
                pl.col("sum_frp_raw_mw").fill_null(0.0).cast(pl.Float32),
                pl.col("sum_frp_harmonized_mw").fill_null(0.0).cast(pl.Float32),
                pl.col("max_frp_density_mw_km2").fill_null(0.0).cast(pl.Float32),
                (pl.col("date_utc") <= pl.lit(all_sp_cutoff)).alias("is_sp_finalized"),
            )
            .drop(["valid_from_date", "valid_to_date", "lc_type1_igbp_code"])
            .with_columns(
                classify_observation_status_expr(self._clear_land_threshold).alias(
                    "observation_status_code"
                )
            )
            .with_columns(
                (
                    pl.col("observation_status_code") == ObservationStatus.OBSERVED_NO_FIRE.value
                ).alias("is_valid_zero_fire"),
                pl.col("observation_status_code")
                .is_in(
                    [
                        ObservationStatus.UNOBSERVED_CLOUD.value,
                        ObservationStatus.UNOBSERVED_BOWTIE_GLINT.value,
                        ObservationStatus.UNOBSERVED_NO_PASS.value,
                    ]
                )
                .alias("is_censored_unobserved"),
                dominant_obs_mask_key_expr().alias("dominant_obs_mask_key"),
                (pl.col("sum_frp_harmonized_mw") * pl.col("detection_opportunity_weight"))
                .cast(pl.Float32)
                .alias("bias_corrected_frp_mw"),
                (
                    (pl.col("sum_frp_harmonized_mw") * pl.col("detection_opportunity_weight"))
                    / pl.col("valid_sensor_passes").clip(1)
                )
                .cast(pl.Float32)
                .alias("pass_normalized_frp_mw"),
            )
            .select(list(fact_grid_schema.names()))
            .cast(fact_grid_schema)
        )

        # 6. Atomic fact commits (retiring stale NRT targets even on 0-detection SP backfills)
        target_scope: list[tuple[str | int, ...]] = [(shard_id, year, month)]
        det_rows = self._gold.write_partitioned_atomic(
            enriched_detections,
            dataset_name="fact_fire_detections",
            partition_cols=["shard_id", "year", "month"],
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
            run_id=run_id,
            replace_partitions=True,
            target_partitions=target_scope,
        )
        grid_rows = self._gold.write_partitioned_atomic(
            grid_daily_state_lf,
            dataset_name="fact_grid_daily_fire_state",
            partition_cols=["shard_id", "year", "month"],
            expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
            run_id=run_id,
            replace_partitions=True,
            target_partitions=target_scope,
        )

        # 7. Recompute dim_fire_event over surviving halo facts and detect dirty neighbors
        migrated_out_keys, affected_years = self._reconcile_dim_fire_event(
            shard_id=shard_id,
            year=year,
            prior_event_years=prior_event_years,
            touched_event_years=touched_event_years,
            sensor_dim_lf=sensor_dim_lf,
            run_id=run_id,
        )
        if propagate_neighbors and neighbor_shards and migrated_out_keys:
            stale_nb_df = (
                self._gold.scan(
                    "fact_fire_detections",
                    columns=["shard_id"],
                    filters=(
                        pl.col("shard_id").is_in(neighbor_shards)
                        & pl.col("fire_event_key").is_in(list(migrated_out_keys))
                    ),
                    expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
                )
                .unique()
                .collect(engine="streaming")
            )
            dirty_neighbors_set.update(stale_nb_df["shard_id"].to_list())

        owner_shards: tuple[str, ...] = ()
        if is_valid_h3_shard(shard_id):
            owner_df = (
                clustered_lf.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)
                .select(pl.col("fire_event_key").str.split("_").list.first().alias("_owner"))
                .filter(pl.col("_owner") != shard_id)
                .unique()
                .collect(engine="streaming")
            )
            owner_shards = tuple(sorted(owner_df["_owner"].to_list()))

        return GoldBuildResult(
            det_rows=det_rows,
            grid_rows=grid_rows,
            dirty_neighbor_shards=tuple(sorted(dirty_neighbors_set)) if propagate_neighbors else (),
            migrated_out_keys=migrated_out_keys,
            touched_owner_shards=owner_shards,
            affected_years=affected_years,
        )

    def reconcile_event_owners(
        self,
        owner_shards: Sequence[str],
        years: Sequence[int],
        run_id: str,
    ) -> None:
        """Refreshes dim_fire_event partitions for external neighbor owner shards."""
        if not owner_shards:
            return
        sensor_dim_lf = self._gold.scan(
            "dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA
        )
        fallback_year = max(years) if years else date.today().year
        for owner_id in sorted(set(owner_shards)):
            existing_yrs_df = (
                self._gold.scan(
                    "dim_fire_event",
                    columns=["year"],
                    filters=pl.col("shard_id") == owner_id,
                    expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
                )
                .unique()
                .collect(engine="streaming")
            )
            existing_yrs = {int(y) for y in existing_yrs_df["year"].to_list()}
            anchor_year = max(existing_yrs) if existing_yrs else fallback_year
            self._reconcile_dim_fire_event(
                shard_id=owner_id,
                year=anchor_year,
                prior_event_years=existing_yrs,
                touched_event_years=set(years),
                sensor_dim_lf=sensor_dim_lf,
                run_id=run_id,
            )

    def _reconcile_dim_fire_event(
        self,
        *,
        shard_id: str,
        year: int,
        prior_event_years: set[int],
        touched_event_years: set[int],
        sensor_dim_lf: pl.LazyFrame,
        run_id: str,
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        halo_shards = shard_halo_ids(shard_id, k=1)
        surviving_clustered = self._gold.scan(
            "fact_fire_detections",
            columns=[
                "detection_sk",
                "shard_id",
                "h3_cell_sk",
                "fire_event_key",
                "sensor_key",
                "acq_datetime_utc",
                "h3_index_res7",
                "frp_harmonized_mw",
            ],
            filters=(
                pl.col("shard_id").is_in(halo_shards)
                & (pl.col("fire_event_key") != SENTINEL_STR_KEY)
            ),
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        )
        owner_expr = (
            shard_owner_expr(
                "_origin_h3_sk",
                shard_res=self._shard_res,
                fallback_col="_origin_row_shard",
            )
            if is_valid_h3_shard(shard_id)
            else pl.col("_origin_row_shard")
        )
        event_schema = arrow_schema_to_polars(GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA)
        recomputed_lf = (
            surviving_clustered.join(
                sensor_dim_lf.select(["sensor_key", "instrument"]),
                on="sensor_key",
                how="left",
            )
            .group_by(["fire_event_key"])
            .agg(
                [
                    pl.col("h3_cell_sk")
                    .sort_by(["acq_datetime_utc", "detection_sk"])
                    .first()
                    .alias("_origin_h3_sk"),
                    pl.col("shard_id")
                    .sort_by(["acq_datetime_utc", "detection_sk"])
                    .first()
                    .alias("_origin_row_shard"),
                    pl.col("acq_datetime_utc").min().alias("start_datetime_utc"),
                    pl.col("acq_datetime_utc").max().alias("end_datetime_utc"),
                    pl.col("h3_index_res7")
                    .sort_by(["frp_harmonized_mw", "detection_sk"], descending=[True, False])
                    .first()
                    .alias("centroid_h3_res7"),
                    pl.len().cast(pl.UInt32).alias("detection_count"),
                    pl.col("frp_harmonized_mw")
                    .max()
                    .cast(pl.Float32)
                    .alias("peak_frp_harmonized_mw"),
                    (pl.col("frp_harmonized_mw").sum() * 3.6)
                    .cast(pl.Float32)
                    .alias("total_fre_gj_proxy"),
                    (pl.col("instrument") == "MODIS")
                    .any()
                    .fill_null(False)
                    .alias("observed_by_modis"),
                    (pl.col("instrument") == "VIIRS")
                    .any()
                    .fill_null(False)
                    .alias("observed_by_viirs"),
                ]
            )
            .with_columns(owner_expr.alias("_owner_shard"))
            .filter(pl.col("_owner_shard") == shard_id)
            .with_columns(
                pl.lit(shard_id, dtype=pl.Utf8).alias("shard_id"),
                pl.col("start_datetime_utc").dt.year().cast(pl.Int16).alias("year"),
                pl.col("start_datetime_utc").dt.month().cast(pl.Int8).alias("month"),
                (
                    (
                        pl.col("end_datetime_utc") - pl.col("start_datetime_utc")
                    ).dt.total_microseconds()
                    / 3_600_000_000.0
                )
                .cast(pl.Float32)
                .alias("duration_hours"),
            )
            .select(list(event_schema.names()))
            .cast(event_schema)
        )
        new_years_df = recomputed_lf.select("year").unique().collect(engine="streaming")
        new_event_years = {int(y) for y in new_years_df["year"].to_list()}
        affected_years = sorted(prior_event_years | touched_event_years | new_event_years | {year})

        existing_keys_df = (
            self._gold.scan(
                "dim_fire_event",
                columns=["fire_event_key"],
                filters=(pl.col("shard_id") == shard_id) & pl.col("year").is_in(affected_years),
                expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            )
            .unique()
            .collect(engine="streaming")
        )
        existing_owner_keys = set(existing_keys_df["fire_event_key"].to_list())

        target_events_lf = recomputed_lf.filter(pl.col("year").is_in(affected_years))
        surviving_keys_df = (
            target_events_lf.select("fire_event_key").unique().collect(engine="streaming")
        )
        surviving_owner_keys = set(surviving_keys_df["fire_event_key"].to_list())

        self._gold.write_partitioned_atomic(
            target_events_lf,
            dataset_name="dim_fire_event",
            partition_cols=["shard_id", "year"],
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            run_id=run_id,
            replace_partitions=True,
            target_partitions=[(shard_id, y) for y in affected_years],
        )
        migrated_out = tuple(sorted(existing_owner_keys - surviving_owner_keys))
        return migrated_out, tuple(affected_years)
