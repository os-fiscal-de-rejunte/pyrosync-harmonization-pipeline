"""Observation mask classification, zero-fire vs. censored precedence, and IPW weights."""

from __future__ import annotations

import polars as pl

from pyrosync.domain.models.enums import ObservationStatus

DEFAULT_CLEAR_LAND_THRESHOLD: float = 0.50
DEFAULT_MIN_IPW_CLEAR_FRACTION: float = 0.10


def detection_opportunity_weight_expr(
    clear_land_frac_col: str = "clear_land_fraction",
    min_floor: float = DEFAULT_MIN_IPW_CLEAR_FRACTION,
) -> pl.Expr:
    """Inverse-probability opportunity weight bounded at 1/min_floor."""
    return (1.0 / pl.col(clear_land_frac_col).clip(min_floor, 1.0)).cast(pl.Float32)


def classify_observation_status_expr(
    clear_land_threshold: float = DEFAULT_CLEAR_LAND_THRESHOLD,
) -> pl.Expr:
    """Evaluates Fire > Water > Observed No-Fire > No Pass > Cloud > Bow-Tie/Glint."""
    return (
        pl.when(pl.col("total_detections_raw") > 0)
        .then(pl.lit(ObservationStatus.OBSERVED_FIRE.value))
        .when(pl.col("static_water_mask"))
        .then(pl.lit(ObservationStatus.NON_BURNABLE_WATER.value))
        .when(
            (pl.col("valid_sensor_passes") >= 1)
            & (pl.col("clear_land_fraction") >= clear_land_threshold)
        )
        .then(pl.lit(ObservationStatus.OBSERVED_NO_FIRE.value))
        .when(pl.col("valid_sensor_passes") == 0)
        .then(pl.lit(ObservationStatus.UNOBSERVED_NO_PASS.value))
        .when(pl.col("cloud_fraction") >= pl.col("bowtie_glint_fraction"))
        .then(pl.lit(ObservationStatus.UNOBSERVED_CLOUD.value))
        .otherwise(pl.lit(ObservationStatus.UNOBSERVED_BOWTIE_GLINT.value))
    )


def dominant_obs_mask_key_expr() -> pl.Expr:
    """Maps cell-day observation status to canonical dim_observation_mask surrogate key."""
    return (
        pl.when(pl.col("observation_status_code") == ObservationStatus.OBSERVED_FIRE.value)
        .then(pl.col("max_fire_mask_code").fill_null(8).cast(pl.Int16))
        .when(pl.col("observation_status_code") == ObservationStatus.NON_BURNABLE_WATER.value)
        .then(pl.lit(3, dtype=pl.Int16))
        .when(pl.col("observation_status_code") == ObservationStatus.OBSERVED_NO_FIRE.value)
        .then(pl.lit(5, dtype=pl.Int16))
        .when(pl.col("observation_status_code") == ObservationStatus.UNOBSERVED_CLOUD.value)
        .then(pl.lit(4, dtype=pl.Int16))
        .when(pl.col("observation_status_code") == ObservationStatus.UNOBSERVED_BOWTIE_GLINT.value)
        .then(pl.lit(1, dtype=pl.Int16))
        .otherwise(pl.lit(-1, dtype=pl.Int16))
    )
