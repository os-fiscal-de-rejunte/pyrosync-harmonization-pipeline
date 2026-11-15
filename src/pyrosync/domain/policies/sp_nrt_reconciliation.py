"""SP vs. NRT temporal watermark cutoffs, safety lags, and partition-level superseding."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl


def compute_sp_cutoff_date(max_sp_date: date, safety_lag_days: int = 2) -> date:
    """Subtracts partial-day safety lag from max available SP date."""
    return max_sp_date - timedelta(days=safety_lag_days)


def is_sp_finalized_expr(date_col: str, sp_cutoff: date) -> pl.Expr:
    """Returns boolean expression marking dates cleanly inside confirmed SP coverage."""
    return pl.col(date_col) <= pl.lit(sp_cutoff)


def reconcile_sp_and_nrt_lazy(
    detections_lf: pl.LazyFrame,
    sp_confirmed_cutoffs: dict[str, date],
) -> pl.LazyFrame:
    """Supersedes NRT partitions with SP at (sensor_family, acq_date) grain lazily."""
    cutoff_expr = pl.lit(date(1970, 1, 1))
    for family, cutoff_date in sp_confirmed_cutoffs.items():
        cutoff_expr = (
            pl.when(pl.col("sensor_family") == family)
            .then(pl.lit(cutoff_date))
            .otherwise(cutoff_expr)
        )

    schema = detections_lf.collect_schema()
    over_cols = (
        ["shard_id", "sensor_family", "acq_date"]
        if "shard_id" in schema
        else ["sensor_family", "acq_date"]
    )
    with_bounds = detections_lf.with_columns(
        cutoff_expr.alias("_sp_cutoff"),
        (pl.col("processing_tier") == "SP").any().over(over_cols).alias("_has_sp_day"),
        pl.when(pl.col("processing_tier") == "SP")
        .then(pl.lit(1, dtype=pl.UInt8))
        .otherwise(pl.lit(2, dtype=pl.UInt8))
        .alias("_tier_rank"),
    )

    # Inside confirmed SP window: keep SP strictly (even if SP drops all false alarms -> 0 rows).
    # In transition/NRT window: keep SP if SP exists for that (sensor_family, acq_date), else NRT.
    retained = with_bounds.filter(
        pl.when(pl.col("acq_date") <= pl.col("_sp_cutoff"))
        .then(pl.col("processing_tier") == "SP")
        .otherwise(
            pl.when(pl.col("_has_sp_day"))
            .then(pl.col("processing_tier") == "SP")
            .otherwise(pl.lit(True))
        )
    )

    return (
        retained.sort(
            ["detection_nk", "_tier_rank", "confidence_pct", "ingested_at_utc"],
            descending=[False, False, True, True],
        )
        .filter(pl.int_range(pl.len()).over("detection_nk") == 0)
        .drop(["_sp_cutoff", "_has_sp_day", "_tier_rank"])
    )
