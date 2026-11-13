"""Gold Star/Snowflake contracts, sentinel constants, and PK/FK verification helpers."""

from __future__ import annotations

from datetime import date

import polars as pl

SENTINEL_INT_KEY = -1
SENTINEL_STR_KEY = "-1"
SENTINEL_H3_SK = 0
SENTINEL_REGION_ID = "__sentinel__"
SENTINEL_END_DATE = date(9999, 12, 31)

GOLD_DIMENSION_PKS: dict[str, str] = {
    "dim_date": "date_key",
    "dim_h3_cell": "h3_cell_sk",
    "dim_merra2_grid": "merra2_cell_key",
    "dim_sensor": "sensor_key",
    "dim_observation_mask": "obs_mask_key",
    "dim_weather": "weather_key",
    "dim_vegetation_land": "veg_land_key",
    "dim_fire_event": "fire_event_key",
}


def has_unique_primary_key(df: pl.DataFrame, pk_col: str) -> bool:
    """Returns True iff every row in a Gold dimension has a globally unique primary key."""
    return df.height == df.n_unique(subset=[pk_col])


def find_orphaned_foreign_keys(
    fact_lf: pl.LazyFrame,
    dim_lf: pl.LazyFrame,
    fk_col: str,
    pk_col: str,
) -> pl.DataFrame:
    """Returns distinct fact foreign keys missing from the target Gold dimension."""
    return (
        fact_lf.select(pl.col(fk_col))
        .unique()
        .join(dim_lf.select(pl.col(pk_col).alias(fk_col)), on=fk_col, how="anti")
        .collect(engine="streaming")
    )
