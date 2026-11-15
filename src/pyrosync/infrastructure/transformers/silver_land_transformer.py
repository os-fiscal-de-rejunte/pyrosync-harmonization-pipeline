"""Silver land-context transformer building SCD2 intervals from Bronze AppEEARS rasters."""

from __future__ import annotations

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import (
    SILVER_LAND_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import SENTINEL_END_DATE
from pyrosync.domain.contracts.silver_contracts import SILVER_LAND_RULES, SilverLandContract
from pyrosync.domain.contracts.validation import split_valid_and_quarantine
from pyrosync.domain.exceptions import SchemaDriftError
from pyrosync.domain.ports.transformers import SilverTransformerPort

_REQUIRED_BRONZE_APPEEARS_COLS: tuple[str, ...] = (
    "shard_id",
    "year",
    "h3_cell_sk",
    "h3_index",
    "obs_date",
    "lc_source_year",
    "product_id",
    "layer_name",
    "value_raw",
    "slope_deg_raw",
    "aspect_deg_raw",
    "ingestion_id",
    "ingested_at_utc",
)


def _encode_igbp_expr(expr: pl.Expr) -> pl.Expr:
    """Encode finite IGBP values in [0, 17] as Int8; encode invalid non-null values as -1."""
    rounded = expr.round(0)
    return (
        pl.when(rounded.is_null())
        .then(pl.lit(None, dtype=pl.Int8))
        .when(rounded.is_finite() & rounded.is_between(0.0, 17.0))
        .then(rounded.cast(pl.Int8, strict=False))
        .otherwise(pl.lit(-1, dtype=pl.Int8))
    )


class SilverLandTransformer(SilverTransformerPort):
    """Builds non-overlapping SCD2 land-cover, VI, and DEM terrain intervals per H3 Res 6 cell."""

    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        schema = bronze_lf.collect_schema()
        for col_name in _REQUIRED_BRONZE_APPEEARS_COLS:
            if col_name not in schema:
                raise SchemaDriftError(
                    f"Missing required column '{col_name}' for SilverLandTransformer"
                )

        if schema["obs_date"] == pl.Date():
            obs_date_expr = pl.col("obs_date")
        elif schema["obs_date"] == pl.Utf8():
            obs_date_expr = (
                pl.col("obs_date").str.strip_chars().str.to_date("%Y-%m-%d", strict=False)
            )
        else:
            raise SchemaDriftError(
                f"Incompatible dtype for 'obs_date': got {schema['obs_date']}, "
                "expected Date or Utf8"
            )

        layer_lower = pl.col("layer_name").cast(pl.Utf8).str.strip_chars().str.to_lowercase()
        product_lower = pl.col("product_id").cast(pl.Utf8).str.strip_chars().str.to_lowercase()

        pre_rules = {
            "invalid_h3_cell": pl.col("h3_cell_sk").is_not_null(),
            "invalid_obs_date": pl.col("obs_date").is_not_null(),
        }
        pre_valid, pre_bad = split_valid_and_quarantine(
            bronze_lf.with_columns(obs_date_expr.alias("obs_date")),
            pre_rules,
        )

        tagged = pre_valid.with_columns(
            pl.when(
                layer_lower.str.contains("nasadem|cop30_dem|dem")
                | product_lower.str.contains("nasadem|copernicus_dem")
            )
            .then(pl.lit("DEM"))
            .when(
                layer_lower.str.contains("lc_type") | product_lower.str.contains("mcd12q1|mod12q1")
            )
            .then(pl.lit("LC_TYPE1"))
            .when(layer_lower.str.contains("ndvi"))
            .then(pl.lit("NDVI"))
            .when(layer_lower.str.contains("evi"))
            .then(pl.lit("EVI"))
            .when(layer_lower.str.contains("tree") | product_lower.str.contains("mod44b"))
            .then(pl.lit("TREE_COVER"))
            .otherwise(pl.lit("OTHER"))
            .alias("_layer_cat")
        )

        # Static terrain lookup per (shard_id, h3_cell_sk) broadcast across all intervals
        terrain_lf = (
            tagged.filter(pl.col("_layer_cat") == "DEM")
            .group_by(["shard_id", "h3_cell_sk"])
            .agg(
                [
                    pl.col("value_raw").mean().cast(pl.Float32).alias("elevation_m"),
                    pl.col("slope_deg_raw").mean().cast(pl.Float32).alias("slope_deg"),
                    pl.col("aspect_deg_raw").first().cast(pl.Float32).alias("aspect_deg"),
                ]
            )
        )

        # Broadcast valid annual static attributes (LC_Type1 & Percent_Tree_Cover) per cell-year
        valid_lc_mask = pl.col("value_raw").is_finite() & pl.col("value_raw").round(0).is_between(
            0.0, 17.0
        )
        valid_lc_rows = tagged.filter((pl.col("_layer_cat") == "LC_TYPE1") & valid_lc_mask)
        annual_lc_lf = (
            valid_lc_rows.sort(["obs_date", "ingested_at_utc"])
            .unique(subset=["shard_id", "year", "h3_cell_sk"], keep="last")
            .select(
                [
                    pl.col("shard_id"),
                    pl.col("year"),
                    pl.col("h3_cell_sk"),
                    pl.col("value_raw").round(0).cast(pl.Int8).alias("_annual_lc"),
                    pl.col("lc_source_year").cast(pl.Int16).alias("_annual_lc_year"),
                ]
            )
        )
        annual_tree_lf = (
            tagged.filter(pl.col("_layer_cat") == "TREE_COVER")
            .group_by(["shard_id", "year", "h3_cell_sk"])
            .agg(pl.col("value_raw").mean().cast(pl.Float32).alias("_annual_tree_cover"))
        )

        # Cross-year LC fallback per cell if valid annual LC came from a different year in the batch
        cell_lc_fallback_lf = (
            valid_lc_rows.sort(["obs_date", "ingested_at_utc"])
            .unique(subset=["shard_id", "h3_cell_sk"], keep="last")
            .select(
                [
                    pl.col("shard_id"),
                    pl.col("h3_cell_sk"),
                    pl.col("value_raw").round(0).cast(pl.Int8).alias("_cell_lc"),
                    pl.col("lc_source_year").cast(pl.Int16).alias("_cell_lc_year"),
                ]
            )
        )
        cell_tree_fallback_lf = (
            tagged.filter(pl.col("_layer_cat") == "TREE_COVER")
            .group_by(["shard_id", "h3_cell_sk"])
            .agg(
                [
                    pl.col("value_raw").mean().cast(pl.Float32).alias("_cell_tree_cover"),
                ]
            )
        )

        non_dem_rows = tagged.filter(pl.col("_layer_cat") != "DEM")
        dem_only_rows = tagged.filter(pl.col("_layer_cat") == "DEM").join(
            non_dem_rows.select(["shard_id", "h3_cell_sk"]).unique(),
            on=["shard_id", "h3_cell_sk"],
            how="anti",
        )
        interval_source = pl.concat([non_dem_rows, dem_only_rows], how="vertical")

        obs_lc_lf = (
            interval_source.filter(
                (pl.col("_layer_cat") == "LC_TYPE1") & pl.col("value_raw").is_not_null()
            )
            .sort("ingested_at_utc")
            .unique(subset=["shard_id", "year", "h3_cell_sk", "obs_date"], keep="last")
            .select(
                [
                    pl.col("shard_id"),
                    pl.col("year"),
                    pl.col("h3_cell_sk"),
                    pl.col("obs_date"),
                    _encode_igbp_expr(pl.col("value_raw")).alias("_obs_lc"),
                    pl.when(valid_lc_mask)
                    .then(pl.col("lc_source_year").cast(pl.Int16))
                    .otherwise(pl.lit(None, dtype=pl.Int16))
                    .alias("_obs_lc_year"),
                ]
            )
        )
        grouped_dates = (
            interval_source.group_by(["shard_id", "year", "h3_cell_sk", "obs_date"])
            .agg(
                [
                    pl.col("h3_index").first().alias("h3_index"),
                    pl.col("lc_source_year").max().cast(pl.Int16).alias("_batch_lc_year"),
                    pl.col("value_raw")
                    .filter(pl.col("_layer_cat") == "NDVI")
                    .mean()
                    .cast(pl.Float32)
                    .alias("ndvi_16d"),
                    pl.col("value_raw")
                    .filter(pl.col("_layer_cat") == "EVI")
                    .mean()
                    .cast(pl.Float32)
                    .alias("evi_16d"),
                    pl.col("value_raw")
                    .filter(pl.col("_layer_cat") == "TREE_COVER")
                    .mean()
                    .cast(pl.Float32)
                    .alias("_obs_tree_cover"),
                    pl.col("ingestion_id").sort_by("ingested_at_utc").last().alias("ingestion_id"),
                    pl.col("ingested_at_utc").max().alias("ingested_at_utc"),
                ]
            )
            .join(obs_lc_lf, on=["shard_id", "year", "h3_cell_sk", "obs_date"], how="left")
            .join(annual_lc_lf, on=["shard_id", "year", "h3_cell_sk"], how="left")
            .join(annual_tree_lf, on=["shard_id", "year", "h3_cell_sk"], how="left")
            .join(cell_lc_fallback_lf, on=["shard_id", "h3_cell_sk"], how="left")
            .join(cell_tree_fallback_lf, on=["shard_id", "h3_cell_sk"], how="left")
            .join(terrain_lf, on=["shard_id", "h3_cell_sk"], how="left")
            .with_columns(
                pl.col("_obs_lc")
                .fill_null(pl.col("_annual_lc"))
                .fill_null(pl.col("_cell_lc"))
                # Sensible valid land fallback (16 = barren/sparse) only when LC layer was absent
                .fill_null(pl.lit(16, dtype=pl.Int8))
                .cast(pl.Int8)
                .alias("lc_type1_igbp_code"),
                pl.col("_obs_lc_year")
                .fill_null(pl.col("_annual_lc_year"))
                .fill_null(pl.col("_cell_lc_year"))
                .fill_null(pl.col("_batch_lc_year"))
                .fill_null(pl.col("year").cast(pl.Int16))
                .cast(pl.Int16)
                .alias("lc_source_year"),
                pl.col("_obs_tree_cover")
                .fill_null(pl.col("_annual_tree_cover"))
                .fill_null(pl.col("_cell_tree_cover"))
                .cast(pl.Float32)
                .alias("percent_tree_cover"),
                pl.col("obs_date").alias("valid_from_date"),
                pl.lit(SENTINEL_END_DATE, dtype=pl.Date).alias("valid_to_date"),
            )
            .with_columns(
                pl.when(pl.col("percent_tree_cover").is_not_null())
                .then((100.0 - pl.col("percent_tree_cover")).clip(0.0, 100.0))
                .otherwise(pl.lit(None, dtype=pl.Float32))
                .cast(pl.Float32)
                .alias("percent_non_tree_veg"),
                pl.col("lc_type1_igbp_code").is_in([0, 17]).alias("static_water_mask"),
            )
            .drop(
                [
                    "obs_date",
                    "_obs_lc",
                    "_obs_lc_year",
                    "_annual_lc",
                    "_annual_lc_year",
                    "_cell_lc",
                    "_cell_lc_year",
                    "_batch_lc_year",
                    "_obs_tree_cover",
                    "_annual_tree_cover",
                    "_cell_tree_cover",
                ]
            )
        )

        valid_lf, post_bad = split_valid_and_quarantine(
            grouped_dates, SILVER_LAND_RULES, SilverLandContract
        )
        # Recompute contiguous non-overlapping SCD2 intervals strictly AFTER quarantine removal
        valid_lf = valid_lf.sort(
            ["shard_id", "year", "h3_cell_sk", "valid_from_date"]
        ).with_columns(
            pl.col("valid_from_date")
            .shift(-1)
            .over(["shard_id", "year", "h3_cell_sk"])
            .fill_null(pl.lit(SENTINEL_END_DATE, dtype=pl.Date))
            .alias("valid_to_date")
        )
        quarantine_lf = pl.concat([pre_bad, post_bad], how="diagonal_relaxed")

        silver_schema = arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
        aligned_lf = valid_lf.select(list(silver_schema.names())).cast(silver_schema)
        return aligned_lf, quarantine_lf
