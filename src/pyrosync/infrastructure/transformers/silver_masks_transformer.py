"""Silver observation-masks transformer aggregating MODIS and VIIRS L3/L2 QA pixels to H3."""

from __future__ import annotations

import pandera.polars as pa_pl
import polars as pl
import polars_h3 as plh3
from pandera.typing import polars as pat

from pyrosync.domain.contracts.arrow_schemas import (
    SILVER_MASKS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.silver_contracts import SILVER_MASKS_RULES, SilverMasksContract
from pyrosync.domain.contracts.validation import split_valid_and_quarantine
from pyrosync.domain.exceptions import SchemaDriftError
from pyrosync.domain.policies.qa_bitmask import classify_mask_pixels
from pyrosync.domain.ports.transformers import SilverTransformerPort


class _BronzeMasksInputContract(pa_pl.DataFrameModel):
    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    month: pat.Series[pl.Int8]
    obs_date: pat.Series[pl.Date]
    sensor_code: pat.Series[pl.Utf8]
    latitude: pat.Series[pl.Float64]
    longitude: pat.Series[pl.Float64]
    fire_mask_code: pat.Series[pl.UInt8]
    qa_raw: pat.Series[pl.UInt32]
    processing_tier: pat.Series[pl.Utf8]
    source_product: pat.Series[pl.Utf8]
    ingestion_id: pat.Series[pl.Utf8]


class _BronzeCompactMasksInputContract(pa_pl.DataFrameModel):
    shard_id: pat.Series[pl.Utf8]
    year: pat.Series[pl.Int16]
    month: pat.Series[pl.Int8]
    obs_date: pat.Series[pl.Date]
    h3_cell_sk: pat.Series[pl.UInt64]
    sensor_code: pat.Series[pl.Utf8]
    clear_land_px: pat.Series[pl.UInt32]
    fire_px: pat.Series[pl.UInt32]
    cloud_px: pat.Series[pl.UInt32]
    bowtie_px: pat.Series[pl.UInt32]
    glint_px: pat.Series[pl.UInt32]
    water_px: pat.Series[pl.UInt32]
    unprocessed_px: pat.Series[pl.UInt32]
    total_px: pat.Series[pl.UInt32]
    qa_valid_px: pat.Series[pl.UInt32]
    max_fire_mask_code: pat.Series[pl.Int8]
    processing_tier: pat.Series[pl.Utf8]
    ingestion_id: pat.Series[pl.Utf8]


_GROUP_COLS = [
    "shard_id",
    "year",
    "month",
    "obs_date",
    "h3_cell_sk",
    "sensor_code",
    "sensor_family",
    "processing_tier",
]


class SilverMasksTransformer(SilverTransformerPort):
    """Aggregates Bronze pixel or compact mask LazyFrames into H3 Silver observation masks."""

    def __init__(self, h3_res: int = 6, *, grid_resolution: int | None = None) -> None:
        self._h3_res = grid_resolution if grid_resolution is not None else h3_res

    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        in_schema = bronze_lf.collect_schema()
        if "ingested_at_utc" not in in_schema:
            raise SchemaDriftError(
                "Missing required column 'ingested_at_utc' for SilverMasksTransformer"
            )

        if "clear_land_px" in in_schema and "total_px" in in_schema:
            return self._transform_compact_cells(bronze_lf)
        return self._transform_pixels(bronze_lf)

    def _transform_compact_cells(
        self,
        bronze_lf: pl.LazyFrame,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        px_sum = (
            pl.col("clear_land_px").cast(pl.UInt64)
            + pl.col("fire_px").cast(pl.UInt64)
            + pl.col("cloud_px").cast(pl.UInt64)
            + pl.col("bowtie_px").cast(pl.UInt64)
            + pl.col("glint_px").cast(pl.UInt64)
            + pl.col("water_px").cast(pl.UInt64)
            + pl.col("unprocessed_px").cast(pl.UInt64)
        )
        compact_rules = {
            "zero_total_px": pl.col("total_px") > 0,
            "invalid_h3_cell": pl.col("h3_cell_sk") != 0,
            "inconsistent_pixel_sum": px_sum == pl.col("total_px").cast(pl.UInt64),
            "invalid_qa_valid_px": pl.col("qa_valid_px") <= pl.col("total_px"),
            "invalid_fire_mask_range": pl.col("max_fire_mask_code").is_between(0, 9),
        }
        valid_compact_lf, bad_compact_lf = split_valid_and_quarantine(
            bronze_lf,
            compact_rules,
            _BronzeCompactMasksInputContract,
        )
        with_family = valid_compact_lf.with_columns(
            pl.when(pl.col("sensor_code").str.to_uppercase().str.starts_with("MODIS"))
            .then(pl.lit("MODIS"))
            .otherwise(pl.lit("VIIRS"))
            .alias("sensor_family")
        )
        dedup_cols = list(_GROUP_COLS)
        if "tile_id" in with_family.collect_schema():
            dedup_cols.append("tile_id")
        deduped = with_family.sort("ingested_at_utc").unique(subset=dedup_cols, keep="last")
        aggregated = deduped.group_by(_GROUP_COLS).agg(
            [
                pl.col("clear_land_px").sum().cast(pl.UInt32).alias("clear_land_px"),
                pl.col("fire_px").sum().cast(pl.UInt32).alias("fire_px"),
                pl.col("cloud_px").sum().cast(pl.UInt32).alias("cloud_px"),
                pl.col("bowtie_px").sum().cast(pl.UInt32).alias("bowtie_px"),
                pl.col("glint_px").sum().cast(pl.UInt32).alias("glint_px"),
                pl.col("water_px").sum().cast(pl.UInt32).alias("water_px"),
                pl.col("unprocessed_px").sum().cast(pl.UInt32).alias("unprocessed_px"),
                pl.col("total_px").sum().cast(pl.UInt32).alias("total_px"),
                pl.col("qa_valid_px").sum().cast(pl.UInt32).alias("_qa_valid_px"),
                pl.col("max_fire_mask_code").max().cast(pl.Int8).alias("max_fire_mask_code"),
                pl.col("ingestion_id").sort_by("ingested_at_utc").last().alias("ingestion_id"),
                pl.col("ingested_at_utc").max().alias("ingested_at_utc"),
            ]
        )
        return self._finalize_silver_masks(aggregated, bad_compact_lf)

    def _transform_pixels(
        self,
        bronze_lf: pl.LazyFrame,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        pixel_rules = {
            "invalid_lat": pl.col("latitude").is_finite()
            & pl.col("latitude").is_between(-90.0, 90.0),
            "invalid_lon": (
                pl.col("longitude").is_finite() & pl.col("longitude").is_between(-180.0, 180.0)
            ),
            "invalid_fire_mask_range": pl.col("fire_mask_code").is_between(0, 9),
        }
        valid_pixels_lf, bad_pixels_lf = split_valid_and_quarantine(
            bronze_lf,
            pixel_rules,
            _BronzeMasksInputContract,
        )

        classified = valid_pixels_lf.with_columns(
            plh3.latlng_to_cell(
                "latitude", "longitude", self._h3_res, return_dtype=pl.UInt64
            ).alias("h3_cell_sk")
        ).pipe(classify_mask_pixels)

        aggregated = classified.group_by(_GROUP_COLS).agg(
            [
                pl.col("_is_clear_land").sum().cast(pl.UInt32).alias("clear_land_px"),
                pl.col("_is_fire").sum().cast(pl.UInt32).alias("fire_px"),
                pl.col("_is_cloud").sum().cast(pl.UInt32).alias("cloud_px"),
                pl.col("_is_bowtie").sum().cast(pl.UInt32).alias("bowtie_px"),
                pl.col("_is_glint").sum().cast(pl.UInt32).alias("glint_px"),
                pl.col("_is_water").sum().cast(pl.UInt32).alias("water_px"),
                pl.col("_is_unprocessed").sum().cast(pl.UInt32).alias("unprocessed_px"),
                pl.len().cast(pl.UInt32).alias("total_px"),
                pl.col("_is_qa_valid").sum().cast(pl.UInt32).alias("_qa_valid_px"),
                pl.col("fire_mask_code").max().cast(pl.Int8).alias("max_fire_mask_code"),
                pl.col("ingestion_id").sort_by("ingested_at_utc").last().alias("ingestion_id"),
                pl.col("ingested_at_utc").max().alias("ingested_at_utc"),
            ]
        )
        return self._finalize_silver_masks(aggregated, bad_pixels_lf)

    def _finalize_silver_masks(
        self,
        aggregated: pl.LazyFrame,
        prior_quarantine_lf: pl.LazyFrame,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        enriched = aggregated.with_columns(
            (pl.col("clear_land_px").cast(pl.Float32) / pl.col("total_px").cast(pl.Float32))
            .cast(pl.Float32)
            .alias("clear_land_fraction"),
            (pl.col("_qa_valid_px").cast(pl.Float32) / pl.col("total_px").cast(pl.Float32))
            .cast(pl.Float32)
            .alias("qa_valid_fraction"),
            plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index_res7"),
        ).drop("_qa_valid_px")

        valid_cells_lf, bad_cells_lf = split_valid_and_quarantine(
            enriched, SILVER_MASKS_RULES, SilverMasksContract
        )
        quarantine_lf = pl.concat([prior_quarantine_lf, bad_cells_lf], how="diagonal_relaxed")
        silver_schema = arrow_schema_to_polars(SILVER_MASKS_ARROW_SCHEMA)
        aligned_lf = valid_cells_lf.select(list(silver_schema.names())).cast(silver_schema)
        return aligned_lf, quarantine_lf
