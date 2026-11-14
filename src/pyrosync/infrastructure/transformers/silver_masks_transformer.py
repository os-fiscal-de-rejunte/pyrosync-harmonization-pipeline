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
from pyrosync.domain.policies.qa_bitmask import (
    modis_qa_is_valid_expr,
    modis_qa_is_water_expr,
    vnp14a1_qa_has_adjacent_cloud_expr,
    vnp14a1_qa_has_glint_expr,
    vnp14a1_qa_is_valid_land_expr,
    vnp14a1_qa_is_water_expr,
    vnp14img_qa_has_bowtie_expr,
    vnp14img_qa_has_glint_expr,
    vnp14img_qa_is_nominal_expr,
)
from pyrosync.domain.ports.transformers import SilverTransformerPort


class _BronzeMasksInputContract(pa_pl.DataFrameModel):
    region_id: pat.Series[pl.Utf8]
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


class SilverMasksTransformer(SilverTransformerPort):
    """Aggregates Bronze pixel-level MODIS/VIIRS FireMask+QA LazyFrames into H3 Res 7 masks."""

    def __init__(self, h3_res: int = 7) -> None:
        self._h3_res = h3_res

    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        in_schema = bronze_lf.collect_schema()
        if "ingested_at_utc" not in in_schema:
            raise SchemaDriftError(
                "Missing required column 'ingested_at_utc' for SilverMasksTransformer"
            )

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

        is_modis = pl.col("sensor_code").str.to_uppercase().str.starts_with("MODIS")
        is_swath_l2 = (~is_modis) & pl.col("source_product").str.to_uppercase().str.contains("IMG")
        is_l3_viirs = (~is_modis) & (~is_swath_l2)

        fire_cond = pl.col("fire_mask_code").is_in([7, 8, 9])
        bowtie_cond = (pl.col("fire_mask_code") == 1) | (
            is_swath_l2 & vnp14img_qa_has_bowtie_expr("qa_raw")
        )
        glint_cond = (
            (pl.col("fire_mask_code") == 2)
            | (is_l3_viirs & vnp14a1_qa_has_glint_expr("qa_raw"))
            | (is_swath_l2 & vnp14img_qa_has_glint_expr("qa_raw"))
        )
        cloud_cond = (pl.col("fire_mask_code") == 4) | (
            is_l3_viirs & vnp14a1_qa_has_adjacent_cloud_expr("qa_raw")
        )
        water_cond = (
            (pl.col("fire_mask_code") == 3)
            | (is_modis & modis_qa_is_water_expr("qa_raw"))
            | (is_l3_viirs & vnp14a1_qa_is_water_expr("qa_raw"))
        )
        qa_nominal_expr = (
            pl.when(is_modis)
            .then(modis_qa_is_valid_expr("qa_raw"))
            .when(is_swath_l2)
            .then(vnp14img_qa_is_nominal_expr("qa_raw"))
            .otherwise(vnp14a1_qa_is_valid_land_expr("qa_raw"))
        )

        classified = (
            valid_pixels_lf.with_columns(
                pl.when(is_modis)
                .then(pl.lit("MODIS"))
                .otherwise(pl.lit("VIIRS"))
                .alias("sensor_family"),
                plh3.latlng_to_cell(
                    "latitude", "longitude", self._h3_res, return_dtype=pl.UInt64
                ).alias("h3_cell_sk"),
                plh3.latlng_to_cell(
                    "latitude", "longitude", self._h3_res, return_dtype=pl.Utf8
                ).alias("h3_index_res7"),
                fire_cond.alias("_is_fire"),
                bowtie_cond.alias("_raw_bowtie"),
                glint_cond.alias("_raw_glint"),
                cloud_cond.alias("_raw_cloud"),
                water_cond.alias("_raw_water"),
                qa_nominal_expr.alias("_is_qa_nominal"),
            )
            .with_columns(
                ((~pl.col("_is_fire")) & pl.col("_raw_bowtie")).alias("_is_bowtie"),
            )
            .with_columns(
                ((~pl.col("_is_fire")) & (~pl.col("_is_bowtie")) & pl.col("_raw_glint")).alias(
                    "_is_glint"
                ),
            )
            .with_columns(
                (
                    (~pl.col("_is_fire"))
                    & (~pl.col("_is_bowtie"))
                    & (~pl.col("_is_glint"))
                    & pl.col("_raw_cloud")
                ).alias("_is_cloud"),
            )
            .with_columns(
                (
                    (~pl.col("_is_fire"))
                    & (~pl.col("_is_bowtie"))
                    & (~pl.col("_is_glint"))
                    & (~pl.col("_is_cloud"))
                    & pl.col("_raw_water")
                ).alias("_is_water"),
            )
            .with_columns(
                (
                    (~pl.col("_is_fire"))
                    & (~pl.col("_is_bowtie"))
                    & (~pl.col("_is_glint"))
                    & (~pl.col("_is_cloud"))
                    & (~pl.col("_is_water"))
                    & (pl.col("fire_mask_code") == 5)
                    & pl.col("_is_qa_nominal")
                ).alias("_is_clear_land"),
            )
            .with_columns(
                (
                    ~(
                        pl.col("_is_fire")
                        | pl.col("_is_bowtie")
                        | pl.col("_is_glint")
                        | pl.col("_is_cloud")
                        | pl.col("_is_water")
                        | pl.col("_is_clear_land")
                    )
                ).alias("_is_unprocessed"),
                ((pl.col("fire_mask_code") != 0) & pl.col("_is_qa_nominal")).alias("_is_qa_valid"),
            )
        )

        group_cols = [
            "region_id",
            "year",
            "month",
            "obs_date",
            "h3_cell_sk",
            "h3_index_res7",
            "sensor_code",
            "sensor_family",
            "processing_tier",
        ]
        aggregated = (
            classified.group_by(group_cols)
            .agg(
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
            .with_columns(
                (pl.col("clear_land_px").cast(pl.Float32) / pl.col("total_px").cast(pl.Float32))
                .cast(pl.Float32)
                .alias("clear_land_fraction"),
                (pl.col("_qa_valid_px").cast(pl.Float32) / pl.col("total_px").cast(pl.Float32))
                .cast(pl.Float32)
                .alias("qa_valid_fraction"),
            )
            .drop("_qa_valid_px")
        )

        valid_cells_lf, bad_cells_lf = split_valid_and_quarantine(
            aggregated, SILVER_MASKS_RULES, SilverMasksContract
        )

        quarantine_lf = pl.concat([bad_pixels_lf, bad_cells_lf], how="diagonal_relaxed")
        silver_schema = arrow_schema_to_polars(SILVER_MASKS_ARROW_SCHEMA)
        aligned_lf = valid_cells_lf.select(list(silver_schema.names())).cast(silver_schema)
        return aligned_lf, quarantine_lf
