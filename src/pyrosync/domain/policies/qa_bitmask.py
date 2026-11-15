"""Bitwise Polars expressions for MODIS QA and VIIRS L3 QA / L2 algorithm QA masks."""

from __future__ import annotations

import polars as pl

# MODIS MOD14A1/MYD14A1 QA bits (8-bit unsigned):
#   bits 0..1 (0x03): Land/Water state (0=water, 1=coast, 2=land, 3=missing)
#   bit 2     (0x04): Day/Night flag (0=night, 1=day); clouds live in FireMask == 4
_LAND_WATER_MASK = 0x03
_WATER_VALUE = 0x00
_COAST_VALUE = 0x01
_LAND_VALUE = 0x02

# VIIRS L3 Gridded VNP14A1 / VJ114A1 / VJ214A1 QA bits (32-bit unsigned):
#   bits 0..1   (0x03):     Land/Water state (0=water, 1=coast, 2=land, 3=unused)
#   bit 20      (0x100000): Adjacent cloud pixel
#   bit 21      (0x200000): Adjacent water pixel
#   bits 22..23 (0xC00000): Sun glint level (0..3)
_VNP14A1_ADJ_CLOUD_BIT = 1 << 20
_VNP14A1_ADJ_WATER_BIT = 1 << 21
_VNP14A1_GLINT_MASK = 0xC00000

# VIIRS L2 Swath VNP14IMG / VJ114IMG / VJ214IMG algorithm QA bits (32-bit unsigned):
#   bits 0..5 (0x3F):     Channel I1-I5 + geolocation quality (0 = nominal)
#   bit 17    (0x20000):  Sun glint condition
#   bit 22    (0x400000): Residual bow-tie data/overlap
_VNP14IMG_CHANNEL_GEO_MASK = 0x3F
_VNP14IMG_GLINT_BIT = 1 << 17
_VNP14IMG_BOWTIE_BIT = 1 << 22


def _bitmask_nonzero(qa_col: str, mask: int) -> pl.Expr:
    return (pl.col(qa_col).cast(pl.UInt32) & mask) != 0


def _is_valid_land_or_coast(qa_col: str) -> pl.Expr:
    return (pl.col(qa_col).cast(pl.UInt32) & _LAND_WATER_MASK).is_in([_COAST_VALUE, _LAND_VALUE])


def _is_water(qa_col: str) -> pl.Expr:
    return (pl.col(qa_col).cast(pl.UInt32) & _LAND_WATER_MASK) == _WATER_VALUE


def modis_qa_is_valid_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when MODIS MOD14A1/MYD14A1 QA bits 0..1 classify coast (1) or land (2)."""
    return _is_valid_land_or_coast(qa_col)


def modis_qa_is_water_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when MODIS MOD14A1/MYD14A1 QA bits 0..1 classify water (0)."""
    return _is_water(qa_col)


def vnp14a1_qa_is_valid_land_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L3 VNP14A1 QA bits 0..1 classify coast (1) or land (2)."""
    return _is_valid_land_or_coast(qa_col)


def vnp14a1_qa_is_water_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L3 VNP14A1 QA bits 0..1 classify water (0)."""
    return _is_water(qa_col)


def vnp14a1_qa_has_adjacent_cloud_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L3 VNP14A1 QA bit 20 (adjacent cloud) is set."""
    return _bitmask_nonzero(qa_col, _VNP14A1_ADJ_CLOUD_BIT)


def vnp14a1_qa_has_adjacent_water_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L3 VNP14A1 QA bit 21 (adjacent water) is set."""
    return _bitmask_nonzero(qa_col, _VNP14A1_ADJ_WATER_BIT)


def vnp14a1_qa_has_glint_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L3 VNP14A1 QA sun glint bits 22..23 are nonzero."""
    return _bitmask_nonzero(qa_col, _VNP14A1_GLINT_MASK)


def vnp14img_qa_is_nominal_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L2 VNP14IMG algorithm QA channel/geo bits 0..5 equal 0."""
    return (pl.col(qa_col).cast(pl.UInt32) & _VNP14IMG_CHANNEL_GEO_MASK) == 0


def vnp14img_qa_has_glint_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L2 VNP14IMG algorithm QA sun glint bit 17 is set."""
    return _bitmask_nonzero(qa_col, _VNP14IMG_GLINT_BIT)


def vnp14img_qa_has_bowtie_expr(qa_col: str = "qa_raw") -> pl.Expr:
    """Returns True when VIIRS L2 VNP14IMG algorithm QA residual bow-tie bit 22 is set."""
    return _bitmask_nonzero(qa_col, _VNP14IMG_BOWTIE_BIT)


def classify_mask_pixels(
    lf: pl.LazyFrame,
    *,
    sensor_col: str = "sensor_code",
    product_col: str = "source_product",
    fire_mask_col: str = "fire_mask_code",
    qa_col: str = "qa_raw",
) -> pl.LazyFrame:
    """Applies mutually exclusive FireMask+QA precedence flags across MODIS and VIIRS."""
    is_modis = pl.col(sensor_col).str.to_uppercase().str.starts_with("MODIS")
    is_swath_l2 = (~is_modis) & pl.col(product_col).str.to_uppercase().str.contains("IMG")
    is_l3_viirs = (~is_modis) & (~is_swath_l2)

    fire_cond = pl.col(fire_mask_col).is_in([7, 8, 9])
    bowtie_cond = (pl.col(fire_mask_col) == 1) | (is_swath_l2 & vnp14img_qa_has_bowtie_expr(qa_col))
    glint_cond = (
        (pl.col(fire_mask_col) == 2)
        | (is_l3_viirs & vnp14a1_qa_has_glint_expr(qa_col))
        | (is_swath_l2 & vnp14img_qa_has_glint_expr(qa_col))
    )
    cloud_cond = (pl.col(fire_mask_col) == 4) | (
        is_l3_viirs & vnp14a1_qa_has_adjacent_cloud_expr(qa_col)
    )
    water_cond = (
        (pl.col(fire_mask_col) == 3)
        | (is_modis & modis_qa_is_water_expr(qa_col))
        | (is_l3_viirs & vnp14a1_qa_is_water_expr(qa_col))
    )
    qa_nominal_expr = (
        pl.when(is_modis)
        .then(modis_qa_is_valid_expr(qa_col))
        .when(is_swath_l2)
        .then(vnp14img_qa_is_nominal_expr(qa_col))
        .otherwise(vnp14a1_qa_is_valid_land_expr(qa_col))
    )

    return (
        lf.with_columns(
            pl.when(is_modis)
            .then(pl.lit("MODIS"))
            .otherwise(pl.lit("VIIRS"))
            .alias("sensor_family"),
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
                & (pl.col(fire_mask_col) == 5)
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
            ((pl.col(fire_mask_col) != 0) & pl.col("_is_qa_nominal")).alias("_is_qa_valid"),
        )
    )
