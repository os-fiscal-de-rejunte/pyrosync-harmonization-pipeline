"""Silver FIRMS transformer standardizing 14-col NRT and 15-col SP Bronze detections."""

from __future__ import annotations

import polars as pl
import polars_h3 as plh3

from pyrosync.domain.contracts.arrow_schemas import (
    SILVER_FIRMS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.silver_contracts import SILVER_FIRMS_RULES, SilverFirmsContract
from pyrosync.domain.contracts.validation import split_valid_and_quarantine
from pyrosync.domain.exceptions import SchemaDriftError
from pyrosync.domain.policies.frp_calibration import frp_density_expr
from pyrosync.domain.policies.orbital_drift import diurnal_window_expr, local_solar_hour_expr
from pyrosync.domain.policies.pixel_geometry import (
    MODIS_NADIR_AREA_KM2,
    VIIRS_NADIR_AREA_KM2,
    estimate_scan_angle_deg_expr,
    pixel_area_km2_expr,
)
from pyrosync.domain.ports.transformers import SilverTransformerPort

_REQUIRED_BRONZE_FIRMS_COLS: tuple[str, ...] = (
    "shard_id",
    "latitude",
    "longitude",
    "bright_mir_raw_k",
    "bright_tir_raw_k",
    "scan",
    "track",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence_raw",
    "frp",
    "daynight",
    "source_product",
    "processing_tier",
    "ingestion_id",
    "ingested_at_utc",
    "payload_checksum_sha256",
)


class SilverFirmsTransformer(SilverTransformerPort):
    """Transforms Bronze FIRMS MODIS/VIIRS LazyFrames into Silver Parquet contract."""

    def __init__(self, h3_res: int = 7, sub_h3_res: int = 8, grid_resolution: int = 6) -> None:
        self._h3_res = h3_res
        self._sub_h3_res = sub_h3_res
        self._grid_res = grid_resolution

    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        schema = bronze_lf.collect_schema()
        for col_name in _REQUIRED_BRONZE_FIRMS_COLS:
            if col_name not in schema:
                raise SchemaDriftError(
                    f"Missing required column '{col_name}' for SilverFirmsTransformer"
                )

        if schema["acq_date"] == pl.Date():
            acq_date_expr = pl.col("acq_date")
            acq_date_str_expr = pl.col("acq_date").dt.strftime("%Y-%m-%d")
        elif schema["acq_date"] == pl.Utf8():
            acq_date_expr = (
                pl.col("acq_date").str.strip_chars().str.to_date("%Y-%m-%d", strict=False)
            )
            acq_date_str_expr = pl.col("acq_date").str.strip_chars()
        else:
            raise SchemaDriftError(
                f"Incompatible dtype for 'acq_date': got {schema['acq_date']}, "
                "expected Date or Utf8"
            )

        type_raw_expr = (
            pl.col("type_raw").fill_null(-1).cast(pl.Int8, strict=False).fill_null(-1)
            if "type_raw" in schema
            else pl.lit(-1, dtype=pl.Int8)
        )

        # Normalize satellite token cleanly so FIRMS codes match canonical configs/sensors.yaml
        sat_upper = pl.col("satellite").cast(pl.Utf8).str.strip_chars().str.to_uppercase()
        inst_upper = pl.col("instrument").cast(pl.Utf8).str.strip_chars().str.to_uppercase()
        sensor_family_expr = (
            pl.when(inst_upper == "MODIS")
            .then(pl.lit("MODIS"))
            .otherwise(pl.lit("VIIRS"))
            .alias("sensor_family")
        )
        canonical_satellite_expr = (
            pl.when(sat_upper.is_in(["T", "TERRA"]))
            .then(pl.lit("Terra"))
            .when(sat_upper.is_in(["A", "AQUA"]))
            .then(pl.lit("Aqua"))
            .when(sat_upper.is_in(["N", "NPP", "SNPP", "SUOMI-NPP"]))
            .then(pl.lit("Suomi-NPP"))
            .when(sat_upper.is_in(["1", "N20", "J1", "NOAA-20", "NOAA20"]))
            .then(pl.lit("NOAA-20"))
            .when(sat_upper.is_in(["2", "N21", "J2", "NOAA-21", "NOAA21"]))
            .then(pl.lit("NOAA-21"))
            .otherwise(pl.col("satellite").cast(pl.Utf8).str.strip_chars())
            .alias("satellite")
        )

        conf_norm = pl.col("confidence_raw").cast(pl.Utf8).str.strip_chars().str.to_lowercase()
        confidence_pct_expr = (
            pl.when(conf_norm == "l")
            .then(pl.lit(15, dtype=pl.UInt8))
            .when(conf_norm == "n")
            .then(pl.lit(55, dtype=pl.UInt8))
            .when(conf_norm == "h")
            .then(pl.lit(90, dtype=pl.UInt8))
            .otherwise(conf_norm.cast(pl.UInt8, strict=False))
            .alias("confidence_pct")
        )

        # Clip ONLY temp H3 coords so polars_h3 never crashes before quarantine
        lat_raw = pl.col("latitude").cast(pl.Float64, strict=False)
        lon_raw = pl.col("longitude").cast(pl.Float64, strict=False)
        safe_lat = (
            pl.when(lat_raw.is_finite() & lat_raw.is_between(-90.0, 90.0))
            .then(lat_raw)
            .otherwise(0.0)
        )
        safe_lon = (
            pl.when(lon_raw.is_finite() & lon_raw.is_between(-180.0, 180.0))
            .then(lon_raw)
            .otherwise(0.0)
        )

        normalized = (
            bronze_lf.with_columns(
                acq_date_expr.alias("acq_date"),
                acq_date_str_expr.alias("_acq_date_str"),
                pl.col("acq_time").cast(pl.Utf8).str.strip_chars().str.zfill(4).alias("_hhmm"),
                lat_raw.alias("latitude"),
                lon_raw.alias("longitude"),
                safe_lat.alias("_h3_lat"),
                safe_lon.alias("_h3_lon"),
            )
            .with_columns(
                pl.concat_str([pl.col("_acq_date_str"), pl.lit(" "), pl.col("_hhmm")], separator="")
                .str.to_datetime("%Y-%m-%d %H%M", time_unit="us", time_zone="UTC", strict=False)
                .alias("acq_datetime_utc"),
                pl.col("acq_date").dt.year().cast(pl.Int16).alias("year"),
                pl.col("acq_date").dt.month().cast(pl.Int8).alias("month"),
            )
            .with_columns(
                local_solar_hour_expr("acq_datetime_utc", "longitude").alias("local_solar_hour"),
                sensor_family_expr,
                canonical_satellite_expr,
                inst_upper.alias("instrument"),
                confidence_pct_expr,
                type_raw_expr.alias("thermal_anomaly_type"),
                (
                    pl.col("processing_tier").cast(pl.Utf8).str.strip_chars().str.to_uppercase()
                    == "NRT"
                ).alias("is_provisional"),
                pl.col("processing_tier")
                .cast(pl.Utf8)
                .str.strip_chars()
                .str.to_uppercase()
                .alias("processing_tier"),
            )
            .with_columns(
                pl.when((pl.col("sensor_family") == "MODIS") & (pl.col("satellite") == "Terra"))
                .then(pl.lit("MODIS_TERRA"))
                .when((pl.col("sensor_family") == "MODIS") & (pl.col("satellite") == "Aqua"))
                .then(pl.lit("MODIS_AQUA"))
                .when((pl.col("sensor_family") == "VIIRS") & (pl.col("satellite") == "Suomi-NPP"))
                .then(pl.lit("VIIRS_SNPP"))
                .when((pl.col("sensor_family") == "VIIRS") & (pl.col("satellite") == "NOAA-20"))
                .then(pl.lit("VIIRS_NOAA20"))
                .when((pl.col("sensor_family") == "VIIRS") & (pl.col("satellite") == "NOAA-21"))
                .then(pl.lit("VIIRS_NOAA21"))
                .otherwise(
                    pl.concat_str(
                        [
                            pl.col("sensor_family"),
                            pl.lit("_"),
                            pl.col("satellite").str.to_uppercase().str.replace_all("-", ""),
                        ]
                    )
                )
                .alias("sensor_code"),
                diurnal_window_expr("local_solar_hour").alias("diurnal_window"),
                pl.when(pl.col("confidence_pct") >= 80)
                .then(pl.lit("HIGH"))
                .when(pl.col("confidence_pct") >= 30)
                .then(pl.lit("NOMINAL"))
                .otherwise(pl.lit("LOW"))
                .alias("confidence_tier"),
                pl.col("scan").cast(pl.Float32, strict=False).alias("scan_km"),
                pl.col("track").cast(pl.Float32, strict=False).alias("track_km"),
                pl.col("bright_mir_raw_k").cast(pl.Float32, strict=False).alias("bright_mir_k"),
                pl.col("bright_tir_raw_k").cast(pl.Float32, strict=False).alias("bright_tir_k"),
                pl.col("frp").cast(pl.Float32, strict=False).alias("frp_mw"),
                pl.when(pl.col("sensor_family") == "MODIS")
                .then(pl.lit(MODIS_NADIR_AREA_KM2, dtype=pl.Float32))
                .otherwise(pl.lit(VIIRS_NADIR_AREA_KM2, dtype=pl.Float32))
                .alias("_nadir_area_km2"),
            )
            .with_columns(
                pixel_area_km2_expr("scan_km", "track_km").alias("pixel_area_km2"),
            )
            .with_columns(
                frp_density_expr("frp_mw", "pixel_area_km2").alias("frp_density_mw_km2"),
                estimate_scan_angle_deg_expr("pixel_area_km2", "_nadir_area_km2").alias(
                    "est_scan_angle_deg"
                ),
                plh3.latlng_to_cell(
                    "_h3_lat", "_h3_lon", self._grid_res, return_dtype=pl.UInt64
                ).alias("h3_cell_sk"),
                plh3.latlng_to_cell("_h3_lat", "_h3_lon", self._h3_res, return_dtype=pl.Utf8).alias(
                    "h3_index_res7"
                ),
                plh3.latlng_to_cell(
                    "_h3_lat", "_h3_lon", self._sub_h3_res, return_dtype=pl.Utf8
                ).alias("h3_index_res8"),
                pl.struct(
                    [
                        pl.col("satellite"),
                        pl.col("instrument"),
                        pl.col("acq_datetime_utc"),
                        pl.col("latitude").round(4),
                        pl.col("longitude").round(4),
                    ]
                )
                .hash(seed=2026)
                .alias("detection_nk"),
            )
        )

        rules = {
            **SILVER_FIRMS_RULES,
            "invalid_acq_date": pl.col("acq_date").is_not_null(),
            "invalid_acq_datetime": pl.col("acq_datetime_utc").is_not_null(),
        }
        valid_lf, quarantine_lf = split_valid_and_quarantine(normalized, rules, SilverFirmsContract)
        quarantine_clean = quarantine_lf.drop(
            ["_acq_date_str", "_hhmm", "_h3_lat", "_h3_lon", "_nadir_area_km2"]
        )

        silver_schema = arrow_schema_to_polars(SILVER_FIRMS_ARROW_SCHEMA)
        deduped_lf = (
            valid_lf.with_columns(
                pl.when(pl.col("processing_tier") == "SP")
                .then(pl.lit(1, dtype=pl.UInt8))
                .otherwise(pl.lit(2, dtype=pl.UInt8))
                .alias("_tier_rank")
            )
            .sort(
                ["detection_nk", "_tier_rank", "confidence_pct", "ingested_at_utc"],
                descending=[False, False, True, True],
            )
            .filter(pl.int_range(pl.len()).over(["detection_nk", "processing_tier"]) == 0)
            .select(list(silver_schema.names()))
            .cast(silver_schema)
        )
        return deduped_lf, quarantine_clean
