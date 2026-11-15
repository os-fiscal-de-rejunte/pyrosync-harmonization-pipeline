"""H3 discrete spatial grid enrichment and footprint density strategy."""

from __future__ import annotations

import polars as pl
import polars_h3 as plh3

from pyrosync.domain.policies.frp_calibration import frp_density_expr
from pyrosync.domain.policies.pixel_geometry import pixel_area_km2_expr
from pyrosync.domain.ports.harmonization import SpatialGridStrategyPort


class H3HexGridStrategy(SpatialGridStrategyPort):
    """Assigns H3 primary/sub-resolution cell keys and footprint-normalized FRP density."""

    def enrich_grid(
        self,
        detections_lf: pl.LazyFrame,
        h3_resolution: int,
        sub_h3_resolution: int,
    ) -> pl.LazyFrame:
        schema = detections_lf.collect_schema()
        frp_col = "frp_harmonized_mw" if "frp_harmonized_mw" in schema else "frp_mw"
        sub_col = f"h3_index_res{sub_h3_resolution}"

        area_expr = (
            pixel_area_km2_expr("scan_km", "track_km").alias("pixel_area_km2")
            if ("scan_km" in schema and "track_km" in schema and "pixel_area_km2" not in schema)
            else pl.col("pixel_area_km2").cast(pl.Float32)
        )

        # Clip ONLY temporary lookup coords so polars_h3 never crashes on unexpected inputs
        lat_raw = pl.col("latitude").cast(pl.Float64)
        lon_raw = pl.col("longitude").cast(pl.Float64)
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

        exprs = [
            plh3.latlng_to_cell("_h3_lat", "_h3_lon", h3_resolution, return_dtype=pl.UInt64).alias(
                "h3_cell_sk"
            ),
            plh3.latlng_to_cell("_h3_lat", "_h3_lon", 7, return_dtype=pl.Utf8).alias(
                "h3_index_res7"
            ),
        ]
        if sub_col != "h3_index_res7":
            exprs.append(
                plh3.latlng_to_cell(
                    "_h3_lat", "_h3_lon", sub_h3_resolution, return_dtype=pl.Utf8
                ).alias(sub_col)
            )
        exprs.append(frp_density_expr(frp_col, "pixel_area_km2").alias("frp_density_mw_km2"))

        return (
            detections_lf.with_columns(
                safe_lat.alias("_h3_lat"),
                safe_lon.alias("_h3_lon"),
                area_expr,
            )
            .with_columns(exprs)
            .drop(["_h3_lat", "_h3_lon"])
        )
