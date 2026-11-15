"""Gold Star/Snowflake conformed dimension seeding and partition dimension builder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime

import h3
import polars as pl

from pyrosync.domain.contracts.arrow_schemas import (
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
    safe_positive_int64_hash,
)
from pyrosync.domain.contracts.gold_contracts import (
    SENTINEL_END_DATE,
    SENTINEL_H3_SK,
    SENTINEL_INT_KEY,
    SENTINEL_REGION_ID,
    SENTINEL_STR_KEY,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import RegionSpec, SensorSpec
from pyrosync.domain.policies.spatial_poly import _region_to_h3_poly
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort

_MERRA2_LAT_STEP = 0.5
_MERRA2_LON_STEP = 0.625

_IGBP_LABELS: dict[int, str] = {
    0: "Water Bodies",
    1: "Evergreen Needleleaf Forests",
    2: "Evergreen Broadleaf Forests",
    3: "Deciduous Needleleaf Forests",
    4: "Deciduous Broadleaf Forests",
    5: "Mixed Forests",
    6: "Closed Shrublands",
    7: "Open Shrublands",
    8: "Woody Savannas",
    9: "Savannas",
    10: "Grasslands",
    11: "Permanent Wetlands",
    12: "Croplands",
    13: "Urban and Built-Up Lands",
    14: "Cropland/Natural Vegetation Mosaics",
    15: "Permanent Snow and Ice",
    16: "Barren",
    17: "Water Bodies",
}

_IGBP_FUEL_GROUPS: dict[int, str] = {
    0: "WATER",
    1: "FOREST",
    2: "FOREST",
    3: "FOREST",
    4: "FOREST",
    5: "FOREST",
    6: "SHRUB_SAVANNA",
    7: "SHRUB_SAVANNA",
    8: "SHRUB_SAVANNA",
    9: "SHRUB_SAVANNA",
    10: "GRASSLAND_CROP",
    11: "WETLAND",
    12: "GRASSLAND_CROP",
    13: "BARREN_URBAN",
    14: "GRASSLAND_CROP",
    15: "BARREN_URBAN",
    16: "BARREN_URBAN",
    17: "WATER",
}


def _snap_merra2_grid_exprs(lat_col: str, lon_col: str) -> tuple[pl.Expr, pl.Expr]:
    snap_lat = (pl.col(lat_col).cast(pl.Float64) / _MERRA2_LAT_STEP).round(0) * _MERRA2_LAT_STEP
    snap_lon = (pl.col(lon_col).cast(pl.Float64) / _MERRA2_LON_STEP).round(0) * _MERRA2_LON_STEP
    snap_lat = snap_lat.round(4)
    snap_lon = snap_lon.round(4)
    clean_lat = pl.when(snap_lat == 0.0).then(0.0).otherwise(snap_lat).cast(pl.Float64)
    clean_lon = pl.when(snap_lon == 0.0).then(0.0).otherwise(snap_lon).cast(pl.Float64)
    return clean_lat, clean_lon


class GoldDimensionBuilderUseCase:
    """Seeds conformed Gold dimensions (incl. single-copy sentinels) and partitioned dims."""

    def __init__(
        self,
        silver_repo: PartitionedParquetRepositoryPort,
        gold_repo: PartitionedParquetRepositoryPort,
    ) -> None:
        self._silver = silver_repo
        self._gold = gold_repo

    def seed_conformed_dimensions(
        self,
        regions: Sequence[RegionSpec],
        sensors: Sequence[SensorSpec],
        start_year: int,
        end_year: int,
        run_id: str,
    ) -> None:
        """Seeds global conformed dimensions and isolated single-copy __sentinel__ partitions."""
        self._seed_dim_date(start_year, end_year, run_id)
        self._seed_dim_observation_mask(run_id)
        self._seed_dim_sensor(sensors, run_id)
        self._seed_dim_merra2_and_h3(regions, run_id)
        self._seed_partitioned_sentinels(run_id)

    def _seed_dim_date(self, start_year: int, end_year: int, run_id: str) -> None:
        dim_schema = arrow_schema_to_polars(GOLD_DIM_DATE_ARROW_SCHEMA)
        sentinel_lf = pl.DataFrame(
            [
                {
                    "date_key": SENTINEL_INT_KEY,
                    "date_utc": date(1970, 1, 1),
                    "year": 1970,
                    "month": 1,
                    "day": 1,
                    "day_of_year": 1,
                    "week_of_year": 1,
                    "quarter": 1,
                    "is_weekend": False,
                    "fire_season_phase": "UNKNOWN",
                }
            ],
            schema=dim_schema,
        ).lazy()

        dates = pl.date_range(
            date(start_year, 1, 1), date(end_year, 12, 31), interval="1d", eager=True
        )
        calendar_lf = (
            pl.DataFrame({"date_utc": dates})
            .lazy()
            .with_columns(
                pl.col("date_utc").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key"),
                pl.col("date_utc").dt.year().cast(pl.Int16).alias("year"),
                pl.col("date_utc").dt.month().cast(pl.Int8).alias("month"),
                pl.col("date_utc").dt.day().cast(pl.Int8).alias("day"),
                pl.col("date_utc").dt.ordinal_day().cast(pl.Int16).alias("day_of_year"),
                pl.col("date_utc").dt.week().cast(pl.Int8).alias("week_of_year"),
                pl.col("date_utc").dt.quarter().cast(pl.Int8).alias("quarter"),
                (pl.col("date_utc").dt.weekday() >= 6).alias("is_weekend"),
                pl.when(pl.col("date_utc").dt.month().is_in([7, 8, 9, 10]))
                .then(pl.lit("PEAK_DRY"))
                .otherwise(pl.lit("OFF_PEAK"))
                .alias("fire_season_phase"),
            )
            .select(list(dim_schema.names()))
            .cast(dim_schema)
        )
        existing_lf = self._gold.scan("dim_date", expected_arrow_schema=GOLD_DIM_DATE_ARROW_SCHEMA)
        combined_lf = (
            pl.concat([existing_lf, sentinel_lf, calendar_lf], how="vertical")
            .unique(subset=["date_key"], keep="last")
            .cast(dim_schema)
        )
        self._gold.write_partitioned_atomic(
            combined_lf, "dim_date", [], GOLD_DIM_DATE_ARROW_SCHEMA, run_id
        )

    def _seed_dim_observation_mask(self, run_id: str) -> None:
        rows = [
            (-1, -1, "NO_PASS", False, False, False, False, False),
            (0, 0, "NOT_PROCESSED", False, False, False, False, False),
            (1, 1, "BOWTIE_DELETION", False, False, False, True, False),
            (2, 2, "SUN_GLINT", False, False, False, True, False),
            (3, 3, "WATER", False, False, False, False, True),
            (4, 4, "CLOUD", False, False, True, False, False),
            (5, 5, "CLEAR_LAND", True, False, False, False, False),
            (6, 6, "UNKNOWN", False, False, False, False, False),
            (7, 7, "FIRE_LOW", True, True, False, False, False),
            (8, 8, "FIRE_NOMINAL", True, True, False, False, False),
            (9, 9, "FIRE_HIGH", True, True, False, False, False),
        ]
        schema = arrow_schema_to_polars(GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA)
        df = pl.DataFrame(rows, schema=schema, orient="row")
        self._gold.write_partitioned_atomic(
            df.lazy(), "dim_observation_mask", [], GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA, run_id
        )

    def _seed_dim_sensor(self, sensors: Sequence[SensorSpec], run_id: str) -> None:
        schema = arrow_schema_to_polars(GOLD_DIM_SENSOR_ARROW_SCHEMA)
        existing = self._gold.scan(
            "dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA
        ).collect(engine="streaming")
        records: list[dict[str, object]] = existing.to_dicts()
        keys = [int(record["sensor_key"]) for record in records]
        if len(keys) != len(set(keys)):
            raise ConfigurationError("Duplicate sensor keys in existing dimension")
        if SENTINEL_INT_KEY not in keys:
            records.append(
                {
                    "sensor_key": SENTINEL_INT_KEY,
                    "sensor_code": "UNKNOWN",
                    "instrument": "UNKNOWN",
                    "satellite": "UNKNOWN",
                    "firms_sp_source": "UNKNOWN",
                    "firms_nrt_source": "UNKNOWN",
                    "nominal_nadir_res_m": 0,
                    "nadir_pixel_area_km2": 0.0,
                    "mir_band_name": "UNKNOWN",
                    "tir_band_name": "UNKNOWN",
                    "nominal_overpass_lst": "UNKNOWN",
                    "orbital_drift_flag": False,
                    "valid_from_date": date(1970, 1, 1),
                    "valid_to_date": SENTINEL_END_DATE,
                    "is_current": True,
                }
            )
        elif not any(
            record["sensor_key"] == SENTINEL_INT_KEY and record["sensor_code"] == "UNKNOWN"
            for record in records
        ):
            raise ConfigurationError("Existing sentinel sensor key has a different meaning")
        key_seq = max([0, *keys]) + 1
        for spec in sorted(sensors, key=lambda s: s.sensor_code):
            for epoch in sorted(spec.epochs, key=lambda ep: ep.valid_from_date):
                start = epoch.valid_from_date
                end = epoch.valid_to_date or SENTINEL_END_DATE
                overlaps = [
                    record
                    for record in records
                    if record["sensor_code"] == spec.sensor_code
                    and record["valid_from_date"] <= end
                    and record["valid_to_date"] >= start
                ]
                if overlaps:
                    if len(overlaps) != 1 or not (
                        overlaps[0]["valid_from_date"] <= start
                        and overlaps[0]["valid_to_date"] >= end
                        and overlaps[0]["instrument"] == spec.instrument
                        and overlaps[0]["satellite"] == spec.satellite
                    ):
                        raise ConfigurationError(
                            f"Existing sensor validity conflicts with {spec.sensor_code}"
                        )
                    continue
                if key_seq > 32767:
                    raise ConfigurationError("Sensor dimension has no available keys")
                records.append(
                    {
                        "sensor_key": key_seq,
                        "sensor_code": spec.sensor_code,
                        "instrument": spec.instrument,
                        "satellite": spec.satellite,
                        "firms_sp_source": spec.firms_sp_source,
                        "firms_nrt_source": spec.firms_nrt_source,
                        "nominal_nadir_res_m": spec.nadir_res_m,
                        "nadir_pixel_area_km2": spec.nadir_area_km2,
                        "mir_band_name": spec.mir_band_name,
                        "tir_band_name": spec.tir_band_name,
                        "nominal_overpass_lst": epoch.nominal_overpass_lst,
                        "orbital_drift_flag": epoch.orbital_drift_flag,
                        "valid_from_date": start,
                        "valid_to_date": end,
                        "is_current": epoch.valid_to_date is None,
                    }
                )
                key_seq += 1

        self._gold.write_partitioned_atomic(
            pl.DataFrame(records, schema=schema).lazy(),
            "dim_sensor",
            [],
            GOLD_DIM_SENSOR_ARROW_SCHEMA,
            run_id,
        )

    def _seed_dim_merra2_and_h3(self, regions: Sequence[RegionSpec], run_id: str) -> None:
        h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)

        h3_rows: list[dict[str, object]] = []
        raw_merra_coords: list[tuple[float, float]] = []

        for region in regions:
            poly = _region_to_h3_poly(region)
            cells = list(h3.polygon_to_cells(poly, res=region.h3_resolution))
            if not cells:
                c_lat, c_lon = region.bbox.center
                cells = [h3.latlng_to_cell(c_lat, c_lon, region.h3_resolution)]

            for cell_str in sorted(cells):
                lat, lon = h3.cell_to_latlng(cell_str)
                raw_merra_coords.append((lat, lon))
                h3_rows.append(
                    {
                        "h3_cell_sk": int(h3.str_to_int(cell_str)),
                        "region_id": region.region_id,
                        "h3_index_res7": cell_str,
                        "h3_index_res5_parent": h3.cell_to_parent(cell_str, 5),
                        "h3_index_res6_parent": h3.cell_to_parent(cell_str, 6),
                        "centroid_lat": float(lat),
                        "centroid_lon": float(lon),
                        "cell_area_km2": float(h3.cell_area(cell_str, unit="km^2")),
                        "static_water_mask": False,
                    }
                )

            # Include full MERRA-2 lattice covering region bbox (+1 step border) for FK completeness
            b = region.bbox
            lat_idx_min = math.floor(b.south / _MERRA2_LAT_STEP) - 1
            lat_idx_max = math.ceil(b.north / _MERRA2_LAT_STEP) + 1
            lon_idx_min = math.floor(b.west / _MERRA2_LON_STEP) - 1
            lon_idx_max = math.ceil(b.east / _MERRA2_LON_STEP) + 1
            for i in range(lat_idx_min, lat_idx_max + 1):
                g_lat = max(-90.0, min(90.0, i * _MERRA2_LAT_STEP))
                for j in range(lon_idx_min, lon_idx_max + 1):
                    g_lon = max(-180.0, min(180.0, j * _MERRA2_LON_STEP))
                    raw_merra_coords.append((g_lat, g_lon))

        h3_base_schema = {
            "h3_cell_sk": pl.UInt64,
            "region_id": pl.Utf8,
            "h3_index_res7": pl.Utf8,
            "h3_index_res5_parent": pl.Utf8,
            "h3_index_res6_parent": pl.Utf8,
            "centroid_lat": pl.Float64,
            "centroid_lon": pl.Float64,
            "cell_area_km2": pl.Float64,
            "static_water_mask": pl.Boolean,
        }
        snap_lat_h3, snap_lon_h3 = _snap_merra2_grid_exprs("centroid_lat", "centroid_lon")
        h3_valid_lf = (
            pl.DataFrame(h3_rows, schema=h3_base_schema)
            .lazy()
            .with_columns(
                snap_lat_h3.alias("_grid_lat"),
                snap_lon_h3.alias("_grid_lon"),
            )
            .with_columns(
                safe_positive_int64_hash(
                    pl.struct(
                        [
                            pl.col("_grid_lat").alias("grid_lat"),
                            pl.col("_grid_lon").alias("grid_lon"),
                        ]
                    )
                ).alias("merra2_cell_key")
            )
            .select(list(h3_schema.names()))
            .cast(h3_schema)
        )

        h3_sentinel_lf = (
            pl.DataFrame(
                [
                    {
                        "h3_cell_sk": SENTINEL_H3_SK,
                        "region_id": SENTINEL_REGION_ID,
                        "h3_index_res7": "0",
                        "h3_index_res5_parent": "0",
                        "h3_index_res6_parent": "0",
                        "centroid_lat": 0.0,
                        "centroid_lon": 0.0,
                        "cell_area_km2": 0.0,
                        "merra2_cell_key": SENTINEL_INT_KEY,
                        "static_water_mask": False,
                    }
                ],
                schema=h3_schema,
            )
            .lazy()
            .cast(h3_schema)
        )

        raw_merra_lf = pl.DataFrame(
            [{"_raw_lat": float(la), "_raw_lon": float(lo)} for la, lo in raw_merra_coords],
            schema={"_raw_lat": pl.Float64, "_raw_lon": pl.Float64},
        ).lazy()
        self._upsert_dim_merra2_grid(raw_merra_lf, run_id, include_sentinel=True)
        self._gold.write_partitioned_atomic(
            h3_sentinel_lf,
            "dim_h3_cell",
            ["region_id"],
            GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_REGION_ID,)],
        )
        if regions:
            self._gold.write_partitioned_atomic(
                h3_valid_lf,
                "dim_h3_cell",
                ["region_id"],
                GOLD_DIM_H3_CELL_ARROW_SCHEMA,
                run_id,
                replace_partitions=True,
                target_partitions=[(r.region_id,) for r in regions],
            )

    def _upsert_dim_merra2_grid(
        self,
        raw_coords_lf: pl.LazyFrame,
        run_id: str,
        *,
        include_sentinel: bool = False,
    ) -> None:
        merra_schema = arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
        snap_lat_m, snap_lon_m = _snap_merra2_grid_exprs("_raw_lat", "_raw_lon")
        merra_valid_lf = (
            raw_coords_lf.filter(pl.col("_raw_lat").is_finite() & pl.col("_raw_lon").is_finite())
            .with_columns(
                snap_lat_m.alias("grid_lat"),
                snap_lon_m.alias("grid_lon"),
            )
            .with_columns(
                safe_positive_int64_hash(pl.struct([pl.col("grid_lat"), pl.col("grid_lon")])).alias(
                    "merra2_cell_key"
                ),
                pl.lit("0.5x0.625", dtype=pl.Utf8).alias("grid_resolution_deg"),
            )
            .select(list(merra_schema.names()))
            .unique(subset=["merra2_cell_key"], keep="first")
            .cast(merra_schema)
        )
        parts: list[pl.LazyFrame] = [merra_valid_lf]
        if include_sentinel:
            merra_sentinel_lf = (
                pl.DataFrame(
                    [
                        {
                            "merra2_cell_key": SENTINEL_INT_KEY,
                            "grid_lat": 0.0,
                            "grid_lon": 0.0,
                            "grid_resolution_deg": "UNKNOWN",
                        }
                    ],
                    schema=merra_schema,
                )
                .lazy()
                .cast(merra_schema)
            )
            parts.insert(0, merra_sentinel_lf)

        candidate_lf = (
            pl.concat(parts, how="vertical")
            .unique(subset=["merra2_cell_key"], keep="last")
            .cast(merra_schema)
        )
        existing_merra_lf = self._gold.scan(
            "dim_merra2_grid", expected_arrow_schema=GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA
        ).cast(merra_schema)
        missing_check = (
            candidate_lf.join(
                existing_merra_lf.select("merra2_cell_key"),
                on="merra2_cell_key",
                how="anti",
            )
            .limit(1)
            .collect(engine="streaming")
        )
        if missing_check.is_empty():
            return

        all_merra_lf = (
            pl.concat([existing_merra_lf, candidate_lf], how="vertical")
            .unique(subset=["merra2_cell_key"], keep="last")
            .cast(merra_schema)
        )
        self._gold.write_partitioned_atomic(
            all_merra_lf,
            "dim_merra2_grid",
            [],
            GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
            run_id,
        )

    def _seed_partitioned_sentinels(self, run_id: str) -> None:
        weather_schema = arrow_schema_to_polars(GOLD_DIM_WEATHER_ARROW_SCHEMA)
        weather_sentinel = pl.DataFrame(
            [
                {
                    "weather_key": SENTINEL_INT_KEY,
                    "region_id": SENTINEL_REGION_ID,
                    "year": 0,
                    "month": 0,
                    "merra2_cell_key": SENTINEL_INT_KEY,
                    "date_key": SENTINEL_INT_KEY,
                    "t2m_c": None,
                    "rh2m_pct": None,
                    "ws10m_ms": None,
                    "wd10m_deg": None,
                    "prectotcorr_mm_day": None,
                    "gwettop_frac": None,
                    "gwetroot_frac": None,
                    "vpd_kpa": None,
                    "dryness_index_composite": None,
                    "processing_tier": "UNKNOWN",
                }
            ],
            schema=weather_schema,
        ).lazy()
        self._gold.write_partitioned_atomic(
            weather_sentinel,
            "dim_weather",
            ["region_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_REGION_ID, 0, 0)],
        )

        veg_schema = arrow_schema_to_polars(GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA)
        veg_sentinel = pl.DataFrame(
            [
                {
                    "veg_land_key": SENTINEL_INT_KEY,
                    "region_id": SENTINEL_REGION_ID,
                    "year": 0,
                    "h3_cell_sk": SENTINEL_H3_SK,
                    "lc_type1_igbp_code": -1,
                    "lc_type1_label": "UNKNOWN",
                    "fuel_group": "UNKNOWN",
                    "ndvi_16d": None,
                    "evi_16d": None,
                    "percent_tree_cover": None,
                    "percent_non_tree_veg": None,
                    "elevation_m": None,
                    "slope_deg": None,
                    "aspect_deg": None,
                    "valid_from_date": date(1970, 1, 1),
                    "valid_to_date": SENTINEL_END_DATE,
                    "is_current": True,
                }
            ],
            schema=veg_schema,
        ).lazy()
        self._gold.write_partitioned_atomic(
            veg_sentinel,
            "dim_vegetation_land",
            ["region_id", "year"],
            GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_REGION_ID, 0)],
        )

        event_schema = arrow_schema_to_polars(GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA)
        event_sentinel = pl.DataFrame(
            [
                {
                    "fire_event_key": SENTINEL_STR_KEY,
                    "region_id": SENTINEL_REGION_ID,
                    "year": 0,
                    "month": 0,
                    "start_datetime_utc": datetime(1970, 1, 1, tzinfo=UTC),
                    "end_datetime_utc": datetime(1970, 1, 1, tzinfo=UTC),
                    "centroid_h3_res7": "0",
                    "duration_hours": 0.0,
                    "detection_count": 0,
                    "peak_frp_harmonized_mw": 0.0,
                    "total_fre_gj_proxy": 0.0,
                    "observed_by_modis": False,
                    "observed_by_viirs": False,
                }
            ],
            schema=event_schema,
        ).lazy()
        self._gold.write_partitioned_atomic(
            event_sentinel,
            "dim_fire_event",
            ["region_id", "year"],
            GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_REGION_ID, 0)],
        )

    def build_partition_dimensions(
        self,
        region_id: str,
        year: int,
        month: int,
        run_id: str,
    ) -> None:
        """Builds partition-scoped dim_weather (monthly) and dim_vegetation_land (full-year)."""
        part_filter = (
            (pl.col("region_id") == region_id)
            & (pl.col("year") == year)
            & (pl.col("month") == month)
        )
        weather_silver = self._silver.scan(
            "silver_meteorology_daily",
            filters=part_filter,
            expected_arrow_schema=SILVER_WEATHER_ARROW_SCHEMA,
        )
        weather_coords_lf = weather_silver.select(
            [
                pl.col("merra2_lat").alias("_raw_lat"),
                pl.col("merra2_lon").alias("_raw_lon"),
            ]
        ).unique()
        self._upsert_dim_merra2_grid(weather_coords_lf, run_id)

        dim_weather_lf = (
            weather_silver.with_columns(
                pl.col("obs_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("date_key"),
            )
            .with_columns(
                safe_positive_int64_hash(
                    pl.struct(
                        [
                            pl.col("region_id"),
                            pl.col("merra2_cell_key"),
                            pl.col("date_key"),
                        ]
                    )
                ).alias("weather_key")
            )
            .sort("ingested_at_utc")
            .unique(subset=["merra2_cell_key", "date_key"], keep="last")
        )
        self._gold.write_partitioned_atomic(
            dim_weather_lf,
            "dim_weather",
            ["region_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(region_id, year, month)],
        )

        land_silver = self._silver.scan(
            "silver_land_context",
            filters=(pl.col("region_id") == region_id) & (pl.col("year") == year),
            expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA,
        )
        igbp_col = pl.col("lc_type1_igbp_code").cast(pl.Int32)
        dim_veg_lf = (
            land_silver.with_columns(
                safe_positive_int64_hash(
                    pl.struct(
                        [
                            pl.col("region_id"),
                            pl.col("year"),
                            pl.col("h3_cell_sk"),
                            pl.col("valid_from_date"),
                        ]
                    )
                ).alias("veg_land_key"),
                pl.col("valid_to_date").fill_null(SENTINEL_END_DATE).alias("valid_to_date"),
                igbp_col.replace_strict(_IGBP_LABELS, default="Unclassified").alias(
                    "lc_type1_label"
                ),
                igbp_col.replace_strict(_IGBP_FUEL_GROUPS, default="DEFAULT_FUEL").alias(
                    "fuel_group"
                ),
            )
            .with_columns((pl.col("valid_to_date") == SENTINEL_END_DATE).alias("is_current"))
            .sort("ingested_at_utc")
            .unique(subset=["h3_cell_sk", "valid_from_date"], keep="last")
        )
        self._gold.write_partitioned_atomic(
            dim_veg_lf,
            "dim_vegetation_land",
            ["region_id", "year"],
            GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(region_id, year)],
        )
