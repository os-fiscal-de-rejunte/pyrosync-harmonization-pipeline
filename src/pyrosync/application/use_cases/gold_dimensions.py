"""Gold Star/Snowflake conformed dimension seeding and partition dimension builder."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime

import h3
import numpy as np
import polars as pl
import polars_h3 as plh3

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
    SENTINEL_SHARD_ID,
    SENTINEL_STR_KEY,
)
from pyrosync.domain.models.entities import SensorSpec, SpatialShardSpec
from pyrosync.domain.policies.spatial_poly import geojson_or_bbox_to_h3_poly
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort

_MERRA2_LAT_STEP = 0.5
_MERRA2_LON_STEP = 0.625
_H3_SEED_BATCH_SIZE = 32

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
    clean_lon = (
        pl.when(snap_lon >= 180.0)
        .then(-180.0)
        .when(snap_lon == 0.0)
        .then(0.0)
        .otherwise(snap_lon)
        .cast(pl.Float64)
    )
    return clean_lat, clean_lon


def _resolve_shard_child_cells(shard: SpatialShardSpec, grid_res: int) -> list[str]:
    if h3.is_valid_cell(shard.shard_id):
        cell_res = int(h3.get_resolution(shard.shard_id))
        if cell_res < grid_res:
            return sorted(str(c) for c in h3.cell_to_children(shard.shard_id, grid_res))
        if cell_res == grid_res:
            return [shard.shard_id]
        return [str(h3.cell_to_parent(shard.shard_id, grid_res))]
    bbox = shard.primary_bbox
    cells = sorted(
        str(c) for c in h3.polygon_to_cells(geojson_or_bbox_to_h3_poly(bbox), res=grid_res)
    )
    if cells:
        return cells
    c_lat, c_lon = bbox.center
    return [str(h3.latlng_to_cell(c_lat, c_lon, grid_res))]


class GoldDimensionBuilderUseCase:
    """Seeds conformed Gold dimensions (incl. single-copy sentinels) and partitioned dims."""

    def __init__(
        self,
        silver_repo: PartitionedParquetRepositoryPort,
        gold_repo: PartitionedParquetRepositoryPort,
        *,
        grid_resolution: int = 6,
    ) -> None:
        self._silver = silver_repo
        self._gold = gold_repo
        self._grid_res = grid_resolution

    def seed_conformed_dimensions(
        self,
        shards: Sequence[SpatialShardSpec],
        sensors: Sequence[SensorSpec],
        start_year: int,
        end_year: int,
        run_id: str,
    ) -> None:
        """Seeds global conformed dimensions and isolated single-copy __sentinel__ partitions."""
        self._seed_dim_date(start_year, end_year, run_id)
        self._seed_dim_observation_mask(run_id)
        self._seed_dim_sensor(sensors, run_id)
        self._seed_dim_merra2_and_h3(shards, run_id)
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
        records: list[dict[str, object]] = [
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
        ]
        key_seq = 1
        for spec in sorted(sensors, key=lambda s: s.sensor_code):
            for epoch in sorted(spec.epochs, key=lambda ep: ep.valid_from_date):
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
                        "valid_from_date": epoch.valid_from_date,
                        "valid_to_date": epoch.valid_to_date or SENTINEL_END_DATE,
                        "is_current": epoch.valid_to_date is None,
                    }
                )
                key_seq += 1

        schema = arrow_schema_to_polars(GOLD_DIM_SENSOR_ARROW_SCHEMA)
        self._gold.write_partitioned_atomic(
            pl.DataFrame(records, schema=schema).lazy(),
            "dim_sensor",
            [],
            GOLD_DIM_SENSOR_ARROW_SCHEMA,
            run_id,
        )

    def _build_h3_cells_lf(
        self,
        shards: Sequence[SpatialShardSpec],
        h3_schema: pl.Schema,
    ) -> pl.LazyFrame:
        shard_ids_col: list[str] = []
        h3_cells_col: list[str] = []
        for shard in shards:
            cells = _resolve_shard_child_cells(shard, self._grid_res)
            shard_ids_col.extend([shard.shard_id] * len(cells))
            h3_cells_col.extend(cells)

        snap_lat_h3, snap_lon_h3 = _snap_merra2_grid_exprs("centroid_lat", "centroid_lon")
        return (
            pl.DataFrame(
                {"shard_id": shard_ids_col, "h3_index": h3_cells_col},
                schema={"shard_id": pl.Utf8, "h3_index": pl.Utf8},
            )
            .lazy()
            .with_columns(
                plh3.str_to_int("h3_index").cast(pl.UInt64).alias("h3_cell_sk"),
                pl.lit(self._grid_res, dtype=pl.Int8).alias("grid_resolution"),
                (
                    plh3.cell_to_parent("h3_index", 5)
                    if self._grid_res >= 5
                    else pl.lit("0", dtype=pl.Utf8)
                ).alias("h3_index_res5_parent"),
                (
                    plh3.cell_to_parent("h3_index", 6)
                    if self._grid_res >= 6
                    else pl.lit("0", dtype=pl.Utf8)
                ).alias("h3_index_res6_parent"),
                plh3.cell_to_lat("h3_index").cast(pl.Float64).alias("centroid_lat"),
                plh3.cell_to_lng("h3_index").cast(pl.Float64).alias("centroid_lon"),
                plh3.cell_area("h3_index", unit="km^2").cast(pl.Float64).alias("cell_area_km2"),
                pl.lit("UNKNOWN", dtype=pl.Utf8).alias("biome_group"),
                pl.lit(False).alias("static_water_mask"),
            )
            .with_columns(
                (pl.col("centroid_lat").abs() >= 70.0).alias("is_polar_ice"),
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

    def _seed_dim_merra2_and_h3(self, shards: Sequence[SpatialShardSpec], run_id: str) -> None:
        h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)

        # Canonical global 361 x 576 MERRA-2 lattice (0.5 deg lat x 0.625 deg lon)
        lats = np.round(np.arange(-180, 181, dtype=np.float64) * _MERRA2_LAT_STEP, 4)
        lons = np.round(np.arange(-288, 288, dtype=np.float64) * _MERRA2_LON_STEP, 4)
        grid_la, grid_lo = np.meshgrid(lats, lons, indexing="ij")
        raw_merra_lf = pl.DataFrame(
            {
                "_raw_lat": grid_la.ravel().astype(np.float64),
                "_raw_lon": grid_lo.ravel().astype(np.float64),
            }
        ).lazy()

        h3_sentinel_lf = (
            pl.DataFrame(
                [
                    {
                        "h3_cell_sk": SENTINEL_H3_SK,
                        "shard_id": SENTINEL_SHARD_ID,
                        "h3_index": "0",
                        "grid_resolution": self._grid_res,
                        "h3_index_res5_parent": "0",
                        "h3_index_res6_parent": "0",
                        "centroid_lat": 0.0,
                        "centroid_lon": 0.0,
                        "cell_area_km2": 0.0,
                        "merra2_cell_key": SENTINEL_INT_KEY,
                        "biome_group": "UNKNOWN",
                        "is_polar_ice": False,
                        "static_water_mask": False,
                    }
                ],
                schema=h3_schema,
            )
            .lazy()
            .cast(h3_schema)
        )

        self._upsert_dim_merra2_grid(raw_merra_lf, run_id, include_sentinel=True)
        self._gold.write_partitioned_atomic(
            h3_sentinel_lf,
            "dim_h3_cell",
            ["shard_id"],
            GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_SHARD_ID,)],
        )
        for offset in range(0, len(shards), _H3_SEED_BATCH_SIZE):
            batch = shards[offset : offset + _H3_SEED_BATCH_SIZE]
            h3_batch_lf = self._build_h3_cells_lf(batch, h3_schema)
            self._gold.write_partitioned_atomic(
                h3_batch_lf,
                "dim_h3_cell",
                ["shard_id"],
                GOLD_DIM_H3_CELL_ARROW_SCHEMA,
                run_id,
                replace_partitions=True,
                target_partitions=[(s.shard_id,) for s in batch],
            )

    def refresh_h3_cell_biomes(self, shard_ids: Sequence[str], run_id: str) -> int:
        """Stage 2 enrichment: refreshes dim_h3_cell biome_group & water mask from Silver land."""
        h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
        updated_shards = 0
        for shard_id in shard_ids:
            if shard_id == SENTINEL_SHARD_ID:
                continue
            existing_h3_lf = self._gold.scan(
                "dim_h3_cell",
                filters=pl.col("shard_id") == shard_id,
                expected_arrow_schema=GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            )
            if existing_h3_lf.limit(1).collect(engine="streaming").is_empty():
                continue

            land_lf = self._silver.scan(
                "silver_land_context",
                filters=pl.col("shard_id") == shard_id,
                expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA,
            ).filter(pl.col("lc_type1_igbp_code").is_between(0, 17))
            if land_lf.limit(1).collect(engine="streaming").is_empty():
                continue

            modal_igbp_lf = (
                land_lf.group_by(["h3_cell_sk", "lc_type1_igbp_code"])
                .agg(
                    [
                        pl.len().alias("_cnt"),
                        pl.col("valid_from_date").max().alias("_latest_date"),
                        pl.col("static_water_mask").cast(pl.Int64).sum().alias("_water_cnt"),
                    ]
                )
                .sort(
                    ["h3_cell_sk", "_cnt", "_latest_date", "lc_type1_igbp_code"],
                    descending=[False, True, True, False],
                )
                .unique(subset=["h3_cell_sk"], keep="first")
                .with_columns(
                    pl.col("lc_type1_igbp_code")
                    .cast(pl.Int32)
                    .replace_strict(_IGBP_FUEL_GROUPS, default="UNKNOWN")
                    .cast(pl.Utf8)
                    .alias("_new_biome_group"),
                    (
                        pl.col("lc_type1_igbp_code").is_in([0, 17])
                        | (pl.col("_water_cnt") * 2 >= pl.col("_cnt"))
                    ).alias("_new_static_water_mask"),
                )
                .select(["h3_cell_sk", "_new_biome_group", "_new_static_water_mask"])
            )

            refreshed_lf = (
                existing_h3_lf.join(modal_igbp_lf, on="h3_cell_sk", how="left")
                .with_columns(
                    pl.col("_new_biome_group")
                    .fill_null(pl.col("biome_group"))
                    .alias("biome_group"),
                    pl.col("_new_static_water_mask")
                    .fill_null(pl.col("static_water_mask"))
                    .alias("static_water_mask"),
                )
                .drop(["_new_biome_group", "_new_static_water_mask"])
                .select(list(h3_schema.names()))
                .cast(h3_schema)
            )
            self._gold.write_partitioned_atomic(
                refreshed_lf,
                "dim_h3_cell",
                ["shard_id"],
                GOLD_DIM_H3_CELL_ARROW_SCHEMA,
                run_id,
                replace_partitions=True,
                target_partitions=[(shard_id,)],
            )
            updated_shards += 1
        return updated_shards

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
                    "shard_id": SENTINEL_SHARD_ID,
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
            ["shard_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_SHARD_ID, 0, 0)],
        )

        veg_schema = arrow_schema_to_polars(GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA)
        veg_sentinel = pl.DataFrame(
            [
                {
                    "veg_land_key": SENTINEL_INT_KEY,
                    "shard_id": SENTINEL_SHARD_ID,
                    "year": 0,
                    "lc_source_year": 1970,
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
            ["shard_id", "year"],
            GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_SHARD_ID, 0)],
        )

        event_schema = arrow_schema_to_polars(GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA)
        event_sentinel = pl.DataFrame(
            [
                {
                    "fire_event_key": SENTINEL_STR_KEY,
                    "shard_id": SENTINEL_SHARD_ID,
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
            ["shard_id", "year"],
            GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(SENTINEL_SHARD_ID, 0)],
        )

    def build_partition_dimensions(
        self,
        shard_id: str,
        year: int,
        month: int,
        run_id: str,
    ) -> None:
        """Builds partition-scoped dim_weather (monthly) and dim_vegetation_land (full-year)."""
        part_filter = (
            (pl.col("shard_id") == shard_id) & (pl.col("year") == year) & (pl.col("month") == month)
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
                            pl.col("shard_id"),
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
            ["shard_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(shard_id, year, month)],
        )

        land_silver = self._silver.scan(
            "silver_land_context",
            filters=(pl.col("shard_id") == shard_id) & pl.col("year").is_in([year - 1, year]),
            expected_arrow_schema=SILVER_LAND_ARROW_SCHEMA,
        )
        igbp_col = pl.col("lc_type1_igbp_code").cast(pl.Int32)
        dim_veg_lf = (
            land_silver.sort(["year", "ingested_at_utc"])
            .unique(subset=["h3_cell_sk", "valid_from_date"], keep="last")
            .sort(["h3_cell_sk", "valid_from_date"])
            .with_columns(
                pl.lit(year, dtype=pl.Int16).alias("year"),
                pl.col("valid_from_date")
                .shift(-1)
                .over(["shard_id", "h3_cell_sk"])
                .fill_null(pl.lit(SENTINEL_END_DATE, dtype=pl.Date))
                .alias("valid_to_date"),
            )
            .with_columns(
                safe_positive_int64_hash(
                    pl.struct(
                        [
                            pl.col("shard_id"),
                            pl.col("year"),
                            pl.col("h3_cell_sk"),
                            pl.col("valid_from_date"),
                        ]
                    )
                ).alias("veg_land_key"),
                igbp_col.replace_strict(_IGBP_LABELS, default="Unclassified").alias(
                    "lc_type1_label"
                ),
                igbp_col.replace_strict(_IGBP_FUEL_GROUPS, default="DEFAULT_FUEL").alias(
                    "fuel_group"
                ),
            )
            .with_columns((pl.col("valid_to_date") == SENTINEL_END_DATE).alias("is_current"))
        )
        self._gold.write_partitioned_atomic(
            dim_veg_lf,
            "dim_vegetation_land",
            ["shard_id", "year"],
            GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
            run_id,
            replace_partitions=True,
            target_partitions=[(shard_id, year)],
        )
