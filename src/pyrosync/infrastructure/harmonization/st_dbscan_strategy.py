"""Rolling-halo ST-DBSCAN clustering and unclustered baseline Gold event strategies."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pyrosync.domain.contracts.gold_contracts import SENTINEL_STR_KEY
from pyrosync.domain.policies.global_sharding import is_valid_h3_shard, shard_owner_expr
from pyrosync.domain.ports.harmonization import FireEventClusteringStrategyPort

_R_EARTH_M = 6_371_007.181


class STDBSCANEventStrategy(FireEventClusteringStrategyPort):
    """O(N log N) ECEF + temporal cKDTree ST-DBSCAN with cross-month event inheritance."""

    def __init__(
        self,
        eps_spatial_m: float = 1500.0,
        eps_temporal_hours: float = 24.0,
        min_samples: int = 2,
        shard_res: int = 1,
    ) -> None:
        self._eps_spatial_m = eps_spatial_m
        self._eps_temporal_hours = eps_temporal_hours
        self._min_samples = min_samples
        self._shard_res = shard_res

    def cluster_events(
        self,
        detections_lf: pl.LazyFrame,
        halo_lf: pl.LazyFrame,
        shard_id: str,
        year: int,
        month: int,
        prior_committed_events_lf: pl.LazyFrame | None = None,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        empty_touched = pl.LazyFrame(schema={"fire_event_key": pl.Utf8})
        det_schema = detections_lf.collect_schema()
        halo_schema = halo_lf.collect_schema()
        det_id_col = "detection_nk" if "detection_nk" in det_schema else "detection_sk"
        halo_id_col = "detection_nk" if "detection_nk" in halo_schema else "detection_sk"

        target_start = datetime(year, month, 1, tzinfo=UTC)
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        target_end = datetime(next_year, next_month, 1, tzinfo=UTC)

        if prior_committed_events_lf is not None:
            prior_schema = prior_committed_events_lf.collect_schema()
            prior_id_col = "detection_sk" if "detection_sk" in prior_schema else "detection_nk"
            valid_priors = (
                prior_committed_events_lf.filter(
                    pl.col("fire_event_key").is_not_null()
                    & (pl.col("fire_event_key") != SENTINEL_STR_KEY)
                )
                .select(
                    [
                        pl.col(prior_id_col).cast(pl.UInt64).alias(halo_id_col),
                        pl.col("fire_event_key").cast(pl.Utf8).alias("_prior_key"),
                    ]
                )
                .unique(subset=[halo_id_col], keep="first")
            )
            halo_enriched = halo_lf.join(valid_priors, on=halo_id_col, how="left")
        else:
            halo_enriched = halo_lf.with_columns(pl.lit(None, dtype=pl.Utf8).alias("_prior_key"))

        h3_sk_expr = (
            pl.col("h3_cell_sk").cast(pl.UInt64).alias("_h3_cell_sk")
            if "h3_cell_sk" in halo_schema
            else pl.lit(0, dtype=pl.UInt64).alias("_h3_cell_sk")
        )
        row_shard_expr = (
            pl.col("shard_id").cast(pl.Utf8).alias("_row_shard_id")
            if "shard_id" in halo_schema
            else pl.lit(shard_id, dtype=pl.Utf8).alias("_row_shard_id")
        )

        halo_df = (
            halo_enriched.select(
                [
                    pl.col(halo_id_col).cast(pl.UInt64).alias("_det_id"),
                    pl.col("acq_datetime_utc"),
                    pl.col("latitude").cast(pl.Float64),
                    pl.col("longitude").cast(pl.Float64),
                    h3_sk_expr,
                    row_shard_expr,
                    pl.col("_prior_key"),
                ]
            )
            .sort(["acq_datetime_utc", "_det_id"])
            .collect(engine="streaming")
        )
        n = halo_df.height
        if n == 0:
            return (
                detections_lf.with_columns(
                    pl.lit(SENTINEL_STR_KEY, dtype=pl.Utf8).alias("fire_event_key")
                ),
                empty_touched,
            )

        lat_rad = np.radians(halo_df.get_column("latitude").to_numpy())
        lon_rad = np.radians(halo_df.get_column("longitude").to_numpy())
        cos_lat = np.cos(lat_rad)
        xyz_m = np.column_stack(
            [
                _R_EARTH_M * cos_lat * np.cos(lon_rad),
                _R_EARTH_M * cos_lat * np.sin(lon_rad),
                _R_EARTH_M * np.sin(lat_rad),
            ]
        )
        epoch_hours = (
            halo_df.get_column("acq_datetime_utc").dt.epoch("us").to_numpy() / 3_600_000_000.0
        )

        # Spatial radius pairs -> immediate temporal pruning |dt| <= eps_temporal_hours
        tree = cKDTree(xyz_m)
        pairs = tree.query_pairs(r=self._eps_spatial_m, output_type="ndarray")
        if pairs.shape[0] > 0:
            u, v = pairs[:, 0], pairs[:, 1]
            t_mask = np.abs(epoch_hours[u] - epoch_hours[v]) <= self._eps_temporal_hours
            u, v = u[t_mask], v[t_mask]
        else:
            u = np.empty(0, dtype=np.int64)
            v = np.empty(0, dtype=np.int64)

        # Core-point density check (neighbors count >= min_samples - 1)
        deg = np.bincount(np.concatenate([u, v]), minlength=n)
        core_mask = deg >= max(self._min_samples - 1, 0)
        keep_edges = (
            core_mask[u] & core_mask[v] if self._min_samples > 1 else np.ones(len(u), dtype=bool)
        )
        u_core, v_core = u[keep_edges], v[keep_edges]

        rows_idx = np.concatenate([u_core, v_core])
        cols_idx = np.concatenate([v_core, u_core])
        adj = csr_matrix(
            (np.ones(len(rows_idx), dtype=np.int8), (rows_idx, cols_idx)),
            shape=(n, n),
        )
        _, labels = connected_components(adj, directed=False, return_labels=True)

        comp_sizes = np.bincount(labels)
        is_noise = comp_sizes[labels] < self._min_samples
        comp_id_arr = np.where(is_noise, -1, labels)

        origin_shard_expr = (
            shard_owner_expr(
                "_origin_h3_sk",
                shard_res=self._shard_res,
                fallback_col="_origin_row_shard",
            )
            if is_valid_h3_shard(shard_id)
            else pl.col("_origin_row_shard")
        )

        labeled_lf = (
            halo_df.with_columns(pl.Series("_comp_id", comp_id_arr))
            .lazy()
            .with_columns(
                pl.col("_prior_key")
                .sort_by(["acq_datetime_utc", "_prior_key", "_det_id"])
                .drop_nulls()
                .first()
                .over("_comp_id")
                .alias("_inherited_key"),
                pl.col("_h3_cell_sk")
                .sort_by(["acq_datetime_utc", "_det_id"])
                .first()
                .over("_comp_id")
                .alias("_origin_h3_sk"),
                pl.col("_row_shard_id")
                .sort_by(["acq_datetime_utc", "_det_id"])
                .first()
                .over("_comp_id")
                .alias("_origin_row_shard"),
                pl.col("acq_datetime_utc")
                .sort_by(["acq_datetime_utc", "_det_id"])
                .first()
                .over("_comp_id")
                .dt.strftime("%Y%m%d")
                .alias("_min_d"),
                pl.col("_det_id")
                .sort_by(["acq_datetime_utc", "_det_id"])
                .first()
                .over("_comp_id")
                .alias("_min_nk"),
            )
            .with_columns(origin_shard_expr.alias("_origin_shard"))
            .with_columns(
                pl.when(pl.col("_comp_id") < 0)
                .then(pl.lit(SENTINEL_STR_KEY, dtype=pl.Utf8))
                .when(pl.col("_inherited_key").is_not_null())
                .then(pl.col("_inherited_key"))
                .otherwise(
                    pl.format(
                        "{}_{}_{}",
                        pl.col("_origin_shard"),
                        pl.col("_min_d"),
                        pl.col("_min_nk"),
                    )
                )
                .cast(pl.Utf8)
                .alias("fire_event_key")
            )
        )

        target_map_lf = labeled_lf.filter(
            (pl.col("acq_datetime_utc") >= target_start) & (pl.col("acq_datetime_utc") < target_end)
        ).select(["_det_id", "fire_event_key"])

        det_base = (
            detections_lf.drop("fire_event_key")
            if "fire_event_key" in det_schema
            else detections_lf
        )
        detections_with_key = det_base.join(
            target_map_lf,
            left_on=det_id_col,
            right_on="_det_id",
            how="left",
        ).with_columns(pl.col("fire_event_key").fill_null(SENTINEL_STR_KEY).cast(pl.Utf8))

        touched_keys_lf = (
            target_map_lf.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)
            .select(pl.col("fire_event_key").cast(pl.Utf8))
            .unique()
        )
        return detections_with_key, touched_keys_lf


class UnclusteredEventStrategy(FireEventClusteringStrategyPort):
    """No-clustering baseline assigning sentinel key '-1' with full v2.3 schema parity."""

    def cluster_events(
        self,
        detections_lf: pl.LazyFrame,
        halo_lf: pl.LazyFrame,
        shard_id: str,
        year: int,
        month: int,
        prior_committed_events_lf: pl.LazyFrame | None = None,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        detections_with_key = detections_lf.with_columns(
            pl.lit(SENTINEL_STR_KEY, dtype=pl.Utf8).alias("fire_event_key")
        )
        empty_touched_keys = pl.LazyFrame(schema={"fire_event_key": pl.Utf8})
        return detections_with_key, empty_touched_keys
