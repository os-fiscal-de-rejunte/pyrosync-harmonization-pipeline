# ADR-001: Uber H3 Discrete Spatial Indexing & Rolling-Halo ST-DBSCAN Clustering

- **Status:** Accepted
- **Scope:** `H3HexGridStrategy`, `SilverMasksTransformer`, `GoldDimensionBuilderUseCase`, `STDBSCANEventStrategy`, `UnclusteredEventStrategy`

## Context

Wildfire detections from MODIS (`MOD14A1` / `MYD14A1`, 1000 m nadir) and VIIRS (`VNP14A1` / `VJ114A1` / `VJ214A1` or 375 m `VNP14IMG` swaths) exhibit heterogeneous pixel footprints (`pixel_area_km2 = scan_km * track_km`) that expand at high off-nadir scan angles. Downstream fire-regime and drought modeling requires:

1. A hierarchical, equal-area discrete spatial grid unifying detections, cloud/water/bowtie observation masks, land cover (`MCD12Q1.061`), vegetation (`MOD13Q1.061`, `MOD44B.061`), and slope/aspect (`NASADEM_HGT.001`).
2. Multi-sensor wildfire event grouping (`dim_fire_event`) that links contemporaneous MODIS + VIIRS hotspots into single physical fire events without losing cross-month continuity or leaking `O(N^2)` memory.

## Decision

1. **Dual H3 Resolution Indexing (`h3_resolution: 7`, `sub_h3_resolution: 8`)**:
   - Canonical AOI grid cells (`dim_h3_cell`, `fact_grid_daily_fire_state`, `silver_observation_masks`, `silver_land_context`) use **Uber H3 Resolution 7** (~5.161 km^2 average hexagon area), generated deterministically via `h3.LatLngPoly` and indexed in Polars using native Rust `polars-h3` expressions (`UInt64` `h3_cell_sk` + 15-char hex `h3_index_res7`, plus `res5` and `res6` parents).
   - High-precision detection facts (`fact_fire_detections`) additionally carry **H3 Resolution 8** (`h3_index_res8`, ~0.737 km^2) to preserve sub-kilometer VIIRS spatial fidelity.
2. **Configurable `spatial_strategy` (`st_dbscan` default vs `h3_grid` / `unclustered`)**:
   - Under `st_dbscan` (`STDBSCANEventStrategy`), `Silver`/`Gold` projects WGS84 coordinates to 3D Earth-Centered Earth-Fixed (ECEF) Cartesian coordinates (`R_EARTH_M = 6,371,007.181` m) and uses `scipy.spatial.cKDTree.query_pairs(r=eps_spatial_m)` (`1500.0` m default) in `O(N log N)` time, immediately pruning edges where `|delta_t| > eps_temporal_hours` (`24.0` h default), enforcing core degree `>= min_samples - 1` (`min_samples=2`), and extracting connected components via `scipy.sparse.csgraph.connected_components`.
   - **Rolling Month-Boundary Halo**: Queries `[month_start - halo_hours, month_end]` (`halo_hours=24`), joins previously committed `fire_event_key`s inside `[month_start - halo_hours, month_start)` (`_prior_key`), and inherits the earliest prior key whenever a fire cluster spans month or year boundaries.
   - Under `h3_grid` (`UnclusteredEventStrategy`), clustering is skipped and detections reference the `"-1"` sentinel in `dim_fire_event`, isolating spatial aggregation strictly to H3 Resolution 7/8 grids.

## Consequences

- Zero Python row-by-row H3 or distance loops; `polars-h3` and `cKDTree` vectorize over hundreds of thousands of detections in milliseconds.
- `dim_fire_event` is partitioned by `(region_id, year)` anchored to `start_datetime_utc.year`, ensuring cross-month and cross-year wildfires accumulate lifetime metrics (`duration_hours`, `detection_count`, `peak_frp_harmonized_mw`, `total_fre_gj_proxy`, `observed_by_modis`, `observed_by_viirs`) without duplicating event keys across years.
