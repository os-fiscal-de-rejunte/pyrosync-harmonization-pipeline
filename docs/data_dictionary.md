# PyroSync Data Dictionary

Authoritative Arrow/Parquet schemas across the **23 Medallion & ML datasets** (`src/pyrosync/domain/contracts/arrow_schemas.py`: 6 Bronze, 4 Silver, 13 Gold including 3 ML tables) plus the **6 SQLite WAL state tables** (`src/pyrosync/infrastructure/persistence/sqlite_checkpoint_store.py`).

## 1. Common Bronze Audit Columns

Every Bronze table embeds these **9 audit columns**:

| Column | Arrow Type | Nullable | Description |
|---|---|---|---|
| `ingestion_id` | `string` | No | Unique run/unit ingestion identifier |
| `ingested_at_utc` | `timestamp[us, tz=UTC]` | No | UTC ingestion timestamp |
| `source_api` | `string` | No | `FIRMS`, `POWER`, `ORNL_MODIS`, `CMR_LPDAAC`, or `APPEEARS` |
| `source_endpoint` | `string` | No | Redacted endpoint path (`{MAP_KEY}` stripped) |
| `source_product` | `string` | No | NASA/planetary product or collection ID (e.g. `MODIS_SP`, `VNP14A1`) |
| `processing_tier` | `string` | No | `SP`, `NRT`, `STATIC`, or `REANALYSIS` |
| `partition_key` | `string` | No | Hive partition path (e.g. `shard_id=81817ffffffffff/year=2025/month=9`) |
| `payload_checksum_sha256` | `string` | No | SHA-256 hex digest of raw archived payload |
| `raw_blob_uri` | `string` | Yes | Confined archive path inside `data/raw_blobs/` (or empty/null for S3/STAC zero-blob metadata) |

## 2. Bronze Datasets (6 Tables under `data/bronze/` or `PYROSYNC_COLD_STORE_URI`)

| Dataset | Partitioning | Columns (beyond 9 Audit Columns) |
|---|---|---|
| `bronze_firms_hotspots` | `shard_id, year, month` | `shard_id` (`string`), `year` (`int16`), `month` (`int8`), `latitude` (`float64`), `longitude` (`float64`), `bright_mir_raw_k` (`float32`), `bright_tir_raw_k` (`float32`), `scan` (`float32`), `track` (`float32`), `acq_date` (`string`), `acq_time` (`string`), `satellite` (`string`), `instrument` (`string`), `confidence_raw` (`string`), `version` (`string`), `frp` (`float32`), `daynight` (`string`), `type_raw` (`int8`, nullable; `null` for 14-col NRT) |
| `bronze_power_daily` | `shard_id, year, month` | `shard_id` (`string`), `year` (`int16`), `month` (`int8`), `merra2_lat` (`float64`), `merra2_lon` (`float64`), `obs_date_yyyymmdd` (`string`), `t2m_raw`, `rh2m_raw`, `ws10m_raw`, `wd10m_raw`, `prectotcorr_raw`, `gwettop_raw`, `gwetroot_raw` (`float32`, nullable; `-999`/`-99` -> `null`) |
| `bronze_ornl_modis_subsets` | `shard_id, year, month` | `shard_id` (`string`), `year` (`int16`), `month` (`int8`), `obs_date` (`date32`), `sensor_code` (`string`), `latitude` (`float64`), `longitude` (`float64`), `fire_mask_code` (`uint8`), `qa_raw` (`uint32`), `max_frp_raw` (`float32`, nullable) |
| `bronze_cmr_viirs_granules` | `shard_id, year, month` | Same `BRONZE_MASK_PIXELS_ARROW_SCHEMA` columns as `bronze_ornl_modis_subsets` |
| `bronze_compact_mask_cells` | `shard_id, year, month` | Pre-aggregated H3 Res-6/7 mask counts from tile-once sinusoidal decoders (`shard_id`, `year`, `month`, `obs_date`, `tile_id`, `h3_cell_sk` (`uint64`), `sensor_code`, `clear_land_px`, `fire_px`, `cloud_px`, `bowtie_px`, `glint_px`, `water_px`, `unprocessed_px`, `total_px`, `qa_valid_px` (all `uint32`), `max_fire_mask_code` (`int8`), `max_frp_raw` (`float32`, nullable)) |
| `bronze_appeears_rasters` | `shard_id, year` | `shard_id` (`string`), `year` (`int16`), `lc_source_year` (`int16`), `h3_cell_sk` (`uint64`), `h3_index` (`string`), `obs_date` (`date32`), `product_id` (`string`), `layer_name` (`string`), `value_raw` (`float32`, nullable), `slope_deg_raw` (`float32`, nullable), `aspect_deg_raw` (`float32`, nullable) |

## 3. Silver Datasets (4 Tables under `data/silver/`)

Invalid or out-of-domain rows are routed to `data/quarantine/dataset=<name>/run_id=<run_id>/`.

- **`silver_firms_detections`** (partitioned by `shard_id, year, month`):
  - Keys & Time: `detection_nk` (`uint64`), `shard_id` (`string`), `year` (`int16`), `month` (`int8`), `acq_date` (`date32`), `acq_datetime_utc` (`timestamp[us, tz=UTC]`), `local_solar_hour` (`float32`), `diurnal_window` (`string`: `LATE_NIGHT` | `MORNING_DAY` | `AFTERNOON_DAY` | `EVENING_NIGHT`).
  - Sensor & Tier: `sensor_family` (`string`), `sensor_code` (`string`), `instrument` (`string`), `satellite` (`string`), `source_product` (`string`), `processing_tier` (`string`), `is_provisional` (`bool`).
  - Spatial & Physics: `latitude` (`float64`), `longitude` (`float64`), `h3_cell_sk` (`uint64`), `h3_index_res7` (`string`), `h3_index_res8` (`string`), `bright_mir_k` (`float32`), `bright_tir_k` (`float32`), `scan_km` (`float32`), `track_km` (`float32`), `pixel_area_km2` (`float32`), `est_scan_angle_deg` (`float32`), `frp_mw` (`float32`), `frp_density_mw_km2` (`float32`), `confidence_pct` (`uint8`), `confidence_tier` (`string`), `thermal_anomaly_type` (`int8`), `daynight` (`string`), `ingestion_id`, `ingested_at_utc`, `payload_checksum_sha256`.
- **`silver_observation_masks`** (partitioned by `shard_id, year, month`):
  - Keys & Counts: `shard_id`, `year`, `month`, `obs_date` (`date32`), `h3_cell_sk` (`uint64`), `h3_index_res7` (`string`), `sensor_code`, `sensor_family`, `processing_tier`, `clear_land_px`, `fire_px`, `cloud_px`, `bowtie_px`, `glint_px`, `water_px`, `unprocessed_px`, `total_px` (all `uint32`), `clear_land_fraction` (`float32`), `qa_valid_fraction` (`float32`), `max_fire_mask_code` (`int8`), `ingestion_id`, `ingested_at_utc`.
- **`silver_meteorology_daily`** (partitioned by `shard_id, year, month`):
  - `merra2_cell_key` (`int64`), `shard_id`, `year`, `month`, `obs_date` (`date32`), `merra2_lat` (`float64`), `merra2_lon` (`float64`), `t2m_c`, `rh2m_pct`, `ws10m_ms`, `wd10m_deg`, `prectotcorr_mm_day`, `gwettop_frac`, `gwetroot_frac`, `vpd_kpa` (Magnus-Tetens kPa), `dryness_index_composite` (all `float32`, nullable), `processing_tier`, `ingestion_id`, `ingested_at_utc`.
- **`silver_land_context`** (partitioned by `shard_id, year`):
  - Contiguous non-overlapping SCD2 intervals per `h3_cell_sk`: `h3_cell_sk` (`uint64`), `h3_index` (`string`), `shard_id`, `year`, `lc_source_year` (`int16`), `valid_from_date` (`date32`), `valid_to_date` (`date32`, `9999-12-31` current), `lc_type1_igbp_code` (`int8`), `ndvi_16d`, `evi_16d`, `percent_tree_cover`, `percent_non_tree_veg`, `elevation_m`, `slope_deg`, `aspect_deg` (all `float32`, nullable), `static_water_mask` (`bool`), `ingestion_id`, `ingested_at_utc`.

## 4. Gold Star/Snowflake & ML Feature Store (13 Tables under `data/gold/`)

Sentinel conventions (`src/pyrosync/domain/contracts/gold_contracts.py`):
- Integer sentinel PK = `-1`, string sentinel PK = `"-1"`, H3 sentinel `h3_cell_sk = 0`.
- Partitioned dimensions isolate single sentinel copies under `shard_id=__sentinel__` so global dimension PK uniqueness (`COUNT(*) == COUNT(DISTINCT pk)`) holds across multi-shard, multi-year scans.
- When `DATABASE_URL` is configured, only the **8 hot serving tables** (`HOT_MEDALLION_DATASET_SPECS`) mirror to Neon/PostgreSQL (`fact_fire_detections`, `fact_grid_daily_fire_state`, `dim_date`, `dim_h3_cell` projected via `HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA`, `dim_sensor`, `dim_observation_mask`, `dim_fire_event`, `ml_hotspot_forecasts`).

### Facts (2 Tables)

1. **`fact_fire_detections`** (partitioned by `shard_id, year, month`; 1 row per reconciled fire pixel; hot TTL default `30d`):
   - PK: `detection_sk` (`uint64`)
   - FKs (all non-null): `date_key` (`int32` -> `dim_date`), `h3_cell_sk` (`uint64` -> `dim_h3_cell`), `sensor_key` (`int16` -> `dim_sensor`), `obs_mask_key` (`int16` -> `dim_observation_mask`), `weather_key` (`int64` -> `dim_weather`), `veg_land_key` (`int64` -> `dim_vegetation_land`), `fire_event_key` (`string` -> `dim_fire_event`)
   - Measures & Attributes: `shard_id`, `year`, `month`, `acq_datetime_utc`, `local_solar_hour`, `diurnal_window`, `h3_index_res7`, `h3_index_res8`, `latitude`, `longitude`, `source_product`, `processing_tier`, `is_provisional`, `thermal_anomaly_type`, `confidence_pct`, `confidence_tier`, `bright_mir_k`, `bright_tir_k`, `scan_km`, `track_km`, `pixel_area_km2`, `est_scan_angle_deg`, `frp_raw_mw`, `frp_harmonized_mw`, `frp_density_mw_km2`, `above_modis_equiv_mdl` (`bool`), `clear_land_fraction`, `detection_opportunity_weight` (`1.0 / clip(clear_land_fraction, 0.10, 1.0)`), `ingestion_id`, `ingested_at_utc`.
2. **`fact_grid_daily_fire_state`** (partitioned by `shard_id, year, month`; 1 row per `(h3_cell_sk, date_key)`; hot TTL default `7d` active-fire rows only):
   - PK: `(h3_cell_sk, date_key)`
   - FKs (all non-null): `date_key`, `h3_cell_sk`, `dominant_obs_mask_key` (`int16` -> `dim_observation_mask.obs_mask_key`), `weather_key`, `veg_land_key`
   - Status & Measures: `shard_id`, `year`, `month`, `observation_status_code` (`OBSERVED_FIRE` | `NON_BURNABLE_WATER` | `OBSERVED_NO_FIRE` | `UNOBSERVED_NO_PASS` | `UNOBSERVED_CLOUD` | `UNOBSERVED_BOWTIE_GLINT`), `is_valid_zero_fire`, `is_censored_unobserved`, `is_sp_finalized`, `total_detections_raw`, `modis_detections`, `viirs_detections`, `valid_sensor_passes`, `clear_land_fraction`, `cloud_fraction`, `bowtie_glint_fraction`, `sum_frp_raw_mw`, `sum_frp_harmonized_mw`, `bias_corrected_frp_mw`, `pass_normalized_frp_mw`, `max_frp_density_mw_km2`, `mean_confidence_pct` (nullable).

### Dimensions (8 Tables)

| Table | Partitioning | PK | Schema Highlights |
|---|---|---|---|
| `dim_date` | Unpartitioned | `date_key` (`int32`) | `date_utc`, `year`, `month`, `day`, `day_of_year`, `week_of_year`, `quarter`, `is_weekend`, `fire_season_phase` |
| `dim_h3_cell` | `shard_id` | `h3_cell_sk` (`uint64`) | `h3_index`, `grid_resolution` (`6`), `h3_index_res5_parent`, `h3_index_res6_parent`, `centroid_lat`, `centroid_lon`, `cell_area_km2`, FK `merra2_cell_key` -> `dim_merra2_grid`, `biome_group`, `is_polar_ice`, `static_water_mask` (`HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA` omits parents, `cell_area_km2`, `merra2_cell_key`) |
| `dim_merra2_grid` | Unpartitioned | `merra2_cell_key` (`int64`) | `grid_lat`, `grid_lon`, `grid_resolution_deg` (`0.5x0.625`) |
| `dim_sensor` | Unpartitioned (SCD2) | `sensor_key` (`int16`) | `sensor_code`, `instrument`, `satellite`, `firms_sp_source`, `firms_nrt_source`, `nominal_nadir_res_m`, `nadir_pixel_area_km2`, `mir_band_name`, `tir_band_name`, `nominal_overpass_lst`, `orbital_drift_flag`, `valid_from_date`, `valid_to_date`, `is_current` |
| `dim_observation_mask` | Unpartitioned | `obs_mask_key` (`int16`) | `fire_mask_code` (`-1..9`), `mask_category`, `is_observable_land`, `is_fire_class`, `is_cloud`, `is_geometry_censored`, `is_water` |
| `dim_weather` | `shard_id, year, month` | `weather_key` (`int64`) | Cold-only; FKs `merra2_cell_key`, `date_key`; `t2m_c`, `rh2m_pct`, `ws10m_ms`, `wd10m_deg`, `prectotcorr_mm_day`, `gwettop_frac`, `gwetroot_frac`, `vpd_kpa`, `dryness_index_composite`, `processing_tier` |
| `dim_vegetation_land` | `shard_id, year` (SCD2) | `veg_land_key` (`int64`) | Cold-only; FK `h3_cell_sk`, `lc_source_year`, `lc_type1_igbp_code`, `lc_type1_label`, `fuel_group`, `ndvi_16d`, `evi_16d`, `percent_tree_cover`, `percent_non_tree_veg`, `elevation_m`, `slope_deg`, `aspect_deg`, `valid_from_date`, `valid_to_date`, `is_current` |
| `dim_fire_event` | `shard_id, year` | `fire_event_key` (`string`) | `year`, `month`, `start_datetime_utc`, `end_datetime_utc`, `centroid_h3_res7`, `duration_hours`, `detection_count`, `peak_frp_harmonized_mw`, `total_fre_gj_proxy`, `observed_by_modis`, `observed_by_viirs` (hot TTL default `90d`) |

### ML Feature Store & Forecasts (3 Tables)

- **`ml_grid_daily_features`** (partitioned by `shard_id, year, month`; cold-only):
  - Keys & Labels: `h3_cell_sk` (`uint64`), `date_key` (`int32`), `shard_id`, `year`, `month`, `has_fire_label`, `has_modis_equiv_fire_label`, `frp_harmonized_mw_label`, `is_sp_finalized`, `train_eligible`, `sample_weight` (`float32`).
  - Strictly Causal (`<= t - 1`) Weather: `vpd_kpa_lag1`, `vpd_kpa_mean_7d`, `vpd_kpa_max_14d`, `vpd_kpa_mean_30d`, `t2m_c_lag1`, `t2m_c_mean_7d`, `precip_sum_7d_mm`, `precip_sum_30d_mm`, `consec_dry_days` (`int16`), `gwettop_frac_lag1`, `gwettop_delta_7d`, `gwetroot_frac_lag1`, `wind_u_ms_lag1`, `wind_v_ms_lag1`, `ws10m_ms_max_3d`.
  - Spatial Ring, Shifted Vegetation/DEM & Solar: `neighbor_ring1_fire_cells_t1`, `neighbor_ring1_max_frp_t1`, `neighbor_ring2_fire_cells_t3`, `igbp_code`, `lc_source_year`, `fuel_group`, `ndvi_16d_shifted_lag`, `ndvi_biome_zscore`, `percent_tree_cover`, `elevation_m`, `slope_deg`, `aspect_sin`, `aspect_cos`, `doy_sin`, `doy_cos`, `abs_latitude`, `solar_declination_cos`, `valid_sensor_passes_t1`, `clear_land_fraction_t1`, `feature_spec_version`.
- **`ml_training_samples`** (partitioned by `shard_id, year`; cold-only):
  - All columns of `ml_grid_daily_features` plus `sampling_stratum` (`positive_fire` | `valid_zero_neg`), `sampling_prob` (`float32`), `is_positive_event` (`bool`), `population_base_rate` (`float32`).
- **`ml_hotspot_forecasts`** (partitioned by `shard_id`; hot TTL default `7d`, `fire_prob_calibrated >= 0.15`):
  - `h3_cell_sk` (`uint64`), `shard_id`, `forecast_issue_date` (`date32`), `target_date` (`date32`), `horizon_days` (`int8`), `fire_prob_calibrated` (`float32`), `expected_frp_mw` (`float32`), `risk_tier` (`string`), `model_version` (`string`), `processing_tier_input` (`string`).

## 5. SQLite WAL Control Ledger (`data/checkpoints/pyrosync_state.db`)

- `work_units`: Tracks `unit_key` (PK), `source_api`, `shard_id`, `partition_key`, `status` (`PENDING`, `IN_PROGRESS`, `COMPLETED`, `FAILED`), `external_job_id`, `payload_sha256`, `row_count`, `error_message`, `updated_at_utc`.
- `partition_watermarks`: Tracks `(sensor_family, shard_id)` (PK), `sp_finalized_watermark`, `nrt_watermark`, `last_availability_max_sp`, `updated_at_utc`.
- `partition_manifests`: Tracks `(layer, dataset_name, shard_id, year, month)` (PK), `partition_manifest_hash`, `row_count`, `is_sp_finalized`, `committed_at_utc`.
- `appeears_tasks`: Tracks `task_name` (PK), `task_id`, `shard_id`, `product_bundle`, `date_window`, `status`, `submitted_at_utc`, `updated_at_utc`.
- `tile_granules`: Tracks `(tile_id, product, obs_date)` (PK), `source_uri`, `status`, `payload_sha256`, `row_count`, `updated_at_utc`.
- `continental_appeears_tasks`: Tracks `(continent_code, year, product)` (PK), `task_id`, `status`, `submitted_at_utc`, `updated_at_utc`.
