# PyroSync Medallion Data Flow & Atomic Persistence

PyroSync organizes every NASA dataset across a three-tier **Medallion Lakehouse (Bronze -> Silver -> Gold)** plus a dead-letter **Quarantine** sink, backed exclusively by ZSTD Parquet (`polars.LazyFrame` streaming + explicit `pyarrow.Schema`) and an ACID SQLite WAL state ledger.

## 1. End-to-End Medallion DAG

```mermaid
flowchart TD
    APIS["NASA and Planetary APIs - FIRMS, POWER Zarr, ORNL, CMR, MPC STAC, AppEEARS"] --> RAW["data/raw_blobs/ - Immutable SHA-256 Archive"]
    APIS --> BRONZE["Cold Store Parquet data/bronze/ or S3 - 6 Datasets and 9 Audit Columns"]
    STATE["data/checkpoints/pyrosync_state.db - 6-Table SQLite WAL Ledger"] --> BRONZE
    BRONZE --> SILVER["data/silver/ - 4 Standardized and QA-Validated Datasets"]
    BRONZE -. Validation or Drift Failures .-> QUAR["data/quarantine/ - Dead-Letter Parquet Sink"]
    SILVER --> DIMS["data/gold/ - 8 Conformed Dimensions and Sentinel Partitions"]
    SILVER --> FACTS["data/gold/ - fact_fire_detections and fact_grid_daily_fire_state"]
    DIMS --> FACTS
    FACTS --> ML["data/gold/ - ml_grid_daily_features and ml_training_samples"]
    FACTS -. Hot Window TTL Mirror .-> NEON["PostgreSQL or Neon Hot Schema - 8 Bounded Gold Tables"]
    FACTS -. SP Finalization Backfill .-> RECON["SpBackfillReconcilerUseCase - Ghost Retirement and Watermark Advance"]
    RECON --> BRONZE
```

## 2. Layer-by-Layer Execution Semantics

1. **Bronze Ingestion (`BronzeIngestionUseCase`)**:
   - `WatermarkService` queries FIRMS `data_availability` and sets `sp_cutoff_date = max_sp_date - sp_safety_lag_days` (default `2`).
   - `PartitionPlanner` (single/preset shards) and `GlobalShardPlanner` (`--global` fan-out across H3 Res-1 land shards via `GLOBAL_LON_BANDS`, continental AppEEARS bundles, and Sinusoidal tile reuse tracked in `tile_granules`) split windows into confirmed `SP` (`<= sp_cutoff`) and provisional `NRT` (`> sp_cutoff`), respect `merra2_reanalysis_lag_days` (`3`), and skip finalized SP partitions unless `force_reingest_sp=True`.
   - When an existing month partition receives a sub-month window slice (for example, SP backfill inside `shard_id=.../year=2025/month=9`), `BronzeIngestionUseCase` selectively retires ONLY overlapping records matching the unit's `(obs_date window, product, optional band bbox)` predicate and merges with surviving partition rows before atomic staging replacement.
   - Raw HTTP payloads are checksummed (`SHA-256`) and written atomically via `.part -> os.replace()` in `RawBlobStore`.
2. **Silver Cleaning & Quarantine (`SilverCleaningUseCase`)**:
   - Scans Bronze lazily per `(shard_id, year, month)` (or `(shard_id, year)` + DEM baseline `year=2000` for `silver_land_context`), reads compact masks (`bronze_compact_mask_cells`) or legacy pixel masks uniformly via `SilverMasksTransformer`, executes vectorized Polars expressions + Pandera rules (`SILVER_*_RULES`), routes failing records to `QuarantineSink` (`data/quarantine/dataset=<ds>/run_id=<id>/`), and commits valid rows atomically.
   - Builds non-overlapping contiguous SCD Type 2 `[valid_from_date, valid_to_date)` terrain/land-cover/NDVI intervals in `SilverLandTransformer` strictly after quarantine filtering so rejected epochs never create SCD2 interval gaps.
3. **Gold Star/Snowflake Mart & Causal ML Store (`GoldDimensionBuilderUseCase`, `GoldHarmonizationUseCase`, `GoldMLFeatureUseCase`)**:
   - **Single-Copy Sentinel Isolation**: `seed_conformed_dimensions()` writes global dimensions (`dim_date`, `dim_observation_mask`, `dim_sensor`, `dim_merra2_grid` via two-stage streaming + `+180 -> -180` wrap) once and isolates partitioned `-1` / `"-1"` / `0` sentinel rows inside canonical `shard_id="__sentinel__"` partitions (`dim_h3_cell`, `dim_weather`, `dim_vegetation_land`, `dim_fire_event`).
   - **SP-over-NRT & Depth-1 Halo Clustering**: `WatermarkSupersedingStrategy` enforces SP exclusivity up to `sp_finalized_watermark` and resolves intra-window overlaps (`SP > NRT`, confidence, ingestion timestamp). `STDBSCANEventStrategy` clusters across both temporal `[month_start - halo_hours, month_end]` and depth-1 neighboring H3 shards (`shard_halo_ids`), attributes primary ownership via `_origin_shard`, inherits `_prior_key` across boundaries, recomputes full-lifetime metrics in `dim_fire_event`, and retires 0-detection SP ghost events atomically.
   - **Causal ML Features & Stratified Training (`GoldMLFeatureUseCase`)**: Step 6 builds strictly causal (`<= t - 1`) weather lags/rolling/180-day dry-streak, shifted `16d` vegetation/DEM, cyclic solar, and sparse depth-1/depth-2 ring features into `ml_grid_daily_features`, guarded by `sp_leakage_guard` (`is_sp_finalized` eligibility), plus `ml_training_samples`. Step 7 prunes expired rows from Neon/PostgreSQL hot windows (`prune_expired_hot_windows`).
4. **Atomic Cold & Hot Persistence (`AtomicPartitionedParquetRepository`, `ObjectStorageParquetRepository`, `SelectiveHotGoldMirrorRepository`)**:
   - Cold tier commits either locally via ZSTD (`level=3`) Parquet `.staging -> .trash` promotion (`target_partitions` leaf unlink on 0 rows) or to S3/R2 write-once object storage (`_manifest.json` pointers).
   - When `DATABASE_URL` is configured, `SelectiveHotGoldMirrorRepository` wraps only `gold_repo`, keeping Bronze, Silver, `dim_merra2_grid`, `dim_weather`, `dim_vegetation_land`, `ml_grid_daily_features`, and `ml_training_samples` cold while streaming bounded hot windows (`HOT_MEDALLION_DATASET_SPECS`) to PostgreSQL via CSV `COPY`.
