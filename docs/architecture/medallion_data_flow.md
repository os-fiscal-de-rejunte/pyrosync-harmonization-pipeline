# PyroSync Medallion Data Flow & Atomic Persistence

PyroSync organizes every NASA dataset across a three-tier **Medallion Lakehouse (Bronze -> Silver -> Gold)** plus a dead-letter **Quarantine** sink, backed exclusively by ZSTD Parquet (`polars.LazyFrame` streaming + explicit `pyarrow.Schema`) and an ACID SQLite WAL state ledger.

## 1. End-to-End Medallion DAG

```mermaid
flowchart TD
    APIS["5 NASA APIs - FIRMS, POWER, ORNL, CMR/LP DAAC, AppEEARS"] --> RAW["data/raw_blobs/ - Immutable SHA-256 Archive"]
    APIS --> BRONZE["data/bronze/ - 5 Lossless Datasets and 9 Audit Columns"]
    STATE["data/checkpoints/pyrosync_state.db - SQLite WAL Ledger"] --> BRONZE
    BRONZE --> SILVER["data/silver/ - 4 Standardized and QA-Validated Datasets"]
    BRONZE -. Validation or Drift Failures .-> QUAR["data/quarantine/ - Dead-Letter Parquet Sink"]
    SILVER --> DIMS["data/gold/ - 8 Conformed Dimensions and Sentinel Partitions"]
    SILVER --> FACTS["data/gold/ - fact_fire_detections and fact_grid_daily_fire_state"]
    DIMS --> FACTS
    FACTS -. SP Finalization Backfill .-> RECON["SpBackfillReconcilerUseCase - Ghost Retirement and Watermark Advance"]
    RECON --> BRONZE
```

## 2. Layer-by-Layer Execution Semantics

1. **Bronze Ingestion (`BronzeIngestionUseCase`)**:
   - `WatermarkService` queries FIRMS `data_availability` and sets `sp_cutoff_date = max_sp_date - sp_safety_lag_days` (default `2`).
   - `PartitionPlanner` splits windows into confirmed `SP` (`<= sp_cutoff`) and provisional `NRT` (`> sp_cutoff`), respects `merra2_reanalysis_lag_days` (`3`), decomposes spatial tiles, and skips finalized SP partitions (`is_partition_finalized == True`) unless `force_reingest_sp=True`.
   - When an existing month partition receives a sub-month window slice (for example, SP backfill across `2025-09-11..12` inside `year=2025/month=9`), `BronzeIngestionUseCase` selectively retires ONLY overlapping records matching the unit's `(obs_date window, product)` predicate and merges with surviving partition rows before atomic staging replacement.
   - Raw HTTP payloads are checksummed (`SHA-256`) and written atomically via `.part -> os.replace()` in `RawBlobStore`.
2. **Silver Cleaning & Quarantine (`SilverCleaningUseCase`)**:
   - Scans Bronze lazily per `(region_id, year, month)` (or `(region_id, year)` + NASADEM `year=2000` for `silver_land_context`), executes vectorized Polars expressions + Pandera rules (`SILVER_*_RULES`), routes failing records to `QuarantineSink` (`data/quarantine/dataset=<ds>/run_id=<id>/`), and commits valid rows atomically.
   - Builds non-overlapping contiguous SCD Type 2 `[valid_from_date, valid_to_date)` terrain/land-cover/NDVI intervals in `SilverLandTransformer` strictly after quarantine filtering so rejected epochs never create SCD2 interval gaps.
3. **Gold Star/Snowflake Mart (`GoldDimensionBuilderUseCase` & `GoldHarmonizationUseCase`)**:
   - **Single-Copy Sentinel Isolation**: `seed_conformed_dimensions()` writes global dimensions (`dim_date`, `dim_observation_mask`, `dim_sensor`, `dim_merra2_grid`) once and isolates partitioned `-1` / `"-1"` / `0` sentinel rows inside canonical `region_id="__sentinel__"` partitions (`dim_h3_cell`, `dim_weather`, `dim_vegetation_land`, `dim_fire_event`).
   - **SP-over-NRT & Rolling-Halo Clustering**: `WatermarkSupersedingStrategy` enforces SP exclusivity up to `sp_finalized_watermark` and resolves intra-window overlaps (`SP > NRT`, confidence, ingestion timestamp). `STDBSCANEventStrategy` clusters a `[month_start - halo_hours, month_end]` halo window, inherits `_prior_key` across month boundaries, recomputes full-lifetime metrics across surviving partitions in `dim_fire_event`, and retires 0-detection SP ghost events atomically.
4. **Atomic Staging/Promotion Persistence (`AtomicPartitionedParquetRepository`)**:
   - Stages ZSTD (`level=3`) Parquet files into `.staging/<run_id>_<token>/`, validates Arrow schemas and row-group `null_count == 0` for non-nullable columns via `pyarrow.parquet.ParquetFile`, promotes leaf directories atomically using `.trash/` rollback, and cleans zero-row retired leaves via `target_partitions`.
