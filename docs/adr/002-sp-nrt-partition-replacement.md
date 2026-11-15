# ADR-002: Partition-Level SP-over-NRT Reconciliation & Ghost Retirement

- **Status:** Accepted
- **Scope:** `WatermarkService`, `WatermarkSupersedingStrategy`, `SpBackfillReconcilerUseCase`, `BronzeIngestionUseCase`, `GoldHarmonizationUseCase`, `AtomicPartitionedParquetRepository`

## Context

NASA FIRMS publishes Near Real-Time (**NRT**) active fire hotspots within ~3 hours of overpass using 14 CSV columns (`bright_ti4`/`brightness`, without `type`), and subsequently releases Science Quality (**SP**) reprocessed collections months or days later with 15 CSV columns (`type`), refined geolocation centroids shifted by tens of meters, and dropped NRT false alarms.

Row-level spatial-key deduplication fails under SP backfill:
- Shifted SP coordinates generate a different `detection_nk`, leaving both the stale NRT detection and revised SP detection alive (double-counting FRP).
- When SP reprocessing rejects all NRT detections on a false-alarm day (0 surviving SP rows), a naive `replace_if_nonempty` write skips empty frames and leaves stale NRT hotspots and `dim_fire_event` clusters orphaned in Gold ("ghost events").

## Decision

1. **Lag-Buffered Watermark Boundary (`sp_safety_lag_days: 2`)**:
   - `WatermarkService.resolve_sp_cutoffs()` queries FIRMS `GET /api/data_availability/csv/{MAP_KEY}/all` per product and computes `sp_cutoff_date(family) = min(max_sp_date) - sp_safety_lag_days` (`2` days default, conservative buffer against partial-day SP publication).
   - `SqliteCheckpointStore` persists `sp_finalized_watermark` and `nrt_watermark` monotonically per `(sensor_family, shard_id)`.
2. **Partition-Grain SP Exclusivity (`WatermarkSupersedingStrategy`)**:
   - For `(sensor_family, acq_date)` on or before `sp_confirmed_cutoffs[sensor_family]`, ONLY `processing_tier == "SP"` rows survive; all `NRT` rows in confirmed dates are excluded.
   - Above `sp_confirmed_cutoffs`, confirmed `SP` partitions take precedence whenever `SP` records exist on `(sensor_family, acq_date)`, falling back to `NRT` otherwise and breaking intra-tier collisions deterministically by `(tier_rank ASC, confidence_pct DESC, ingested_at_utc DESC)`.
3. **Sub-Month Selective Replacement & Explicit 0-Row Leaf/Ghost Retirement**:
   - When `SpBackfillReconcilerUseCase` ingests an incremental SP backfill slice `(prev_sp + 1 .. new_sp_cutoff)`, `BronzeIngestionUseCase` selectively replaces only overlapping `(obs_date, source_product, optional longitude band bbox)` rows within the target `(shard_id, year, month)` Parquet partition, preserving earlier finalized days and trailing NRT days in the same month without wiping meridian-straddling neighbor bands.
   - `AtomicPartitionedParquetRepository.write_partitioned_atomic(..., replace_partitions=True, target_partitions=...)` (and `ObjectStorageParquetRepository`) unlinks stale target leaf directories whenever recomputation yields 0 rows for an explicitly targeted `(shard_id, year, month)` or `(shard_id, year)` partition.
   - `GoldHarmonizationUseCase._reconcile_dim_fire_event()` scans surviving `fact_fire_detections` across all partitions of `shard_id`, recomputes `dim_fire_event` from ground truth, and replaces all `prior_event_years | touched_event_years | new_event_years`, cleanly retiring any NRT-only cluster whose detections vanished under SP backfill.
   - Downstream `ml_grid_daily_features` tags `is_sp_finalized` (`sp_leakage_guard`) so supervised training (`train_eligible`) never mixes provisional NRT hotspots when `sp_train_only=true`.

## Consequences

- Downstream Star/Snowflake queries never double-count NRT + SP detections for the same overpass.
- Zero-row SP false-alarm days transition cleanly from `OBSERVED_FIRE` back to `OBSERVED_NO_FIRE` (or unobserved mask state) in `fact_grid_daily_fire_state` with zero orphan `dim_fire_event` records.
- `SpBackfillReconcilerUseCase` advances SQLite `sp_finalized_watermark` only after Bronze, Silver, and Gold steps succeed with `errors == ()`.
