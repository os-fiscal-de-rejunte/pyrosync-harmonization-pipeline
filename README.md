# PyroSync Harmonization Pipeline

Hexagonal, Polars-streaming planetary Medallion lakehouse harmonizing active-fire, observation-mask, meteorology, and land-cover/fuel data across NASA & planetary Earth observation sources (**FIRMS**, **POWER / Zarr**, **ORNL DAAC MODIS**, **Earthdata CMR + LP DAAC**, **AppEEARS**, **Microsoft Planetary Computer STAC/COG**, and **Copernicus DEM**) into an analytical Gold Star/Snowflake & ML Feature Store data mart.

## Core Capabilities

- **5-API & Planetary Global Ingestion**: Weighted async `TokenBucketRateLimiter` + `tenacity` exponential jitter retries (`Retry-After` honoring on `429`/`503`), NASA Earthdata `301-308` cookie/Bearer isolation (`EarthdataRedirectAuth`), AppEEARS Bearer caching (`40h` proactive refresh) with SQLite WAL recovery, `ThreadPoolExecutor`-offloaded HDF5/NetCDF4/GeoTIFF/HDF4/Sinusoidal decoders (`ModisMaskDecoder`, `SinusoidalH3LutStore`), tile-once global extractors (`FirmsGlobalExtractor`, `CmrGlobalMaskExtractor`, `PowerS3ZarrExtractor`, `GesdiscMerra2Extractor`, `GlobalLandStacExtractor`, `CopernicusDemS3Extractor`, `CmrMod44bExtractor`), and immutable `SHA-256` archival (`data/raw_blobs/`).
- **Zero-Pandas LazyFrame + 23 Arrow Contracts**: Vectorized `polars.LazyFrame` streaming enforced against 23 explicit `pyarrow.Schema` contracts (`6` Bronze, `4` Silver, `13` Gold including `3` ML tables) with Pandera dead-letter quarantine routing (`data/quarantine/`), atomic `.staging`/`.trash` Parquet commits (`AtomicPartitionedParquetRepository`), optional S3/R2 cold storage (`ObjectStorageParquetRepository`), and bounded hot-tier PostgreSQL/Neon mirroring (`SelectiveHotGoldMirrorRepository` + `BoundedHotTierSyncPolicy`).
- **Planetary H3 Sharding, Cross-Sensor Calibration & ML Feature Store**: Uber H3 Resolution-1 land sharding (`shard_id`) across global latitudes (`-60.0..85.0`) backed by an H3 Resolution-6 canonical analytical grid (`dim_h3_cell`), Res-7/8 sub-kilometer detection precision (`fact_fire_detections`), empirical power-law VIIRS-to-MODIS FRP calibration (`7.5 MW` MODIS-equivalent MDL flag), MODIS/VIIRS bitmask classification (`OBSERVED_NO_FIRE` vs `UNOBSERVED_CLOUD` / `UNOBSERVED_BOWTIE_GLINT` / `UNOBSERVED_NO_PASS`), depth-1 neighbor-halo `O(N log N)` ECEF `cKDTree` ST-DBSCAN wildfire clustering (`dim_fire_event`), causal Gold ML features (`ml_grid_daily_features`), and stratified SP training samples (`ml_training_samples`).
- **SP-over-NRT Reconciliation & Hot TTL Pruning**: Automated lag-buffered Science Quality (`SP`) superseding over Near Real-Time (`NRT`) at `(shard_id, year, month)` grain, sub-month backfill merging, zero-row false-alarm leaf/ghost retirement, and automatic PostgreSQL hot-window TTL expiration pruning (`prune_expired_hot_windows`).

## Installation

```bash
python -m venv .venv
# Activate .venv, then install editable with dev tooling:
pip install -e ".[dev]"

# Optional planetary global-extractor & S3 dependencies (xarray, zarr, fsspec, s3fs, boto3, pystac-client, planetary-computer, duckdb):
pip install -e ".[planetary]"

# Optional HDF4 decoder dependency (pyhdf) for cmr_hdf4 MOD44B workflows:
pip install -e ".[hdf4]"
```

Verify the installed CLI entrypoint:

```bash
pyrosync --help
```

## Configuration

PyroSync follows deterministic configuration priority:
`init_kwargs > Environment Variables > .env > configs/settings.yaml > Schema Defaults`

### Environment Variables

| Variable | Required For | Description |
|---|---|---|
| `FIRMS_MAP_KEY` | `ingest`, `reconcile-sp`, `run-all` (when `FIRMS` enabled) | NASA FIRMS API `MAP_KEY` |
| `EARTHDATA_TOKEN` | `CMR_LPDAAC` protected downloads | NASA Earthdata Login Bearer token |
| `EARTHDATA_USERNAME` | `APPEEARS` / Earthdata Basic fallback | NASA Earthdata username |
| `EARTHDATA_PASSWORD` | `APPEEARS` / Earthdata Basic fallback | NASA Earthdata password |
| `DATABASE_URL` | Optional (PostgreSQL / Neon hot-tier sync) | PostgreSQL DSN for bounded Gold hot-tier mirroring (plus cold sync when `--force-cold-sync` is passed) |
| `PYROSYNC_DATA_DIR` | Optional (default `./data`) | Root directory for Medallion Parquet, blobs, quarantine, reference LUTs, and SQLite WAL |
| `PYROSYNC_CONFIG_DIR` | Optional (default `./configs`) | Directory containing `settings.yaml`, `shards.yaml`, `sensors.yaml`, `harmonization.yaml` |
| `PYROSYNC_LOG_LEVEL` | Optional (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | Structlog minimum log level |
| `PYROSYNC_LOG_FORMAT` | Optional (`console`, `json`) | Structlog output renderer |
| `PYROSYNC_MAX_HTTP_CONCURRENCY` | Optional (`1..32`, default `8`) | Bounded async HTTP concurrency limit |
| `PYROSYNC_DECODER_WORKERS` | Optional (`1..32`, default `4`) | `ThreadPoolExecutor` worker count for raster/swath decoding |
| `PYROSYNC_VIIRS_MASK_MODE` | Optional (`gridded_1km`, `swath_375m`) | VIIRS observation mask resolution mode |
| `PYROSYNC_FAIL_FAST` | Optional (`bool`, default `false`) | Abort immediately on first ingestion unit failure |
| `PYROSYNC_COLD_BACKEND` | Optional (`local` or `s3`, default `local`) | Cold Parquet repository backend |
| `PYROSYNC_COLD_STORE_URI` | Required when `PYROSYNC_COLD_BACKEND=s3` | S3 / Cloudflare R2 URI (`s3://bucket/prefix`) |
| `PYROSYNC_S3_ENDPOINT_URL` | Optional | Custom S3-compatible endpoint (e.g. Cloudflare R2 / MinIO) |
| `PYROSYNC_AWS_REGION` | Optional (default `us-east-1`) | AWS region for cold-store S3 client |
| `PYROSYNC_MASK_SOURCE` | Optional (default `mpc_stac`) | Mask ingestion backend (`mpc_stac`, `cmr_global`, `legacy`) |
| `PYROSYNC_WEATHER_SOURCE` | Optional (default `power_s3_zarr`) | Weather ingestion backend (`power_s3_zarr`, `gesdisc_merra2`, `legacy`) |
| `PYROSYNC_LAND_SOURCE` | Optional (default `mpc_cog`) | Land cover / VI / DEM backend (`mpc_cog`, `legacy`) |
| `PYROSYNC_MOD44B_SOURCE` | Optional (default `appeears_annual`) | MOD44B tree cover backend (`appeears_annual`, `cmr_hdf4`, `legacy`) |
| `PYROSYNC_HOT_WINDOW_DETECTIONS_DAYS` | Optional (default `30`) | Retention window (days) for `fact_fire_detections` in Neon/Postgres |
| `PYROSYNC_HOT_WINDOW_EVENTS_DAYS` | Optional (default `90`) | Retention window (days) for `dim_fire_event` in Neon/Postgres |
| `PYROSYNC_HOT_WINDOW_GRID_ALERTS_DAYS` | Optional (default `7`) | Retention window (days) for active-fire `fact_grid_daily_fire_state` rows in Neon/Postgres |
| `PYROSYNC_HOT_WINDOW_FORECASTS_DAYS` | Optional (default `7`) | Retention window (days) for `ml_hotspot_forecasts` in Neon/Postgres |
| `PYROSYNC_HOT_FORECAST_MIN_PROB` | Optional (default `0.15`) | Minimum calibrated fire probability mirrored to hot `ml_hotspot_forecasts` |

Offline stages (`seed-shards`, `clean`, `harmonize`, `build-ml-features`, `build-training-set`, `inspect-watermarks`) do not require `FIRMS_MAP_KEY` or Earthdata credentials.

### YAML Manifests (`configs/`)

- `configs/shards.yaml`: Planetary H3 Resolution-1 land sharding (`shard_resolution: 1`, `grid_resolution: 6`, `detection_h3_resolution: 7`, `sub_h3_resolution: 8`, `exclude_antarctica: true`, `min_lat: -60.0`, `max_lat: 85.0`, `coastal_ring_buffer: 1`, `lut_dir: data/reference/sinusoidal_h3_lut`) plus named `aoi_presets` (`cerrado_matopiba`, `pantanal_basin`, `california_sierra`) with bounding boxes and closed EPSG:4326 polygons.
- `configs/sensors.yaml`: Sensor metadata and SCD2 orbital drift epochs (`MODIS_TERRA`, `MODIS_AQUA`, `VIIRS_SNPP`, `VIIRS_NOAA20`, `VIIRS_NOAA21`).
- `configs/harmonization.yaml`: Lag buffers (`sp_safety_lag_days`, `nrt_safety_lag_hours`, `merra2_reanalysis_lag_days`), `spatial_strategy` (`st_dbscan` or `h3_grid`), `grid_resolution: 6`, `clear_land_threshold`, `min_ipw_clear_fraction`, `modis_equiv_mdl_mw`, ST-DBSCAN parameters, FRP power-law coefficients, `ml_features`, and `storage_tiering` defaults.
- `configs/settings.yaml`: Non-secret runtime defaults.

## CLI Usage

```bash
# Seed global H3 Resolution-6 land grid shards & MERRA-2 static dimensions
pyrosync seed-shards

# Run complete 7-step Bronze -> Silver -> Gold -> ML Features -> Hot TTL prune pipeline for an AOI preset
pyrosync run-all --start-date 2025-09-01 --end-date 2025-09-15 --aoi-preset cerrado_matopiba

# Or execute global planetary fan-out across all land shards (mutually exclusive with --shard / --aoi-preset)
pyrosync run-all --start-date 2025-09-01 --end-date 2025-09-15 --global

# Execute individual stages (targeted by --aoi-preset, explicit H3 Res-1 --shard, or --global)
pyrosync ingest --start-date 2025-09-01 --end-date 2025-09-15 --aoi-preset cerrado_matopiba --source-api FIRMS --source-api POWER
pyrosync clean --start-date 2025-09-01 --end-date 2025-09-15 --aoi-preset cerrado_matopiba
pyrosync harmonize --start-date 2025-09-01 --end-date 2025-09-15 --aoi-preset cerrado_matopiba --spatial-strategy st_dbscan
pyrosync build-ml-features --start-date 2025-09-01 --end-date 2025-09-30 --aoi-preset cerrado_matopiba
pyrosync build-training-set --year 2025 --aoi-preset cerrado_matopiba

# Reconcile newly finalized Science Quality (SP) partitions over prior NRT data & prune hot TTL
pyrosync reconcile-sp --aoi-preset cerrado_matopiba --lookback-days 120

# Inspect persisted SP/NRT watermarks in SQLite WAL
pyrosync inspect-watermarks --aoi-preset cerrado_matopiba

# Sync bounded Gold hot tables to Neon/PostgreSQL (default: --layer gold; Bronze/Silver require --force-cold-sync)
pyrosync sync-db --layer gold --hot-window-days 30 --prune-expired
```

## Documentation

- [Hexagonal Architecture Overview](docs/architecture/hexagonal_overview.md)
- [Medallion Data Flow & Atomic Persistence](docs/architecture/medallion_data_flow.md)
- [Data Dictionary (23 Datasets + SQLite WAL)](docs/data_dictionary.md)
- [ADR-001: H3 Spatial Indexing & Rolling-Halo ST-DBSCAN](docs/adr/001-h3-resolution-and-st-dbscan.md)
- [ADR-002: SP-over-NRT Partition Reconciliation & Ghost Retirement](docs/adr/002-sp-nrt-partition-replacement.md)

## Development & Verification

```bash
ruff check .
ruff format --check .
mypy src tests
pytest -v
```
