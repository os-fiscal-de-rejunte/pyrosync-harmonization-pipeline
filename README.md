# PyroSync Harmonization Pipeline

Hexagonal, Polars-streaming Medallion lakehouse harmonizing active-fire, observation-mask, meteorology, and land-cover/fuel data across five NASA Earth observation APIs (**FIRMS**, **POWER**, **ORNL DAAC MODIS**, **Earthdata CMR + LP DAAC**, and **AppEEARS**) into an analytical Gold Star/Snowflake data mart.

## Core Capabilities

- **5-API Resilient Ingestion**: Weighted async `TokenBucketRateLimiter` + `tenacity` exponential jitter retries (`Retry-After` honoring on `429`/`503`), NASA Earthdata `301-308` cookie/Bearer isolation (`EarthdataRedirectAuth`), AppEEARS Bearer caching (`40h` proactive refresh) with SQLite pre-poll recovery, `ThreadPoolExecutor`-offloaded HDF5/NetCDF4/GeoTIFF/Sinusoidal decoders, and immutable `SHA-256` archival (`data/raw_blobs/`).
- **Zero-Pandas LazyFrame + Arrow Contracts**: Vectorized `polars.LazyFrame` streaming enforced against 19 explicit `pyarrow.Schema` contracts (`5` Bronze, `4` Silver, `10` Gold) with Pandera dead-letter quarantine routing (`data/quarantine/`) and crash-safe `.staging`/`.trash` atomic Parquet commits.
- **Cross-Sensor & Zero-Fire Harmonization**: Empirical power-law VIIRS-to-MODIS FRP calibration (`7.5 MW` MODIS-equivalent MDL flag), `polars-h3` Resolution 7/8 spatial indexing, MODIS/VIIRS QA & `FireMask` bitmask classification distinguishing genuine `OBSERVED_NO_FIRE` cells from `UNOBSERVED_CLOUD` / `UNOBSERVED_BOWTIE_GLINT` / `UNOBSERVED_NO_PASS`, and `O(N log N)` ECEF `cKDTree` rolling-halo ST-DBSCAN wildfire clustering (`dim_fire_event`).
- **SP-over-NRT Reconciliation**: Automated lag-buffered Science Quality (`SP`) superseding over Near Real-Time (`NRT`) at partition grain, sub-month backfill merging, zero-row false-alarm leaf cleanup, and SP ghost-event retirement.

## Installation

```bash
python -m venv .venv
# Activate .venv, then install editable with dev tooling:
pip install -e ".[dev]"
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
| `DATABASE_URL` | Optional (PostgreSQL / Neon sync) | PostgreSQL DSN mirroring Bronze/Silver/Gold Parquet to `bronze`/`silver`/`gold` schemas |
| `PYROSYNC_DATA_DIR` | Optional (default `./data`) | Root directory for Medallion Parquet, blobs, quarantine, and SQLite WAL |
| `PYROSYNC_CONFIG_DIR` | Optional (default `./configs`) | Directory containing `settings.yaml`, `regions.yaml`, `sensors.yaml`, `harmonization.yaml` |
| `PYROSYNC_LOG_LEVEL` | Optional (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | Structlog minimum log level |
| `PYROSYNC_LOG_FORMAT` | Optional (`console`, `json`) | Structlog output renderer |
| `PYROSYNC_MAX_HTTP_CONCURRENCY` | Optional (`1..32`, default `8`) | Bounded async HTTP concurrency limit |
| `PYROSYNC_DECODER_WORKERS` | Optional (`1..32`, default `4`) | `ThreadPoolExecutor` worker count for raster/swath decoding |
| `PYROSYNC_VIIRS_MASK_MODE` | Optional (`gridded_1km`, `swath_375m`) | VIIRS observation mask resolution mode |
| `PYROSYNC_FAIL_FAST` | Optional (`bool`, default `false`) | Abort immediately on first ingestion unit failure |

Offline stages (`clean`, `harmonize`, `inspect-watermarks`) do not require `FIRMS_MAP_KEY` or Earthdata credentials.

### YAML Manifests (`configs/`)

- `configs/regions.yaml`: Configured AOIs (`cerrado_matopiba`, `pantanal_basin`, `california_sierra`) with bounding boxes, closed EPSG:4326 polygons, H3 resolutions (`7` / `8`), timezones, and fire-season months.
- `configs/sensors.yaml`: Sensor metadata and SCD2 orbital drift epochs (`MODIS_TERRA`, `MODIS_AQUA`, `VIIRS_SNPP`, `VIIRS_NOAA20`, `VIIRS_NOAA21`).
- `configs/harmonization.yaml`: Lag buffers (`sp_safety_lag_days`, `nrt_safety_lag_hours`, `merra2_reanalysis_lag_days`), `spatial_strategy` (`st_dbscan` or `h3_grid`), `clear_land_threshold`, `min_ipw_clear_fraction`, `modis_equiv_mdl_mw`, ST-DBSCAN parameters, and FRP power-law coefficients.
- `configs/settings.yaml`: Non-secret runtime defaults.

## CLI Usage

```bash
# Run complete Bronze -> Silver -> Gold Medallion pipeline end-to-end
pyrosync run-all --start-date 2025-09-01 --end-date 2025-09-15 --region cerrado_matopiba

# Execute individual stages
pyrosync ingest --start-date 2025-09-01 --end-date 2025-09-15 --region cerrado_matopiba --source-api FIRMS --source-api POWER
pyrosync clean --start-date 2025-09-01 --end-date 2025-09-15 --region cerrado_matopiba
pyrosync harmonize --start-date 2025-09-01 --end-date 2025-09-15 --region cerrado_matopiba --spatial-strategy st_dbscan

# Reconcile newly finalized Science Quality (SP) partitions over prior NRT data
pyrosync reconcile-sp --region cerrado_matopiba --lookback-days 120

# Inspect persisted SP/NRT watermarks in SQLite WAL
pyrosync inspect-watermarks --region cerrado_matopiba

# Push already-materialized local Parquet layers into Neon/PostgreSQL (requires DATABASE_URL)
pyrosync sync-db --layer all
```

## Documentation

- [Hexagonal Architecture Overview](docs/architecture/hexagonal_overview.md)
- [Medallion Data Flow & Atomic Persistence](docs/architecture/medallion_data_flow.md)
- [Data Dictionary (19 Datasets + SQLite WAL)](docs/data_dictionary.md)
- [ADR-001: H3 Spatial Indexing & Rolling-Halo ST-DBSCAN](docs/adr/001-h3-resolution-and-st-dbscan.md)
- [ADR-002: SP-over-NRT Partition Reconciliation & Ghost Retirement](docs/adr/002-sp-nrt-partition-replacement.md)

## Development & Verification

```bash
ruff check .
ruff format --check .
mypy src tests
pytest -v
```
