# PyroSync Hexagonal Architecture Overview

PyroSync follows a strict **Hexagonal Architecture (Ports & Adapters)** separated across four layers under `src/pyrosync/`, enforcing clean dependency inversion so core scientific rules, schema contracts, and Polars LazyFrame policies carry zero infrastructure or HTTP coupling.

## 1. Layer Boundaries & Dependency Rule

```mermaid
flowchart LR
    CLI["cli/main.py - Typer and Rich Entrypoint"] --> ROOT["infrastructure/config/container.py - PyroSyncContainer Composition Root"]
    ROOT --> APP["application/ - Coordination, Use Cases, and DTOs"]
    ROOT --> INFRA["infrastructure/ - Auth, HTTP, Extractors, Decoders, Persistence, Harmonization"]
    APP --> DOM["domain/ - Models, Policies, Contracts, Ports, Exceptions"]
    INFRA --> DOM
```

- **`domain/` (`src/pyrosync/domain/`)**: Pure domain kernel with zero outbound imports from `application`, `infrastructure`, or `cli`. Contains:
  - **`models/`**: Immutable entities (`RegionSpec`, `SensorSpec`, `SensorEpoch`, `GranuleRef`, `PartitionWatermark`), value objects (`BoundingBox`, `DateWindow`, `SpatialTile`, `PartitionScope`, `IngestionAudit`), and canonical `StrEnum`/`IntEnum` definitions (`SourceAPI`, `ProcessingTier`, `SensorFamily`, `ObservationStatus`, `DiurnalWindow`, `FireMaskCode`, `WorkUnitStatus`).
  - **`contracts/`**: Authoritative PyArrow contracts (`arrow_schemas.py`: `DATASET_SCHEMAS` across all 19 Medallion datasets), Pandera + expression rules (`silver_contracts.py`, `validation.py`), and Star/Snowflake PK/FK sentinel definitions (`gold_contracts.py`).
  - **`policies/`**: Pure Polars vectorized transformations and scientific rules (`frp_calibration.py`, `observation_mask.py`, `orbital_drift.py`, `pixel_geometry.py`, `qa_bitmask.py`, `sp_nrt_reconciliation.py`, `spatial_poly.py`).
  - **`ports/`**: Segregated abstract base classes (`AuthProviderPort`, `RateLimiterPort`, `SpatialTileResolverPort`, `RasterSwathDecoderPort`, `DataExtractorPort`, `DataAvailabilityPort`, `SilverTransformerPort`, `SpatialGridStrategyPort`, `FireEventClusteringStrategyPort`, `TemporalReconciliationStrategy`, `FrpCalibrationStrategy`, `GoldMartBuilderPort`, `PartitionedParquetRepositoryPort`, `QuarantineSinkPort`, `RawBlobStorePort`, `CheckpointStorePort`, `TelemetryLoggerPort`, `MetricsCollectorPort`).
- **`application/` (`src/pyrosync/application/`)**: Orchestration layer communicating exclusively with `domain` abstractions and `application/dto/` (`IngestRequest`, `CleanRequest`, `HarmonizeRequest`, `ReconcileSPRequest`, `RunPipelineRequest`, `ExecutionPlan`, `PartitionWorkUnit`, `LayerExecutionSummary`, `PipelineRunReport`). Verified AST-isolated from `pyrosync.infrastructure`.
  - **`coordination/`**: `PartitionPlanner`, `WatermarkService`, `AsyncDispatcher`, `PipelineRunner`.
  - **`use_cases/`**: `BronzeIngestionUseCase`, `SilverCleaningUseCase`, `GoldDimensionBuilderUseCase`, `GoldHarmonizationUseCase`, `SpBackfillReconcilerUseCase`.
- **`infrastructure/` (`src/pyrosync/infrastructure/`)**: Concrete adapters and the composition root:
  - **`config/`**: `PyroSyncSettings` (`init_kwargs > ENV > .env > settings.yaml > defaults`), Pydantic YAML loaders (`regions.yaml`, `sensors.yaml`, `harmonization.yaml`), and `PyroSyncContainer` (`build_container`).
  - **`auth/` & `http/`**: `EarthdataRedirectAuth`, `AppeearsAuthProvider`, `TokenBucketRateLimiter`, `ResilientHttpClient`.
  - **`extractors/` & `decoders/`**: `ExtractorFactory` + 5 NASA API extractors (`FirmsExtractor`, `PowerExtractor`, `OrnlModisExtractor`, `CmrLpDaacExtractor`, `AppeearsExtractor`) and offloaded CPU decoders (`OrnlGridDecoder`, `Hdf5ViirsDecoder`, `GeoTiffAppeearsDecoder`, `decode_power_regional_geojson`, `SinusoidalTileResolver`).
  - **`transformers/`**: `SilverFirmsTransformer`, `SilverMasksTransformer`, `SilverWeatherTransformer`, `SilverLandTransformer`.
  - **`harmonization/`**: Strategy implementations (`H3HexGridStrategy`, `STDBSCANEventStrategy`, `UnclusteredEventStrategy`, `WatermarkSupersedingStrategy`, `EmpiricalPowerLawFrpStrategy`).
  - **`persistence/` & `telemetry/`**: `AtomicPartitionedParquetRepository`, `QuarantineSink`, `RawBlobStore`, `SqliteCheckpointStore`, `StructlogTelemetryLogger`, `InMemoryMetricsCollector`.
- **`cli/` (`src/pyrosync/cli/main.py`)**: Annotated Typer + Rich CLI (`pyrosync`) delegating exclusively through `build_container(...)` with guaranteed `await container.aclose()` resource teardown.

## 2. 5-API Resilience Matrix

| NASA API | Adapter & Tiling | Rate Limiter | Concurrency & Retry Policy |
|---|---|---|---|
| **FIRMS** | `FirmsExtractor` (`<= 5` days/call + `data_availability`) | `capacity=5000`, `refill=7.5 tokens/s`, weighted `cost=day_range` | `Semaphore(min(8, max_http_concurrency))`, 6 tenacity attempts, `Retry-After` on 429/503 |
| **POWER Daily** | `PowerExtractor` (2.0-4.5 deg clamped tiles + `/point` fallback, 3-day MERRA-2 lag) | `capacity=20`, `refill=3.0 tokens/s` (halves on 429/503) | `Semaphore(min(4, max_http_concurrency))`, 6 attempts (`3s..120s` exp backoff + jitter) |
| **ORNL DAAC MODIS** | `OrnlModisExtractor` (`pyproj.Geod` <=170 km tiles, 10-date `A{YYYY}{DDD}` batches) | `capacity=8`, `refill=2.0 tokens/s` | `Semaphore(min(4, max_http_concurrency))`, `ThreadPoolExecutor` array decode |
| **Earthdata CMR + LP DAAC** | `CmrLpDaacExtractor` (`CMR-Search-After`, `EarthdataRedirectAuth` 301-308 cookie/Bearer isolation) | Search `capacity=10, 5.0/s`; Download `capacity=8, 4.0/s` | `Semaphore(min(4, max_http_concurrency))`, atomic `.part` stream + SHA-256 + `ThreadPoolExecutor` HDF5/NC4 |
| **AppEEARS** | `AppeearsExtractor` (`POST /login` 40h proactive refresh, pre-poll SQLite `appeears_tasks`) | `capacity=4`, `refill=1.0 tokens/s` | `Semaphore(3)` active async tasks, `Semaphore(min(4, max_http_concurrency))` downloads + `rasterio` |
