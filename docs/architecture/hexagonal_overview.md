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
  - **`models/`**: Immutable entities (`SpatialShardSpec`, `AoiPresetSpec`, `SensorSpec`, `SensorEpoch`, `GranuleRef`, `PartitionWatermark`, `GlobalWorkUnit`, `GoldBuildResult`, `ReconciliationPlan`, `QuarantineReport`), value objects (`BoundingBox`, `GeoSpan`, `DateWindow`, `SpatialTile`, `ShardScope`, `IngestionAudit`, `BronzeBatchManifest`), and canonical `StrEnum`/`IntEnum` definitions (`SourceAPI`, `ProcessingTier`, `SensorFamily`, `ObservationStatus`, `DiurnalWindow`, `FireMaskCode`, `WorkUnitStatus`).
  - **`contracts/`**: Authoritative PyArrow contracts (`arrow_schemas.py`: `DATASET_SCHEMAS` across all 23 Medallion & ML datasets plus `HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA`), Pandera + expression rules (`silver_contracts.py`, `validation.py`), and Star/Snowflake PK/FK sentinel definitions (`gold_contracts.py`).
  - **`policies/`**: Pure Polars vectorized transformations and scientific rules (`frp_calibration.py`, `global_sharding.py`, `ml_features.py`, `observation_mask.py`, `orbital_drift.py`, `pixel_geometry.py`, `qa_bitmask.py`, `sp_leakage_guard.py`, `sp_nrt_reconciliation.py`, `spatial_poly.py`).
  - **`ports/`**: Segregated abstract base classes (`AuthProviderPort`, `RateLimiterPort`, `SpatialTileResolverPort`, `RasterSwathDecoderPort`, `DataExtractorPort`, `DataAvailabilityPort`, `GlobalBatchExtractorPort`, `ShardRegistryPort`, `SilverTransformerPort`, `SpatialGridStrategyPort`, `FireEventClusteringStrategyPort`, `TemporalReconciliationStrategy`, `FrpCalibrationStrategy`, `GoldMartBuilderPort`, `PartitionedParquetRepositoryPort`, `QuarantineSinkPort`, `RawBlobStorePort`, `CheckpointStorePort`, `TileCacheLedgerPort`, `HotTierSyncPolicyPort`, `TelemetryLoggerPort`, `MetricsCollectorPort`).
- **`application/` (`src/pyrosync/application/`)**: Orchestration layer communicating exclusively with `domain` abstractions and `application/dto/` (`IngestRequest`, `CleanRequest`, `HarmonizeRequest`, `ReconcileSPRequest`, `RunPipelineRequest`, `ExecutionPlan`, `GlobalExecutionPlan`, `PartitionWorkUnit`, `LayerExecutionSummary`, `PipelineRunReport`). Verified AST-isolated from `pyrosync.infrastructure`.
  - **`coordination/`**: `PartitionPlanner`, `GlobalShardPlanner`, `WatermarkService`, `AsyncDispatcher`, `PipelineRunner`.
  - **`use_cases/`**: `BronzeIngestionUseCase`, `SilverCleaningUseCase`, `GoldDimensionBuilderUseCase`, `GoldHarmonizationUseCase`, `GoldMLFeatureUseCase`, `SpBackfillReconcilerUseCase`.
- **`infrastructure/` (`src/pyrosync/infrastructure/`)**: Concrete adapters and the composition root:
  - **`config/`**: `PyroSyncSettings` (`init_kwargs > ENV > .env > YAML > defaults`), Pydantic YAML loaders (`shards.yaml`, `sensors.yaml`, `harmonization.yaml`), `LandShardRegistry`, and `PyroSyncContainer` (`build_container`).
  - **`auth/` & `http/`**: `EarthdataRedirectAuth`, `AppeearsAuthProvider`, `TokenBucketRateLimiter`, `ResilientHttpClient`.
  - **`extractors/` & `decoders/`**: `ExtractorFactory`, legacy AOI extractors (`FirmsExtractor`, `PowerExtractor`, `OrnlModisExtractor`, `CmrLpDaacExtractor`, `AppeearsExtractor`), global planetary extractors (`FirmsGlobalExtractor`, `CmrGlobalMaskExtractor`, `PowerS3ZarrExtractor`, `GesdiscMerra2Extractor`, `GlobalLandStacExtractor`, `CopernicusDemS3Extractor`, `CmrMod44bExtractor`), and offloaded CPU decoders (`OrnlGridDecoder`, `ModisMaskDecoder`, `Hdf5ViirsDecoder`, `GeoTiffAppeearsDecoder`, `decode_power_regional_geojson`, `SinusoidalH3LutStore`, `SinusoidalTileResolver`).
  - **`transformers/`**: `SilverFirmsTransformer`, `SilverMasksTransformer`, `SilverWeatherTransformer`, `SilverLandTransformer`.
  - **`harmonization/`**: Strategy implementations (`H3HexGridStrategy`, `STDBSCANEventStrategy`, `UnclusteredEventStrategy`, `WatermarkSupersedingStrategy`, `EmpiricalPowerLawFrpStrategy`).
  - **`persistence/` & `telemetry/`**: `AtomicPartitionedParquetRepository`, `ObjectStorageParquetRepository` (S3/R2 cold store), `SelectiveHotGoldMirrorRepository`, `BoundedHotTierSyncPolicy`, `PostgresMedallionSink` (CSV `COPY` + TTL pruning), `QuarantineSink`, `RawBlobStore`, `SqliteCheckpointStore` (6 WAL tables), `StructlogTelemetryLogger`, `InMemoryMetricsCollector`.
- **`cli/` (`src/pyrosync/cli/main.py`)**: Annotated Typer + Rich CLI (`pyrosync`) delegating exclusively through `build_container(...)` with guaranteed `await container.aclose()` resource teardown.

## 2. 5-API Resilience Matrix

| NASA API | Adapter & Tiling | Rate Limiter | Concurrency & Retry Policy |
|---|---|---|---|
| **FIRMS** | `FirmsExtractor` (`<= 5` days/call + `data_availability`) | `capacity=5000`, `refill=7.5 tokens/s`, weighted `cost=day_range` | `Semaphore(min(8, max_http_concurrency))`, 6 tenacity attempts, `Retry-After` on 429/503 |
| **POWER Daily** | `PowerExtractor` (2.0-4.5 deg clamped tiles + `/point` fallback, 3-day MERRA-2 lag) | `capacity=20`, `refill=3.0 tokens/s` (halves on 429/503) | `Semaphore(min(4, max_http_concurrency))`, 6 attempts (`3s..120s` exp backoff + jitter) |
| **ORNL DAAC MODIS** | `OrnlModisExtractor` (`pyproj.Geod` <=170 km tiles, 10-date `A{YYYY}{DDD}` batches) | `capacity=8`, `refill=2.0 tokens/s` | `Semaphore(min(4, max_http_concurrency))`, `ThreadPoolExecutor` array decode |
| **Earthdata CMR + LP DAAC** | `CmrLpDaacExtractor` (`CMR-Search-After`, `EarthdataRedirectAuth` 301-308 cookie/Bearer isolation) | Search `capacity=10, 5.0/s`; Download `capacity=8, 4.0/s` | `Semaphore(min(4, max_http_concurrency))`, atomic `.part` stream + SHA-256 + `ThreadPoolExecutor` HDF5/NC4 |
| **AppEEARS** | `AppeearsExtractor` (`POST /login` 40h proactive refresh, pre-poll SQLite `appeears_tasks`) | `capacity=4`, `refill=1.0 tokens/s` | `Semaphore(3)` active async tasks, `Semaphore(min(4, max_http_concurrency))` downloads + `rasterio` |
