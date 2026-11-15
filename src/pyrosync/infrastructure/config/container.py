"""Composition root wiring PyroSync domain, application, and infrastructure adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import SecretStr, ValidationError

from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.global_shard_planner import GlobalShardPlanner
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.pipeline_runner import PipelineRunner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.gold_ml_features import GoldMLFeatureUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.application.use_cases.sp_backfill_reconciler import SpBackfillReconcilerUseCase
from pyrosync.domain.exceptions import AuthenticationError, ConfigurationError
from pyrosync.domain.models.entities import AoiPresetSpec, SensorSpec, SpatialShardSpec
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.policies.global_sharding import shards_from_aoi_presets
from pyrosync.domain.ports.extractors import DataExtractorPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.harmonization import FireEventClusteringStrategyPort
from pyrosync.domain.ports.repositories import (
    MedallionDatabaseSinkPort,
    PartitionedParquetRepositoryPort,
)
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.domain.ports.transformers import SilverTransformerPort
from pyrosync.infrastructure.auth.appeears_auth import AppeearsAuthProvider
from pyrosync.infrastructure.auth.earthdata_auth import EarthdataRedirectAuth
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.config.yaml_loader import (
    HarmonizationConfig,
    load_harmonization_config,
    load_sensors,
    load_shards_manifest,
)
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import GeoTiffAppeearsDecoder
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.modis_mask_decoder import ModisMaskDecoder
from pyrosync.infrastructure.decoders.ornl_grid_decoder import OrnlGridDecoder
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    SinusoidalTileResolver,
)
from pyrosync.infrastructure.extractors.appeears_extractor import AppeearsExtractor
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import CmrGlobalMaskExtractor
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import CmrLpDaacExtractor
from pyrosync.infrastructure.extractors.cmr_mod44b_extractor import CmrMod44bExtractor
from pyrosync.infrastructure.extractors.copernicus_dem_s3_extractor import (
    CopernicusDemS3Extractor,
)
from pyrosync.infrastructure.extractors.factory import ExtractorFactory
from pyrosync.infrastructure.extractors.firms_extractor import FirmsExtractor
from pyrosync.infrastructure.extractors.firms_global_extractor import FirmsGlobalExtractor
from pyrosync.infrastructure.extractors.gesdisc_merra2_extractor import GesdiscMerra2Extractor
from pyrosync.infrastructure.extractors.global_land_stac_extractor import GlobalLandStacExtractor
from pyrosync.infrastructure.extractors.ornl_modis_extractor import OrnlModisExtractor
from pyrosync.infrastructure.extractors.power_extractor import PowerExtractor
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import PowerS3ZarrExtractor
from pyrosync.infrastructure.harmonization.empirical_frp_strategy import (
    EmpiricalPowerLawFrpStrategy,
)
from pyrosync.infrastructure.harmonization.h3_grid_strategy import H3HexGridStrategy
from pyrosync.infrastructure.harmonization.sp_nrt_watermark_strategy import (
    WatermarkSupersedingStrategy,
)
from pyrosync.infrastructure.harmonization.st_dbscan_strategy import (
    STDBSCANEventStrategy,
    UnclusteredEventStrategy,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.object_storage_repository import (
    ObjectStorageParquetRepository,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import PostgresMedallionSink
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink
from pyrosync.infrastructure.persistence.selective_hot_sink import (
    BoundedHotTierSyncPolicy,
    SelectiveHotGoldMirrorRepository,
)
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.sharding import LandShardRegistry
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
    configure_structlog,
)
from pyrosync.infrastructure.transformers.silver_firms_transformer import SilverFirmsTransformer
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer
from pyrosync.infrastructure.transformers.silver_masks_transformer import SilverMasksTransformer
from pyrosync.infrastructure.transformers.silver_weather_transformer import SilverWeatherTransformer

_OFFLINE_PLACEHOLDER_KEY = "__pyrosync_offline_unused__"


def _resolve_settings(
    settings: PyroSyncSettings | None,
    *,
    data_dir: Path | None,
    config_dir: Path | None,
    require_credentials: bool,
) -> tuple[PyroSyncSettings, bool]:
    if settings is not None:
        raw_key = settings.firms_map_key.get_secret_value().strip()
        has_firms = bool(raw_key and raw_key != _OFFLINE_PLACEHOLDER_KEY)
        if require_credentials and not has_firms:
            raise AuthenticationError(
                "FIRMS_MAP_KEY environment variable or settings value is required for NASA "
                "ingestion"
            )
        return settings, has_firms

    init_kwargs: dict[str, Any] = {}
    if data_dir is not None:
        init_kwargs["data_dir"] = data_dir
    if config_dir is not None:
        init_kwargs["config_dir"] = config_dir

    has_firms = True
    try:
        loaded = PyroSyncSettings(**init_kwargs)
        raw_key = loaded.firms_map_key.get_secret_value().strip()
        if not raw_key or raw_key == _OFFLINE_PLACEHOLDER_KEY:
            has_firms = False
    except ValidationError as exc:
        errors = exc.errors()
        only_missing_firms = bool(errors) and all(
            err.get("loc") in {("firms_map_key",), ("FIRMS_MAP_KEY",)} for err in errors
        )
        if not only_missing_firms:
            raise ConfigurationError(f"Invalid PyroSync runtime settings: {exc}") from exc
        if require_credentials:
            raise AuthenticationError(
                "FIRMS_MAP_KEY environment variable or .env setting is required for NASA extraction"
            ) from exc
        try:
            loaded = PyroSyncSettings(
                **init_kwargs, firms_map_key=SecretStr(_OFFLINE_PLACEHOLDER_KEY)
            )
        except ValidationError as inner_exc:
            raise ConfigurationError(
                f"Invalid PyroSync runtime settings: {inner_exc}"
            ) from inner_exc
        has_firms = False

    if require_credentials and not has_firms:
        raise AuthenticationError(
            "FIRMS_MAP_KEY environment variable or .env setting is required for NASA extraction"
        )
    return loaded, has_firms


def _build_clustering_strategy(
    selected_strategy: str,
    harmonization: HarmonizationConfig,
) -> FireEventClusteringStrategyPort:
    if selected_strategy == "st_dbscan":
        return STDBSCANEventStrategy(
            eps_spatial_m=harmonization.st_dbscan.eps_spatial_m,
            eps_temporal_hours=harmonization.st_dbscan.eps_temporal_hours,
            min_samples=harmonization.st_dbscan.min_samples,
        )
    if selected_strategy in {"h3_grid", "unclustered"}:
        return UnclusteredEventStrategy()
    raise ConfigurationError(
        f"Unsupported spatial_strategy={selected_strategy!r}; expected 'st_dbscan', 'h3_grid', "
        "or 'unclustered'"
    )


async def _close_http_clients(clients: tuple[httpx.AsyncClient, ...]) -> None:
    async with AsyncExitStack() as stack:
        for client in clients:
            stack.push_async_callback(client.aclose)


def _cleanup_on_build_error(
    dispatcher: AsyncDispatcher,
    clients: tuple[httpx.AsyncClient, ...],
    db_sink: MedallionDatabaseSinkPort | None = None,
) -> None:
    try:
        if clients:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(_close_http_clients(clients))
            else:
                loop.create_task(_close_http_clients(clients))
    finally:
        try:
            if db_sink is not None:
                db_sink.close()
        finally:
            dispatcher.close()


@dataclass(slots=True)
class PyroSyncContainer:
    """Explicit DI container owning application use cases and I/O resource lifecycles."""

    settings: PyroSyncSettings
    harmonization: HarmonizationConfig
    shards: tuple[SpatialShardSpec, ...]
    aoi_presets: dict[str, AoiPresetSpec]
    sensors: tuple[SensorSpec, ...]
    has_firms_credentials: bool
    logger: StructlogTelemetryLogger
    metrics: InMemoryMetricsCollector
    checkpoint_store: SqliteCheckpointStore
    raw_blob_store: RawBlobStore
    bronze_repo: PartitionedParquetRepositoryPort
    silver_repo: PartitionedParquetRepositoryPort
    gold_repo: PartitionedParquetRepositoryPort
    db_sink: MedallionDatabaseSinkPort | None
    hot_policy: BoundedHotTierSyncPolicy
    quarantine_sink: QuarantineSink
    extractor_factory: ExtractorFactory
    shard_registry: ShardRegistryPort
    global_planner: GlobalShardPlanner
    watermark_service: WatermarkService
    partition_planner: PartitionPlanner
    dispatcher: AsyncDispatcher
    bronze_ingestion: BronzeIngestionUseCase
    silver_cleaning: SilverCleaningUseCase
    gold_dimensions: GoldDimensionBuilderUseCase
    gold_harmonization: GoldHarmonizationUseCase
    gold_ml_features: GoldMLFeatureUseCase
    sp_backfill_reconciler: SpBackfillReconcilerUseCase
    pipeline_runner: PipelineRunner
    _owned_http_clients: tuple[httpx.AsyncClient, ...]

    async def __aenter__(self) -> PyroSyncContainer:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Closes owned HTTP clients, optional DB sink, and decoder thread pool."""
        async with AsyncExitStack() as stack:
            stack.callback(self.dispatcher.close)
            if self.db_sink is not None:
                stack.callback(self.db_sink.close)
            for client in self._owned_http_clients:
                stack.push_async_callback(client.aclose)


_ColdRepo = AtomicPartitionedParquetRepository | ObjectStorageParquetRepository


def _build_cold_repositories(
    loaded_settings: PyroSyncSettings,
) -> tuple[_ColdRepo, _ColdRepo, _ColdRepo]:
    if loaded_settings.cold_backend == "s3":
        raw_uri = (loaded_settings.cold_store_uri or "").strip().rstrip("/")
        if not raw_uri:
            raise ConfigurationError("PYROSYNC_COLD_STORE_URI is required when cold_backend='s3'")
        return (
            ObjectStorageParquetRepository(
                f"{raw_uri}/bronze",
                cache_dir=loaded_settings.bronze_dir / "_s3_cache",
                endpoint_url=loaded_settings.s3_endpoint_url,
                region_name=loaded_settings.aws_region,
            ),
            ObjectStorageParquetRepository(
                f"{raw_uri}/silver",
                cache_dir=loaded_settings.silver_dir / "_s3_cache",
                endpoint_url=loaded_settings.s3_endpoint_url,
                region_name=loaded_settings.aws_region,
            ),
            ObjectStorageParquetRepository(
                f"{raw_uri}/gold",
                cache_dir=loaded_settings.gold_dir / "_s3_cache",
                endpoint_url=loaded_settings.s3_endpoint_url,
                region_name=loaded_settings.aws_region,
            ),
        )
    return (
        AtomicPartitionedParquetRepository(loaded_settings.bronze_dir),
        AtomicPartitionedParquetRepository(loaded_settings.silver_dir),
        AtomicPartitionedParquetRepository(loaded_settings.gold_dir),
    )


def build_container(
    *,
    settings: PyroSyncSettings | None = None,
    data_dir: Path | None = None,
    config_dir: Path | None = None,
    spatial_strategy: Literal["st_dbscan", "h3_grid", "unclustered"] | None = None,
    require_credentials: bool = True,
    http_transport: httpx.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    appeears_initial_poll_seconds: float = 15.0,
    appeears_max_poll_seconds: float = 120.0,
    hot_window_days: int | None = None,
    recreate_on_schema_drift: bool = False,
) -> PyroSyncContainer:
    """Constructs and wires all PyroSync layers cleanly using config YAML + env settings."""
    if hot_window_days is not None and hot_window_days < 1:
        raise ConfigurationError(f"hot_window_days must be >= 1, got {hot_window_days}")
    loaded_settings, has_firms = _resolve_settings(
        settings,
        data_dir=data_dir,
        config_dir=config_dir,
        require_credentials=require_credentials,
    )
    configure_structlog(
        log_level=loaded_settings.log_level,
        log_format=loaded_settings.log_format,
    )
    logger = StructlogTelemetryLogger(component="pyrosync")
    metrics = InMemoryMetricsCollector()

    shards_manifest = load_shards_manifest(loaded_settings.config_dir)
    aoi_presets = shards_manifest.presets_to_domain()
    shards = shards_from_aoi_presets(
        list(aoi_presets.values()),
        shard_resolution=shards_manifest.shard_resolution,
    )
    sensors = tuple(load_sensors(loaded_settings.config_dir))
    harmonization = load_harmonization_config(loaded_settings.config_dir)
    if harmonization.grid_resolution != shards_manifest.grid_resolution:
        raise ConfigurationError(
            "Mismatched grid_resolution between harmonization.yaml "
            f"({harmonization.grid_resolution}) and shards.yaml "
            f"({shards_manifest.grid_resolution})."
        )
    grid_res = shards_manifest.grid_resolution
    det_h3_res = shards_manifest.detection_h3_resolution
    sub_h3_res = shards_manifest.sub_h3_resolution

    selected_strategy = spatial_strategy or harmonization.spatial_strategy
    clustering_strategy = _build_clustering_strategy(selected_strategy, harmonization)
    shard_registry = LandShardRegistry(
        cache_dir=loaded_settings.data_dir / "reference" / "land_shards",
        shard_resolution=shards_manifest.shard_resolution,
        exclude_antarctica=shards_manifest.exclude_antarctica,
        min_lat=shards_manifest.min_lat,
        max_lat=shards_manifest.max_lat,
        coastal_ring_buffer=shards_manifest.coastal_ring_buffer,
    )
    global_planner = GlobalShardPlanner(
        shard_registry=shard_registry,
        merra2_lag_days=harmonization.merra2_reanalysis_lag_days,
        cmr_mask_mode=loaded_settings.viirs_mask_mode,
        land_source=loaded_settings.land_source,
        mod44b_source=loaded_settings.mod44b_source,
    )
    try:
        viirs_coeff = harmonization.frp_calibration["VIIRS"]
        modis_coeff = harmonization.frp_calibration["MODIS"]
    except KeyError as exc:
        raise ConfigurationError(f"Missing frp_calibration configuration for {exc}") from exc

    checkpoint_store = SqliteCheckpointStore(loaded_settings.checkpoint_db_path)
    raw_blob_store = RawBlobStore(loaded_settings.raw_blobs_dir)
    bronze_repo, silver_repo, cold_gold_repo = _build_cold_repositories(loaded_settings)
    quarantine_sink = QuarantineSink(loaded_settings.quarantine_dir)

    det_days = (
        hot_window_days
        if hot_window_days is not None
        else loaded_settings.hot_window_detections_days
    )
    evt_days = (
        hot_window_days if hot_window_days is not None else loaded_settings.hot_window_events_days
    )
    grid_days = (
        hot_window_days
        if hot_window_days is not None
        else loaded_settings.hot_window_grid_alerts_days
    )
    fc_days = (
        hot_window_days
        if hot_window_days is not None
        else loaded_settings.hot_window_forecasts_days
    )
    hot_policy = BoundedHotTierSyncPolicy(
        detections_days=det_days,
        events_days=evt_days,
        grid_alerts_days=grid_days,
        forecasts_days=fc_days,
        forecast_min_prob=loaded_settings.hot_forecast_min_prob,
    )

    dispatcher = AsyncDispatcher(
        checkpoint_store=checkpoint_store,
        logger=logger,
        metrics=metrics,
        max_concurrency=loaded_settings.max_http_concurrency,
        max_workers=loaded_settings.decoder_workers,
    )

    client_kwargs: dict[str, Any] = {}
    if http_transport is not None:
        client_kwargs["transport"] = http_transport

    created_clients: list[httpx.AsyncClient] = []
    db_sink: MedallionDatabaseSinkPort | None = None
    hot_prune_fn: Callable[[date], dict[str, int]] | None = None
    try:
        db_url = loaded_settings.resolved_database_url
        if db_url is not None:
            pg_sink = PostgresMedallionSink(
                db_url,
                recreate_on_schema_drift=recreate_on_schema_drift,
            )
            db_sink = pg_sink

            def _prune_hot_windows(as_of_date: date) -> dict[str, int]:
                return pg_sink.prune_expired_hot_windows(
                    as_of_date,
                    detections_days=det_days,
                    events_days=evt_days,
                    grid_alerts_days=grid_days,
                    forecasts_days=fc_days,
                )

            hot_prune_fn = _prune_hot_windows

        gold_repo: PartitionedParquetRepositoryPort = (
            SelectiveHotGoldMirrorRepository(cold_gold_repo, db_sink, policy=hot_policy)
            if db_sink is not None
            else cold_gold_repo
        )
        base_http_client = httpx.AsyncClient(timeout=60.0, **client_kwargs)
        created_clients.append(base_http_client)
        earthdata_auth = EarthdataRedirectAuth(
            token=loaded_settings.earthdata_token,
            username=loaded_settings.earthdata_username,
            password=loaded_settings.earthdata_password,
        )
        earthdata_http_client = httpx.AsyncClient(
            auth=earthdata_auth,
            timeout=120.0,
            **client_kwargs,
        )
        created_clients.append(earthdata_http_client)

        decoder_executor = dispatcher.executor
        max_http = loaded_settings.max_http_concurrency

        firms_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=5000.0, refill_rate_per_sec=7.5, sleep_fn=sleep_fn
            ),
            max_concurrency=min(8, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        power_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=20.0, refill_rate_per_sec=3.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            min_wait_seconds=3.0,
            max_wait_seconds=120.0,
            sleep_fn=sleep_fn,
        )
        ornl_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=8.0, refill_rate_per_sec=2.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        cmr_search_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=10.0, refill_rate_per_sec=5.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        cmr_download_client = ResilientHttpClient(
            earthdata_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=8.0, refill_rate_per_sec=4.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        public_download_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=8.0, refill_rate_per_sec=4.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        appeears_client = ResilientHttpClient(
            base_http_client,
            rate_limiter=TokenBucketRateLimiter(
                capacity=4.0, refill_rate_per_sec=1.0, sleep_fn=sleep_fn
            ),
            max_concurrency=min(4, max_http),
            max_attempts=6,
            sleep_fn=sleep_fn,
        )
        appeears_auth = AppeearsAuthProvider(
            loaded_settings.earthdata_username,
            loaded_settings.earthdata_password,
            http_client=base_http_client,
        )

        extractors_list: list[DataExtractorPort] = []
        global_extractors_list: list[GlobalBatchExtractorPort] = []
        firms_extractor: FirmsExtractor | None = None
        if has_firms:
            firms_extractor = FirmsExtractor(
                firms_client, raw_blob_store, loaded_settings.firms_map_key
            )
            extractors_list.append(firms_extractor)
            global_extractors_list.append(
                FirmsGlobalExtractor(
                    firms_client,
                    raw_blob_store,
                    loaded_settings.firms_map_key,
                    shard_resolution=shards_manifest.shard_resolution,
                )
            )

        lut_dir = loaded_settings.data_dir / "reference" / "sinusoidal_h3_lut"
        lut_store = SinusoidalH3LutStore(lut_dir, shard_resolution=shards_manifest.shard_resolution)
        modis_mask_decoder = ModisMaskDecoder(lut_store, grid_resolution=grid_res)
        viirs_decoder = Hdf5ViirsDecoder()
        geotiff_decoder = GeoTiffAppeearsDecoder(grid_resolution=grid_res)

        appeears_extractor = AppeearsExtractor(
            appeears_client,
            appeears_auth,
            checkpoint_store,
            raw_blob_store,
            geotiff_decoder,
            tile_ledger=checkpoint_store,
            shard_resolution=shards_manifest.shard_resolution,
            executor=decoder_executor,
            initial_poll_seconds=appeears_initial_poll_seconds,
            max_poll_seconds=appeears_max_poll_seconds,
            sleep_fn=sleep_fn,
            active_task_semaphore=asyncio.Semaphore(3),
        )

        extractors_list.extend(
            [
                PowerExtractor(
                    power_client,
                    raw_blob_store,
                    merra2_lag_days=harmonization.merra2_reanalysis_lag_days,
                ),
                OrnlModisExtractor(
                    ornl_client,
                    raw_blob_store,
                    OrnlGridDecoder(),
                    executor=decoder_executor,
                ),
                CmrLpDaacExtractor(
                    cmr_search_client,
                    cmr_download_client,
                    raw_blob_store,
                    viirs_decoder,
                    executor=decoder_executor,
                    mask_mode=loaded_settings.viirs_mask_mode,
                ),
                appeears_extractor,
            ]
        )

        global_extractors_list.extend(
            [
                CmrGlobalMaskExtractor(
                    cmr_search_client,
                    cmr_download_client,
                    raw_blob_store,
                    checkpoint_store,
                    lut_store,
                    modis_mask_decoder,
                    viirs_decoder,
                    source_api=SourceAPI.CMR_LPDAAC,
                    mask_source=loaded_settings.mask_source,
                    grid_resolution=grid_res,
                    executor=decoder_executor,
                    public_download_client=public_download_client,
                ),
                CmrGlobalMaskExtractor(
                    cmr_search_client,
                    cmr_download_client,
                    raw_blob_store,
                    checkpoint_store,
                    lut_store,
                    modis_mask_decoder,
                    viirs_decoder,
                    source_api=SourceAPI.ORNL_MODIS,
                    mask_source=loaded_settings.mask_source,
                    grid_resolution=grid_res,
                    executor=decoder_executor,
                    public_download_client=public_download_client,
                ),
            ]
        )

        if loaded_settings.weather_source == "power_s3_zarr":
            global_extractors_list.append(
                PowerS3ZarrExtractor(
                    shard_resolution=shards_manifest.shard_resolution,
                    executor=decoder_executor,
                )
            )
        elif loaded_settings.weather_source == "gesdisc_merra2":
            global_extractors_list.append(
                GesdiscMerra2Extractor(
                    cmr_download_client,
                    raw_blob_store,
                    shard_resolution=shards_manifest.shard_resolution,
                    executor=decoder_executor,
                )
            )

        if loaded_settings.land_source == "mpc_cog":
            global_extractors_list.append(
                GlobalLandStacExtractor(
                    public_download_client,
                    raw_blob_store,
                    checkpoint_store,
                    lut_store,
                    land_source="mpc_cog",
                    grid_resolution=grid_res,
                    executor=decoder_executor,
                    download_client=public_download_client,
                )
            )
        elif loaded_settings.land_source == "cmr_sinusoidal":
            global_extractors_list.append(
                GlobalLandStacExtractor(
                    cmr_search_client,
                    raw_blob_store,
                    checkpoint_store,
                    lut_store,
                    land_source="cmr_sinusoidal",
                    grid_resolution=grid_res,
                    executor=decoder_executor,
                    download_client=cmr_download_client,
                )
            )
        else:
            global_extractors_list.append(appeears_extractor)

        mod44b_extractor: GlobalBatchExtractorPort
        if loaded_settings.mod44b_source == "cmr_hdf4":
            mod44b_extractor = CmrMod44bExtractor(
                cmr_search_client,
                cmr_download_client,
                raw_blob_store,
                checkpoint_store,
                lut_store,
                grid_resolution=grid_res,
                executor=decoder_executor,
            )
        else:
            mod44b_extractor = appeears_extractor

        dem_extractor = CopernicusDemS3Extractor(
            grid_resolution=grid_res,
            shard_resolution=shards_manifest.shard_resolution,
            tile_ledger=checkpoint_store,
            executor=decoder_executor,
        )

        extractor_factory = ExtractorFactory(
            extractors_list,
            global_extractors_list,
            mod44b_extractor=mod44b_extractor,
            dem_extractor=dem_extractor,
        )
        extractors_map = {
            api: extractor_factory.create(api) for api in extractor_factory.supported_apis()
        }
        global_extractors_map = {
            api: extractor_factory.create_global(api)
            for api in extractor_factory.supported_global_apis()
        }
        global_product_extractors = {
            (SourceAPI.APPEEARS, product): extractor_factory.create_global_for_product(
                SourceAPI.APPEEARS, product
            )
            for product in ("COPERNICUS_DEM_90M", "MOD44B.061")
        }

        tile_resolver = SinusoidalTileResolver()
        partition_planner = PartitionPlanner(
            tile_resolver=tile_resolver,
            merra2_lag_days=harmonization.merra2_reanalysis_lag_days,
            cmr_mask_mode=loaded_settings.viirs_mask_mode,
        )
        watermark_service = WatermarkService(
            checkpoint_store=checkpoint_store,
            availability_port=firms_extractor,
            sp_safety_lag_days=harmonization.sp_safety_lag_days,
        )

        bronze_ingestion = BronzeIngestionUseCase(
            extractors=extractors_map,
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoint_store,
            planner=partition_planner,
            watermark_service=watermark_service,
            dispatcher=dispatcher,
            logger=logger,
            metrics=metrics,
            shards=shards,
            sensors=sensors,
            global_extractors=global_extractors_map,
            global_extractors_by_product=global_product_extractors,
            global_planner=global_planner,
        )

        silver_transformers: dict[str, SilverTransformerPort] = {
            "firms": SilverFirmsTransformer(
                h3_res=det_h3_res,
                sub_h3_res=sub_h3_res,
                grid_resolution=grid_res,
            ),
            "masks": SilverMasksTransformer(h3_res=grid_res),
            "weather": SilverWeatherTransformer(),
            "land": SilverLandTransformer(),
        }
        silver_cleaning = SilverCleaningUseCase(
            bronze_repo=bronze_repo,
            silver_repo=silver_repo,
            quarantine_sink=quarantine_sink,
            transformers=silver_transformers,
            logger=logger,
            metrics=metrics,
            shards=shards,
            shard_registry=shard_registry,
        )

        gold_dimensions = GoldDimensionBuilderUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            grid_resolution=grid_res,
        )

        gold_harmonization = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(
                alpha_viirs=viirs_coeff.alpha,
                beta_viirs=viirs_coeff.beta,
                gamma_viirs=viirs_coeff.gamma,
                alpha_modis=modis_coeff.alpha,
                beta_modis=modis_coeff.beta,
                gamma_modis=modis_coeff.gamma,
                mdl_mw=harmonization.modis_equiv_mdl_mw,
            ),
            clustering_strategy=clustering_strategy,
            h3_resolution=grid_res,
            sub_h3_resolution=sub_h3_res,
            halo_hours=harmonization.st_dbscan.halo_hours,
            clear_land_threshold=harmonization.clear_land_threshold,
            min_ipw_clear_fraction=harmonization.min_ipw_clear_fraction,
        )

        ml_cfg = harmonization.ml_features
        gold_ml_features = GoldMLFeatureUseCase(
            gold_repo=gold_repo,
            dry_streak_lookback_days=ml_cfg.dry_streak_lookback_days,
            vi_composite_shift_days=ml_cfg.vi_composite_shift_days,
            negative_sample_rate_valid_zero=ml_cfg.negative_sample_rate_valid_zero,
            sp_train_only=ml_cfg.sp_train_only,
            feature_spec_version=ml_cfg.feature_spec_version,
        )

        sp_backfill_reconciler = SpBackfillReconcilerUseCase(
            watermark_service=watermark_service,
            checkpoint_store=checkpoint_store,
            bronze_ingestion=bronze_ingestion,
            silver_cleaning=silver_cleaning,
            gold_dimensions=gold_dimensions,
            gold_harmonization=gold_harmonization,
            shards=shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
            gold_ml_features=gold_ml_features,
            shard_registry=shard_registry,
            hot_prune_fn=hot_prune_fn,
        )

        pipeline_runner = PipelineRunner(
            gold_dimensions=gold_dimensions,
            bronze_ingestion=bronze_ingestion,
            silver_cleaning=silver_cleaning,
            gold_harmonization=gold_harmonization,
            watermark_service=watermark_service,
            shards=shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
            gold_ml_features=gold_ml_features,
            shard_registry=shard_registry,
            hot_prune_fn=hot_prune_fn,
        )

        return PyroSyncContainer(
            settings=loaded_settings,
            harmonization=harmonization,
            shards=shards,
            aoi_presets=aoi_presets,
            sensors=sensors,
            has_firms_credentials=has_firms,
            logger=logger,
            metrics=metrics,
            checkpoint_store=checkpoint_store,
            raw_blob_store=raw_blob_store,
            bronze_repo=bronze_repo,
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            db_sink=db_sink,
            hot_policy=hot_policy,
            quarantine_sink=quarantine_sink,
            extractor_factory=extractor_factory,
            shard_registry=shard_registry,
            global_planner=global_planner,
            watermark_service=watermark_service,
            partition_planner=partition_planner,
            dispatcher=dispatcher,
            bronze_ingestion=bronze_ingestion,
            silver_cleaning=silver_cleaning,
            gold_dimensions=gold_dimensions,
            gold_harmonization=gold_harmonization,
            gold_ml_features=gold_ml_features,
            sp_backfill_reconciler=sp_backfill_reconciler,
            pipeline_runner=pipeline_runner,
            _owned_http_clients=tuple(created_clients),
        )
    except Exception:
        _cleanup_on_build_error(dispatcher, tuple(created_clients), db_sink)
        raise
