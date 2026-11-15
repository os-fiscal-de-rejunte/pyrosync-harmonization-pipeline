"""Segregated Hexagonal ABC ports for PyroSync."""

from pyrosync.domain.ports.auth import AuthProviderPort
from pyrosync.domain.ports.checkpoints import CheckpointStorePort, TileCacheLedgerPort
from pyrosync.domain.ports.decoders import RasterSwathDecoderPort, SpatialTileResolverPort
from pyrosync.domain.ports.extractors import (
    DataAvailabilityPort,
    DataExtractorPort,
    GlobalBatchExtractorPort,
)
from pyrosync.domain.ports.harmonization import (
    FireEventClusteringStrategyPort,
    FrpCalibrationStrategy,
    GoldMartBuilderPort,
    SpatialGridStrategyPort,
    TemporalReconciliationStrategy,
)
from pyrosync.domain.ports.rate_limiter import RateLimiterPort
from pyrosync.domain.ports.repositories import (
    HotTierSyncPolicyPort,
    PartitionedParquetRepositoryPort,
    QuarantineSinkPort,
    RawBlobStorePort,
)
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.domain.ports.telemetry import MetricsCollectorPort, TelemetryLoggerPort
from pyrosync.domain.ports.transformers import SilverTransformerPort

__all__ = [
    "AuthProviderPort",
    "CheckpointStorePort",
    "DataAvailabilityPort",
    "DataExtractorPort",
    "FireEventClusteringStrategyPort",
    "FrpCalibrationStrategy",
    "GlobalBatchExtractorPort",
    "GoldMartBuilderPort",
    "HotTierSyncPolicyPort",
    "MetricsCollectorPort",
    "PartitionedParquetRepositoryPort",
    "QuarantineSinkPort",
    "RateLimiterPort",
    "RasterSwathDecoderPort",
    "RawBlobStorePort",
    "ShardRegistryPort",
    "SilverTransformerPort",
    "SpatialGridStrategyPort",
    "SpatialTileResolverPort",
    "TelemetryLoggerPort",
    "TemporalReconciliationStrategy",
    "TileCacheLedgerPort",
]
