"""Raster/swath decoding and Sinusoidal tile discovery ports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import polars as pl

from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.value_objects import IngestionAudit


class RasterSwathDecoderPort(ABC):
    """Port for decoding binary HDF5/NetCDF4/GeoTIFF/JSON payloads into tabular LazyFrames."""

    @abstractmethod
    def decode_file(
        self,
        blob_path: Path,
        shard: SpatialShardSpec,
        product: str,
        audit: IngestionAudit,
    ) -> pl.LazyFrame:
        """Decodes a raw payload file into an uncollected Bronze LazyFrame."""


class SpatialTileResolverPort(ABC):
    """Port resolving shard geometries to Sinusoidal tile identifiers (hXXvYY)."""

    @abstractmethod
    def resolve_sinusoidal_tiles(self, shard: SpatialShardSpec) -> tuple[str, ...]:
        """Returns sorted Sinusoidal hXXvYY tile IDs intersecting the shard."""
