"""Planetary H3 execution shard topology and virtual AOI preset resolution port."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pyrosync.domain.models.entities import AoiPresetSpec, SpatialShardSpec
from pyrosync.domain.models.value_objects import GeoSpan


class ShardRegistryPort(ABC):
    """Port providing planetary land-bearing H3 shard topology and tile mappings."""

    @abstractmethod
    def all_land_shards(self) -> tuple[SpatialShardSpec, ...]:
        """Returns all active planetary land-bearing execution shards."""

    @abstractmethod
    def get_shard(self, shard_id: str) -> SpatialShardSpec:
        """Returns shard metadata for shard_id, or raises ConfigurationError if unknown."""

    @abstractmethod
    def shards_for_bbox(self, span: GeoSpan) -> tuple[SpatialShardSpec, ...]:
        """Returns land shards intersecting an antimeridian/polar-safe GeoSpan."""

    @abstractmethod
    def shards_for_preset(self, preset: AoiPresetSpec) -> tuple[SpatialShardSpec, ...]:
        """Returns land shards covering a named virtual AOI preset."""

    @abstractmethod
    def shards_with_halo(self, shard_ids: Sequence[str], k: int = 1) -> tuple[str, ...]:
        """Expands shard_ids with k-ring H3 neighbor shards, deduplicated and sorted."""

    @abstractmethod
    def tiles_for_shards(self, shard_ids: Sequence[str]) -> tuple[str, ...]:
        """Returns deduplicated MODIS Sinusoidal tile IDs (hXXvYY) covering shard_ids."""

    @abstractmethod
    def shards_for_tile(self, tile_id: str) -> tuple[str, ...]:
        """Returns active land shard IDs intersected by Sinusoidal tile_id."""
