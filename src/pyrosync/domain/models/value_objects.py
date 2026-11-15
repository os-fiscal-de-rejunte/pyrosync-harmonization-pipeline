"""Immutable domain value objects."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from pyrosync.domain.models.enums import ProcessingTier, SourceAPI


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """WGS84 geographic bounding box."""

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        if not (-180.0 <= self.west < self.east <= 180.0):
            raise ValueError(f"Invalid longitude bounds: west={self.west}, east={self.east}")
        if not (-90.0 <= self.south < self.north <= 90.0):
            raise ValueError(f"Invalid latitude bounds: south={self.south}, north={self.north}")

    @property
    def width_deg(self) -> float:
        return self.east - self.west

    @property
    def height_deg(self) -> float:
        return self.north - self.south

    @property
    def center(self) -> tuple[float, float]:
        """Returns (center_lat, center_lon)."""
        return (self.south + self.north) / 2.0, (self.west + self.east) / 2.0

    def as_csv_bbox(self) -> str:
        """Formats bounding box as FIRMS 'west,south,east,north'."""
        return f"{self.west},{self.south},{self.east},{self.north}"


@dataclass(frozen=True, slots=True)
class GeoSpan:
    """WGS84 geographic span supporting antimeridian-wrapping and polar-cap rings."""

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        if not (-180.0 <= self.west <= 180.0 and -180.0 <= self.east <= 180.0):
            raise ValueError(f"Invalid longitude bounds: west={self.west}, east={self.east}")
        if self.west == self.east:
            raise ValueError(f"Degenerate zero-width longitude span: west == east == {self.west}")
        if not (-90.0 <= self.south < self.north <= 90.0):
            raise ValueError(f"Invalid latitude bounds: south={self.south}, north={self.north}")

    @property
    def is_full_longitude_ring(self) -> bool:
        """True when span spans the full 360-degree polar cap ring [-180, 180]."""
        return self.west == -180.0 and self.east == 180.0

    @property
    def is_antimeridian_wrapping(self) -> bool:
        """True when span crosses +/-180 degrees with west > east."""
        return self.west > self.east

    @property
    def width_deg(self) -> float:
        if self.is_full_longitude_ring:
            return 360.0
        if self.is_antimeridian_wrapping:
            return (180.0 - self.west) + (self.east + 180.0)
        return self.east - self.west

    @property
    def height_deg(self) -> float:
        return self.north - self.south

    @property
    def center(self) -> tuple[float, float]:
        """Returns (center_lat, center_lon) normalized to [-180, 180]."""
        center_lat = (self.south + self.north) / 2.0
        if self.is_full_longitude_ring:
            return center_lat, 0.0
        if self.is_antimeridian_wrapping:
            raw_lon = self.west + self.width_deg / 2.0
            center_lon = raw_lon - 360.0 if raw_lon > 180.0 else raw_lon
            return center_lat, center_lon
        return center_lat, (self.west + self.east) / 2.0

    def contains_point(self, lat: float, lon: float) -> bool:
        """Returns True if (lat, lon) falls within this span."""
        if not (self.south <= lat <= self.north):
            return False
        if self.is_antimeridian_wrapping:
            return lon >= self.west or lon <= self.east
        return self.west <= lon <= self.east

    def split_antimeridian(self) -> tuple[BoundingBox, ...]:
        """Splits into 1 contiguous BoundingBox or 2 non-overlapping boxes across +/-180."""
        if not self.is_antimeridian_wrapping:
            return (BoundingBox(self.west, self.south, self.east, self.north),)
        boxes: list[BoundingBox] = []
        if self.west < 180.0:
            boxes.append(BoundingBox(self.west, self.south, 180.0, self.north))
        if self.east > -180.0:
            boxes.append(BoundingBox(-180.0, self.south, self.east, self.north))
        return tuple(boxes)


@dataclass(frozen=True, slots=True)
class DateWindow:
    """Inclusive UTC date range."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"DateWindow start {self.start} exceeds end {self.end}")

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1


@dataclass(frozen=True, slots=True)
class SpatialTile:
    """Named spatial tile covering an AOI subset."""

    tile_id: str
    bbox: BoundingBox
    center_lat: float
    center_lon: float


@dataclass(frozen=True, slots=True)
class IngestionAudit:
    """Mandatory provenance attached to every Bronze row."""

    ingestion_id: str
    ingested_at_utc: datetime
    source_api: SourceAPI
    source_endpoint: str
    source_product: str
    processing_tier: ProcessingTier
    partition_key: str
    payload_checksum_sha256: str
    raw_blob_uri: str | None = None


@dataclass(frozen=True, slots=True)
class ShardScope:
    """Planetary H3-shard Hive partition identifier."""

    shard_id: str
    year: int
    month: int

    def __post_init__(self) -> None:
        if not self.shard_id:
            raise ValueError("shard_id must be non-empty")
        if not 1 <= self.month <= 12:
            raise ValueError(f"Invalid month: {self.month}")


@dataclass(frozen=True, slots=True)
class GoldBuildResult:
    """Outcome of building a Gold partition, tracking cross-shard reconciliation."""

    det_rows: int
    grid_rows: int
    dirty_neighbor_shards: tuple[str, ...] = ()
    migrated_out_keys: tuple[str, ...] = ()
    touched_owner_shards: tuple[str, ...] = ()
    affected_years: tuple[int, ...] = ()
