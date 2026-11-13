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
class PartitionScope:
    """Canonical Gold/Silver Hive partition identifier."""

    region_id: str
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"Invalid month: {self.month}")
