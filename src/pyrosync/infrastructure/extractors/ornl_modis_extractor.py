"""ORNL DAAC MODIS REST v1 extractor with pyproj.Geod tiling and 10-date /subset batching."""

from __future__ import annotations

import asyncio
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime

import polars as pl
import pyproj

from pyrosync.domain.contracts.arrow_schemas import BRONZE_MASK_PIXELS_ARROW_SCHEMA
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import (
    BoundingBox,
    DateWindow,
    IngestionAudit,
    SpatialTile,
)
from pyrosync.domain.ports.extractors import DataExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import empty_bronze_lazyframe
from pyrosync.infrastructure.decoders.ornl_grid_decoder import OrnlGridDecoder
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_ORNL_BASE_URL = "https://modis.ornl.gov/rst/api/v1"
MAX_ORNL_DATES_PER_BATCH = 10
_GEOD = pyproj.Geod(ellps="WGS84")


def plan_ornl_geodesic_tiles(
    shard_id: str,
    bbox: BoundingBox,
    *,
    max_spacing_km: float = 170.0,
) -> list[SpatialTile]:
    """Plans WGS84 geodesic tile centers <= 170 km apart accounting for cos(lat) convergence."""
    mid_lon = 0.5 * (bbox.west + bbox.east)
    _, _, ns_meters = _GEOD.inv(mid_lon, bbox.south, mid_lon, bbox.north)
    _, _, ew_south_m = _GEOD.inv(bbox.west, bbox.south, bbox.east, bbox.south)
    _, _, ew_north_m = _GEOD.inv(bbox.west, bbox.north, bbox.east, bbox.north)
    # Handle spans straddling the equator cleanly
    eq_lat = 0.0 if bbox.south <= 0.0 <= bbox.north else bbox.south
    _, _, ew_eq_m = _GEOD.inv(bbox.west, eq_lat, bbox.east, eq_lat)
    max_ew_km = max(ew_south_m, ew_north_m, ew_eq_m) / 1000.0
    ns_km = ns_meters / 1000.0

    nx = max(1, math.ceil(max_ew_km / max_spacing_km))
    ny = max(1, math.ceil(ns_km / max_spacing_km))
    d_lon = bbox.width_deg / nx
    d_lat = bbox.height_deg / ny

    tiles: list[SpatialTile] = []
    for row_idx in range(ny):
        south = bbox.south + row_idx * d_lat
        north = bbox.north if row_idx == ny - 1 else bbox.south + (row_idx + 1) * d_lat
        for col_idx in range(nx):
            west = bbox.west + col_idx * d_lon
            east = bbox.east if col_idx == nx - 1 else bbox.west + (col_idx + 1) * d_lon
            sub_box = BoundingBox(west=west, south=south, east=east, north=north)
            c_lat, c_lon = sub_box.center
            tiles.append(
                SpatialTile(
                    tile_id=f"{shard_id}_ornl_r{row_idx:02d}_c{col_idx:02d}",
                    bbox=sub_box,
                    center_lat=round(c_lat, 5),
                    center_lon=round(c_lon, 5),
                )
            )
    return tiles


class OrnlModisExtractor(DataExtractorPort):
    """Extracts MODIS MOD14A1/MYD14A1 subsets via /dates lookup and <=10-date /subset calls."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        decoder: OrnlGridDecoder,
        *,
        executor: ThreadPoolExecutor | None = None,
        base_url: str = DEFAULT_ORNL_BASE_URL,
        band: str | None = None,
    ) -> None:
        self._http = http_client
        self._raw_blob_store = raw_blob_store
        self._decoder = decoder
        self._executor = executor
        self._base_url = base_url.rstrip("/")
        self._band = band

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.ORNL_MODIS

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        center_lat, center_lon = (
            (tile.center_lat, tile.center_lon) if tile is not None else shard.primary_bbox.center
        )
        tile_tag = tile.tile_id if tile is not None else "center"
        partition_key = (
            f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        )

        dates_resp = await self._http.get(
            f"{self._base_url}/{product}/dates",
            params={"latitude": round(center_lat, 5), "longitude": round(center_lon, 5)},
            tokens=1.0,
        )
        raw_dates = dates_resp.json().get("dates", [])
        matching_modis_dates: list[str] = []
        for item in raw_dates:
            cal_str = str(item.get("calendar_date", ""))[:10]
            modis_str = str(item.get("modis_date", "")).strip()
            if cal_str and modis_str:
                cal_d = date.fromisoformat(cal_str)
                if window.start <= cal_d <= window.end:
                    matching_modis_dates.append(modis_str)

        empty_audit = IngestionAudit(
            ingestion_id=f"ornl-{shard.shard_id}-{product}-{tile_tag}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.ORNL_MODIS,
            source_endpoint=f"/{product}/subset",
            source_product=product,
            processing_tier=tier,
            partition_key=partition_key,
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        if not matching_modis_dates:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        batches = [
            matching_modis_dates[i : i + MAX_ORNL_DATES_PER_BATCH]
            for i in range(0, len(matching_modis_dates), MAX_ORNL_DATES_PER_BATCH)
        ]

        for batch_idx, batch in enumerate(batches):
            params: dict[str, str | int | float] = {
                "latitude": round(center_lat, 5),
                "longitude": round(center_lon, 5),
                "startDate": batch[0],
                "endDate": batch[-1],
                "kmAboveBelow": 90,
                "kmLeftRight": 90,
            }
            if self._band is not None:
                params["band"] = self._band

            subset_resp = await self._http.get(
                f"{self._base_url}/{product}/subset",
                params=params,
                tokens=1.0,
            )
            rel_key = (
                f"ornl/{shard.shard_id}/{product}/{tile_tag}/"
                f"{batch[0]}_{batch[-1]}_b{batch_idx:03d}_{run_id}.json"
            )
            blob_uri, sha256 = self._raw_blob_store.put_bytes(rel_key, subset_resp.content)
            last_audit = IngestionAudit(
                ingestion_id=(
                    f"ornl-{shard.shard_id}-{product}-{tile_tag}-b{batch_idx:03d}-{run_id}"
                ),
                ingested_at_utc=datetime.now(UTC),
                source_api=SourceAPI.ORNL_MODIS,
                source_endpoint=f"/{product}/subset",
                source_product=product,
                processing_tier=tier,
                partition_key=partition_key,
                payload_checksum_sha256=sha256,
                raw_blob_uri=blob_uri,
            )
            decoded_lf = await loop.run_in_executor(
                self._executor,
                self._decoder.decode_payload,
                subset_resp.content,
                shard,
                product,
                last_audit,
            )
            lfs.append(decoded_lf)

        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit
