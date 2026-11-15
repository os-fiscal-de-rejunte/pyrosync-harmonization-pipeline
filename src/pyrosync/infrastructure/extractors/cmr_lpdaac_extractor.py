"""NASA Earthdata CMR + LP DAAC VIIRS HDF5/NetCDF4 extractor with CMR-Search-After."""

from __future__ import annotations

import asyncio
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import BRONZE_MASK_PIXELS_ARROW_SCHEMA
from pyrosync.domain.models.entities import GranuleRef, SpatialShardSpec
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
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_CMR_BASE_URL = "https://cmr.earthdata.nasa.gov"
_TILE_ID_RE = re.compile(r"h(\d{2})v(\d{2})", re.IGNORECASE)
_UNSAFE_PATH_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SWATH_GEO_COMPANION: dict[str, str] = {
    "VNP14IMG": "VNP03IMG",
    "VJ114IMG": "VJ103IMG",
    "VJ214IMG": "VJ203IMG",
}
_DATA_EXTENSIONS = (".h5", ".nc", ".hdf", ".he5")


def _safe_token(value: str) -> str:
    return _UNSAFE_PATH_CHARS_RE.sub("_", Path(value).name).strip("._") or "granule"


def _select_download_url(links: list[dict[str, Any]]) -> str | None:
    http_links = [
        link
        for link in links
        if isinstance(link, dict)
        and isinstance(link.get("href"), str)
        and link["href"].startswith(("https://", "http://"))
    ]
    for link in http_links:
        rel = str(link.get("rel", "")).lower()
        href = str(link["href"])
        if rel.endswith("/data#") and not href.lower().endswith((".xml", ".met", ".jpg", ".png")):
            return href
    for link in http_links:
        href = str(link["href"])
        if href.lower().endswith(_DATA_EXTENSIONS):
            return href
    return str(http_links[0]["href"]) if http_links else None


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


async def search_cmr_granules(
    search_client: ResilientHttpClient,
    cmr_base_url: str,
    product: str,
    bbox: BoundingBox,
    window: DateWindow,
) -> list[GranuleRef]:
    """Queries CMR granules.json strictly using stateless CMR-Search-After headers."""
    short_name = product.split(".", 1)[0]
    temporal = f"{window.start.isoformat()}T00:00:00Z,{window.end.isoformat()}T23:59:59Z"
    params: dict[str, str | int] = {
        "short_name": short_name,
        "bounding_box": bbox.as_csv_bbox(),
        "temporal": temporal,
        "page_size": 2000,
    }

    granules: list[GranuleRef] = []
    headers: dict[str, str] = {}
    seen_cursors: set[str] = set()
    base = cmr_base_url.rstrip("/")

    while True:
        resp = await search_client.get(
            f"{base}/search/granules.json",
            params=params,
            headers=headers,
            tokens=1.0,
        )
        payload = resp.json()
        entries = payload.get("feed", {}).get("entry", [])
        if not isinstance(entries, list) or not entries:
            break

        for entry in entries:
            links = entry.get("links", [])
            dl_url = _select_download_url(links) if isinstance(links, list) else None
            if dl_url is None:
                continue
            granule_id = str(entry.get("producer_granule_id") or entry.get("title") or entry["id"])
            tile_match = _TILE_ID_RE.search(granule_id)
            tile_id = (
                f"h{tile_match.group(1)}v{tile_match.group(2)}".lower() if tile_match else None
            )
            granules.append(
                GranuleRef(
                    granule_id=granule_id,
                    short_name=short_name,
                    download_url=dl_url,
                    time_start=_parse_iso_utc(str(entry["time_start"])),
                    time_end=_parse_iso_utc(str(entry["time_end"])),
                    tile_id=tile_id,
                )
            )

        cursor = resp.headers.get("CMR-Search-After")
        if not cursor or cursor in seen_cursors:
            break
        seen_cursors.add(cursor)
        headers = {"CMR-Search-After": cursor}

    return granules


def _pair_key(short_name: str, time_start: datetime) -> tuple[str, datetime]:
    prefix = short_name.upper()[:3]
    return prefix, time_start.astimezone(UTC).replace(microsecond=0)


class CmrLpDaacExtractor(DataExtractorPort):
    """Extracts VIIRS L3 gridded or L2 375m paired swath granules via CMR-Search-After."""

    def __init__(
        self,
        search_client: ResilientHttpClient,
        download_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        decoder: Hdf5ViirsDecoder,
        *,
        executor: ThreadPoolExecutor | None = None,
        mask_mode: Literal["gridded_1km", "swath_375m"] = "gridded_1km",
        cmr_base_url: str = DEFAULT_CMR_BASE_URL,
    ) -> None:
        self._search_client = search_client
        self._download_client = download_client
        self._raw_blob_store = raw_blob_store
        self._decoder = decoder
        self._executor = executor
        self._mask_mode = mask_mode
        self._cmr_base_url = cmr_base_url.rstrip("/")

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.CMR_LPDAAC

    async def search_granules(
        self,
        product: str,
        bbox: BoundingBox,
        window: DateWindow,
    ) -> list[GranuleRef]:
        """Queries CMR granules.json strictly using stateless CMR-Search-After headers."""
        return await search_cmr_granules(
            self._search_client, self._cmr_base_url, product, bbox, window
        )

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        bbox = tile.bbox if tile is not None else shard.primary_bbox
        partition_key = (
            f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        )
        empty_audit = IngestionAudit(
            ingestion_id=f"cmr-{shard.shard_id}-{product}-{window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.CMR_LPDAAC,
            source_endpoint="/search/granules.json",
            source_product=product,
            processing_tier=tier,
            partition_key=partition_key,
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )

        base_product = product.upper().split(".", 1)[0]
        is_swath = self._mask_mode == "swath_375m" or base_product in _SWATH_GEO_COMPANION
        fire_granules = await self.search_granules(product, bbox, window)
        if not is_swath and tile is not None and _TILE_ID_RE.fullmatch(tile.tile_id):
            target_tile = tile.tile_id.lower()
            fire_granules = [
                g for g in fire_granules if g.tile_id is None or g.tile_id == target_tile
            ]

        if not fire_granules:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit

        with tempfile.TemporaryDirectory(prefix="pyrosync_cmr_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            if not is_swath:
                for idx, granule in enumerate(fire_granules):
                    ext = Path(granule.download_url.split("?", 1)[0]).suffix or ".h5"
                    safe_gid = _safe_token(granule.granule_id)
                    local_tmp = tmp_dir / f"{idx}_{safe_gid}{ext}"
                    _, dl_sha = await self._download_client.stream_to_file(
                        granule.download_url, local_tmp, tokens=1.0
                    )
                    rel_key = (
                        f"cmr/{shard.shard_id}/{product}/{granule.time_start:%Y%m%d}/"
                        f"{safe_gid}{ext}"
                    )
                    blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_tmp)
                    last_audit = IngestionAudit(
                        ingestion_id=f"cmr-{granule.granule_id}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=SourceAPI.CMR_LPDAAC,
                        source_endpoint=granule.download_url.split("?", 1)[0],
                        source_product=product,
                        processing_tier=tier,
                        partition_key=partition_key,
                        payload_checksum_sha256=stored_sha or dl_sha,
                        raw_blob_uri=blob_uri,
                    )
                    decoded = await loop.run_in_executor(
                        self._executor,
                        self._decoder.decode_file,
                        local_tmp,
                        shard,
                        product,
                        last_audit,
                    )
                    lfs.append(decoded)
            else:
                geo_product = _SWATH_GEO_COMPANION.get(base_product, "VNP03IMG")
                geo_granules = await self.search_granules(geo_product, bbox, window)
                geo_by_key = {_pair_key(g.short_name, g.time_start): g for g in geo_granules}
                for idx, fire_g in enumerate(fire_granules):
                    geo_g = geo_by_key.get(_pair_key(fire_g.short_name, fire_g.time_start))
                    if geo_g is None:
                        continue
                    fire_ext = Path(fire_g.download_url.split("?", 1)[0]).suffix or ".nc"
                    geo_ext = Path(geo_g.download_url.split("?", 1)[0]).suffix or ".nc"
                    safe_fire_id = _safe_token(fire_g.granule_id)
                    safe_geo_id = _safe_token(geo_g.granule_id)
                    fire_tmp = tmp_dir / f"{idx}_fire_{safe_fire_id}{fire_ext}"
                    geo_tmp = tmp_dir / f"{idx}_geo_{safe_geo_id}{geo_ext}"

                    _, fire_sha = await self._download_client.stream_to_file(
                        fire_g.download_url, fire_tmp, tokens=1.0
                    )
                    await self._download_client.stream_to_file(
                        geo_g.download_url, geo_tmp, tokens=1.0
                    )
                    fire_key = (
                        f"cmr/{shard.shard_id}/{product}/{fire_g.time_start:%Y%m%d}/"
                        f"{safe_fire_id}{fire_ext}"
                    )
                    geo_key = (
                        f"cmr/{shard.shard_id}/{geo_product}/{geo_g.time_start:%Y%m%d}/"
                        f"{safe_geo_id}{geo_ext}"
                    )
                    blob_uri, stored_sha = self._raw_blob_store.put_file(fire_key, fire_tmp)
                    self._raw_blob_store.put_file(geo_key, geo_tmp)
                    last_audit = IngestionAudit(
                        ingestion_id=f"cmr-{fire_g.granule_id}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=SourceAPI.CMR_LPDAAC,
                        source_endpoint=fire_g.download_url.split("?", 1)[0],
                        source_product=product,
                        processing_tier=tier,
                        partition_key=partition_key,
                        payload_checksum_sha256=stored_sha or fire_sha,
                        raw_blob_uri=blob_uri,
                    )
                    decoded = await loop.run_in_executor(
                        self._executor,
                        self._decoder.decode_swath_pair,
                        fire_tmp,
                        geo_tmp,
                        shard,
                        product,
                        last_audit,
                    )
                    lfs.append(decoded)

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_MASK_PIXELS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit
