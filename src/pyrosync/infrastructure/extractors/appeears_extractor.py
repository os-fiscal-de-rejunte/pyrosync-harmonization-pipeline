"""NASA AppEEARS async area task extractor with SQLite WAL task recovery and /bundle decode."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import polars as pl
from shapely.geometry import shape

from pyrosync.domain.contracts.arrow_schemas import BRONZE_APPEEARS_ARROW_SCHEMA
from pyrosync.domain.exceptions import AuthenticationError, ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import GlobalWorkUnit, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import (
    BoundingBox,
    DateWindow,
    IngestionAudit,
    SpatialTile,
)
from pyrosync.domain.ports.auth import AuthProviderPort
from pyrosync.domain.ports.checkpoints import CheckpointStorePort, TileCacheLedgerPort
from pyrosync.domain.ports.extractors import DataExtractorPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import empty_bronze_lazyframe
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import GeoTiffAppeearsDecoder
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_APPEEARS_BASE_URL = "https://appeears.earthdatacloud.nasa.gov/api"
_DEFAULT_LAYERS_BY_PRODUCT: dict[str, tuple[str, ...]] = {
    "MCD12Q1.061": ("LC_Type1",),
    "MOD13Q1.061": ("_250m_16_days_NDVI", "_250m_16_days_EVI", "_250m_16_days_VI_Quality"),
    "MYD13Q1.061": ("_250m_16_days_NDVI", "_250m_16_days_EVI", "_250m_16_days_VI_Quality"),
    "VNP13A1.002": ("_500m_16_days_NDVI", "_500m_16_days_EVI", "_500m_16_days_VI_Quality"),
    "MOD44B.061": ("Percent_Tree_Cover",),
    "NASADEM_HGT.001": ("NASADEM_HGT",),
}
_TERMINAL_FAILURE_STATUSES = frozenset({"error", "expired", "failed"})
CONTINENTAL_BBOXES: dict[str, BoundingBox] = {
    "NA": BoundingBox(-170.0, 5.0, -50.0, 84.0),
    "SA": BoundingBox(-82.0, -56.0, -34.0, 13.0),
    "EU": BoundingBox(-25.0, 34.0, 45.0, 72.0),
    "AF": BoundingBox(-18.0, -36.0, 52.0, 38.0),
    "AS": BoundingBox(45.0, 5.0, 180.0, 78.0),
    "OC": BoundingBox(110.0, -48.0, 180.0, -10.0),
}
_T = TypeVar("_T")


def validate_geojson_polygon(label: str, polygon: dict[str, Any]) -> dict[str, Any]:
    """Validates an EPSG:4326 GeoJSON Polygon or MultiPolygon for closed valid rings."""
    raw_coords = polygon.get("coordinates")
    if not isinstance(raw_coords, list) or not raw_coords:
        raise ConfigurationError(f"GeoJSON {label!r} missing coordinates")
    geom_type = str(polygon.get("type", "Polygon"))
    rings = (
        [ring for poly_coords in raw_coords for ring in poly_coords]
        if geom_type == "MultiPolygon"
        else raw_coords
    )
    for ring in rings:
        if not isinstance(ring, list) or len(ring) < 4 or ring[0] != ring[-1]:
            raise ConfigurationError(
                f"GeoJSON {label!r} AOI polygon ring must be closed (EPSG:4326)"
            )
    geom = shape(polygon)
    if not geom.is_valid:
        raise ConfigurationError(f"GeoJSON {label!r} polygon is invalid")
    return polygon


def _validated_epsg4326_polygon(shard: SpatialShardSpec) -> dict[str, Any]:
    boxes = shard.span.split_antimeridian()
    if len(boxes) == 1:
        b = boxes[0]
        poly: dict[str, Any] = {
            "type": "Polygon",
            "coordinates": [
                [
                    [b.west, b.south],
                    [b.east, b.south],
                    [b.east, b.north],
                    [b.west, b.north],
                    [b.west, b.south],
                ]
            ],
        }
        return validate_geojson_polygon(shard.shard_id, poly)
    multi: dict[str, Any] = {
        "type": "MultiPolygon",
        "coordinates": [
            [
                [
                    [b.west, b.south],
                    [b.east, b.south],
                    [b.east, b.north],
                    [b.west, b.north],
                    [b.west, b.south],
                ]
            ]
            for b in boxes
        ],
    }
    return validate_geojson_polygon(shard.shard_id, multi)


def _bbox_to_geojson(label: str, bbox: BoundingBox) -> dict[str, Any]:
    poly: dict[str, Any] = {
        "type": "Polygon",
        "coordinates": [
            [
                [bbox.west, bbox.south],
                [bbox.east, bbox.south],
                [bbox.east, bbox.north],
                [bbox.west, bbox.north],
                [bbox.west, bbox.south],
            ]
        ],
    }
    return validate_geojson_polygon(label, poly)


class AppeearsExtractor(DataExtractorPort, GlobalBatchExtractorPort):
    """Submits, persists, polls, and decodes AppEEARS GeoTIFF area bundles."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        auth_provider: AuthProviderPort,
        checkpoint_store: CheckpointStorePort,
        raw_blob_store: RawBlobStorePort,
        decoder: GeoTiffAppeearsDecoder,
        *,
        tile_ledger: TileCacheLedgerPort | None = None,
        shard_resolution: int = 1,
        executor: ThreadPoolExecutor | None = None,
        base_url: str = DEFAULT_APPEEARS_BASE_URL,
        layers_by_product: dict[str, Sequence[str]] | None = None,
        projection: str = "geographic",
        initial_poll_seconds: float = 15.0,
        max_poll_seconds: float = 120.0,
        max_poll_attempts: int = 120,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        active_task_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._http = http_client
        self._auth = auth_provider
        self._checkpoints = checkpoint_store
        self._raw_blob_store = raw_blob_store
        self._decoder = decoder
        self._tile_ledger = tile_ledger
        self._shard_resolution = shard_resolution
        self._executor = executor
        self._base_url = base_url.rstrip("/")
        self._layers_by_product = layers_by_product or _DEFAULT_LAYERS_BY_PRODUCT
        self._projection = projection
        self._initial_poll_seconds = initial_poll_seconds
        self._max_poll_seconds = max_poll_seconds
        self._max_poll_attempts = max_poll_attempts
        self._sleep_fn = sleep_fn
        self._active_task_semaphore = active_task_semaphore

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.APPEEARS

    async def _with_auth_retry(
        self,
        op: Callable[[dict[str, str]], Awaitable[_T]],
    ) -> _T:
        """Executes an AppEEARS HTTP operation, refreshing the bearer token once on HTTP 401."""
        headers = await self._auth.get_headers()
        try:
            return await op(headers)
        except AuthenticationError as exc:
            if "(401)" not in str(exc):
                raise
            await self._auth.refresh()
            return await op(await self._auth.get_headers())

    async def _poll_until_done(
        self,
        task_name: str,
        task_id: str,
        shard_id: str,
        product: str,
        date_window_str: str,
    ) -> None:
        delay = self._initial_poll_seconds
        for _attempt in range(self._max_poll_attempts):
            status_resp = await self._with_auth_retry(
                lambda hdrs: self._http.get(
                    f"{self._base_url}/task/{task_id}",
                    headers=hdrs,
                    tokens=1.0,
                )
            )
            status = str(status_resp.json().get("status", "")).strip().lower()
            if status == "done":
                self._checkpoints.save_appeears_task(
                    task_name, task_id, shard_id, product, date_window_str, "done"
                )
                return
            if status in _TERMINAL_FAILURE_STATUSES:
                self._checkpoints.save_appeears_task(
                    task_name, task_id, shard_id, product, date_window_str, status
                )
                raise PyroSyncError(f"AppEEARS task {task_id} ended with status {status!r}")
            self._checkpoints.save_appeears_task(
                task_name, task_id, shard_id, product, date_window_str, status or "processing"
            )
            await self._sleep_fn(delay)
            delay = min(self._max_poll_seconds, delay * 2.0)

        raise PyroSyncError(
            f"AppEEARS task {task_id} timed out after {self._max_poll_attempts} poll attempts"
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
        geo_polygon = _validated_epsg4326_polygon(shard)
        date_window_str = f"{window.start.isoformat()}..{window.end.isoformat()}"
        partition_key = f"shard_id={shard.shard_id}/year={window.start.year}"
        task_name = f"{shard.shard_id}__{product}__{window.start:%Y%m%d}_{window.end:%Y%m%d}"
        resolved_layers = list(self._layers_by_product.get(product, (product.split(".", 1)[0],)))

        async def _submit_and_poll() -> str:
            existing = self._checkpoints.get_appeears_task(task_name)
            if (
                existing is not None
                and existing[1].strip().lower() not in _TERMINAL_FAILURE_STATUSES
            ):
                task_id = existing[0]
            else:
                submit_payload = {
                    "task_type": "area",
                    "task_name": task_name,
                    "params": {
                        "dates": [
                            {
                                "startDate": window.start.strftime("%m-%d-%Y"),
                                "endDate": window.end.strftime("%m-%d-%Y"),
                            }
                        ],
                        "layers": [{"product": product, "layer": lyr} for lyr in resolved_layers],
                        "output": {
                            "format": {"type": "geotiff"},
                            "projection": self._projection,
                        },
                        "geo": {
                            "type": "FeatureCollection",
                            "features": [
                                {"type": "Feature", "geometry": geo_polygon, "properties": {}}
                            ],
                        },
                    },
                }
                submit_resp = await self._with_auth_retry(
                    lambda hdrs: self._http.post(
                        f"{self._base_url}/task",
                        json=submit_payload,
                        headers=hdrs,
                        tokens=1.0,
                    )
                )
                task_id = str(submit_resp.json()["task_id"])
                # Persist task_id immediately before polling so crashes never re-submit duplicates
                self._checkpoints.save_appeears_task(
                    task_name, task_id, shard.shard_id, product, date_window_str, "submitted"
                )

            await self._poll_until_done(
                task_name, task_id, shard.shard_id, product, date_window_str
            )
            return task_id

        if self._active_task_semaphore is not None:
            async with self._active_task_semaphore:
                task_id = await _submit_and_poll()
        else:
            task_id = await _submit_and_poll()

        bundle_resp = await self._with_auth_retry(
            lambda hdrs: self._http.get(
                f"{self._base_url}/bundle/{task_id}", headers=hdrs, tokens=1.0
            )
        )
        raw_files = bundle_resp.json().get("files", [])
        tif_entries = [
            f
            for f in raw_files
            if isinstance(f, dict)
            and str(f.get("file_name", "")).lower().endswith((".tif", ".tiff"))
        ]

        empty_audit = IngestionAudit(
            ingestion_id=f"appeears-{task_id}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.APPEEARS,
            source_endpoint=f"/bundle/{task_id}",
            source_product=product,
            processing_tier=tier,
            partition_key=partition_key,
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        if not tif_entries:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit

        with tempfile.TemporaryDirectory(prefix="pyrosync_appeears_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for entry in tif_entries:
                file_id = str(entry["file_id"])
                file_name = Path(str(entry["file_name"])).name
                local_tif = tmp_dir / file_name

                async def _download_tif(
                    hdrs: dict[str, str],
                    fid: str = file_id,
                    dst: Path = local_tif,
                ) -> tuple[Path, str]:
                    return await self._http.stream_to_file(
                        f"{self._base_url}/bundle/{task_id}/{fid}",
                        dst,
                        headers=hdrs,
                        tokens=1.0,
                    )

                _, dl_sha = await self._with_auth_retry(_download_tif)
                rel_key = f"appeears/{shard.shard_id}/{product}/{task_id}/{file_name}"
                blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_tif)
                last_audit = IngestionAudit(
                    ingestion_id=f"appeears-{task_id}-{file_id}-{run_id}",
                    ingested_at_utc=datetime.now(UTC),
                    source_api=SourceAPI.APPEEARS,
                    source_endpoint=f"/bundle/{task_id}/{file_id}",
                    source_product=product,
                    processing_tier=tier,
                    partition_key=partition_key,
                    payload_checksum_sha256=stored_sha or dl_sha,
                    raw_blob_uri=blob_uri,
                )
                decoded = await loop.run_in_executor(
                    self._executor,
                    self._decoder.decode_file,
                    local_tif,
                    shard,
                    product,
                    last_audit,
                )
                lfs.append(decoded)

        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Executes continental annual AppEEARS task with (continent, year, product) resume."""
        continent = (unit.tile_id or "SA").upper()
        bbox = CONTINENTAL_BBOXES.get(continent)
        if bbox is None:
            raise ConfigurationError(f"Unknown continental AppEEARS zone: {continent!r}")
        geo_polygon = _bbox_to_geojson(continent, bbox)
        target_year = unit.window.start.year
        date_window_str = f"{unit.window.start.isoformat()}..{unit.window.end.isoformat()}"
        partition_key = f"global/{unit.product}/{target_year}/{continent}"
        task_name = f"cont_{continent}__{unit.product}__{target_year}"
        resolved_layers = list(
            self._layers_by_product.get(unit.product, (unit.product.split(".", 1)[0],))
        )

        def _get_existing_task() -> tuple[str, str] | None:
            if self._tile_ledger is not None:
                return self._tile_ledger.get_continental_appeears_task(
                    continent, target_year, unit.product
                )
            return self._checkpoints.get_appeears_task(task_name)

        def _save_task(tid: str, status: str) -> None:
            if self._tile_ledger is not None:
                self._tile_ledger.save_continental_appeears_task(
                    continent, target_year, unit.product, tid, status
                )
            else:
                self._checkpoints.save_appeears_task(
                    task_name, tid, continent, unit.product, date_window_str, status
                )

        async def _submit_and_poll_cont() -> str:
            existing = _get_existing_task()
            if (
                existing is not None
                and existing[1].strip().lower() not in _TERMINAL_FAILURE_STATUSES
            ):
                task_id = existing[0]
                if existing[1].strip().lower() == "done":
                    return task_id
            else:
                submit_payload = {
                    "task_type": "area",
                    "task_name": task_name,
                    "params": {
                        "dates": [
                            {
                                "startDate": unit.window.start.strftime("%m-%d-%Y"),
                                "endDate": unit.window.end.strftime("%m-%d-%Y"),
                            }
                        ],
                        "layers": [
                            {"product": unit.product, "layer": lyr} for lyr in resolved_layers
                        ],
                        "output": {
                            "format": {"type": "geotiff"},
                            "projection": self._projection,
                        },
                        "geo": {
                            "type": "FeatureCollection",
                            "features": [
                                {"type": "Feature", "geometry": geo_polygon, "properties": {}}
                            ],
                        },
                    },
                }
                submit_resp = await self._with_auth_retry(
                    lambda hdrs: self._http.post(
                        f"{self._base_url}/task", json=submit_payload, headers=hdrs, tokens=1.0
                    )
                )
                task_id = str(submit_resp.json()["task_id"])
                _save_task(task_id, "submitted")

            delay = self._initial_poll_seconds
            for _attempt in range(self._max_poll_attempts):
                status_resp = await self._with_auth_retry(
                    lambda hdrs: self._http.get(
                        f"{self._base_url}/task/{task_id}", headers=hdrs, tokens=1.0
                    )
                )
                status = str(status_resp.json().get("status", "")).strip().lower()
                _save_task(task_id, status or "processing")
                if status == "done":
                    return task_id
                if status in _TERMINAL_FAILURE_STATUSES:
                    raise PyroSyncError(f"AppEEARS task {task_id} ended with status {status!r}")
                await self._sleep_fn(delay)
                delay = min(self._max_poll_seconds, delay * 2.0)
            raise PyroSyncError(
                f"AppEEARS task {task_id} timed out after {self._max_poll_attempts} attempts"
            )

        if self._active_task_semaphore is not None:
            async with self._active_task_semaphore:
                task_id = await _submit_and_poll_cont()
        else:
            task_id = await _submit_and_poll_cont()

        bundle_resp = await self._with_auth_retry(
            lambda hdrs: self._http.get(
                f"{self._base_url}/bundle/{task_id}", headers=hdrs, tokens=1.0
            )
        )
        raw_files = bundle_resp.json().get("files", [])
        tif_entries = [
            f
            for f in raw_files
            if isinstance(f, dict)
            and str(f.get("file_name", "")).lower().endswith((".tif", ".tiff"))
        ]
        empty_audit = IngestionAudit(
            ingestion_id=f"appeears-cont-{task_id}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.APPEEARS,
            source_endpoint=f"/bundle/{task_id}",
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=partition_key,
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        if not tif_entries:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        with tempfile.TemporaryDirectory(prefix="pyrosync_appeears_cont_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for entry in tif_entries:
                file_id = str(entry["file_id"])
                file_name = Path(str(entry["file_name"])).name
                local_tif = tmp_dir / file_name

                async def _download_tif(
                    hdrs: dict[str, str],
                    fid: str = file_id,
                    dst: Path = local_tif,
                ) -> tuple[Path, str]:
                    return await self._http.stream_to_file(
                        f"{self._base_url}/bundle/{task_id}/{fid}", dst, headers=hdrs, tokens=1.0
                    )

                _, dl_sha = await self._with_auth_retry(_download_tif)
                rel_key = f"appeears_continental/{continent}/{unit.product}/{task_id}/{file_name}"
                blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_tif)
                last_audit = IngestionAudit(
                    ingestion_id=f"appeears-cont-{task_id}-{file_id}-{run_id}",
                    ingested_at_utc=datetime.now(UTC),
                    source_api=SourceAPI.APPEEARS,
                    source_endpoint=f"/bundle/{task_id}/{file_id}",
                    source_product=unit.product,
                    processing_tier=unit.tier,
                    partition_key=partition_key,
                    payload_checksum_sha256=stored_sha or dl_sha,
                    raw_blob_uri=blob_uri,
                )
                decoded = await loop.run_in_executor(
                    self._executor,
                    partial(
                        self._decoder.decode_file_global,
                        local_tif,
                        unit.product,
                        last_audit,
                        target_year=target_year,
                        lc_source_year=target_year,
                        shard_resolution=self._shard_resolution,
                        target_shards=unit.target_shards,
                    ),
                )
                lfs.append(decoded)

        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit
