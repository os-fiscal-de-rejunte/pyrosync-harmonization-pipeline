"""Global MODIS MPC COG + CMR VIIRS/HDF4 compact mask batch extractor with tile dedup."""

from __future__ import annotations

import asyncio
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from pyrosync.domain.contracts.arrow_schemas import BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import BoundingBox, IngestionAudit
from pyrosync.domain.ports.checkpoints import TileCacheLedgerPort
from pyrosync.domain.ports.extractors import GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import empty_bronze_lazyframe
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.modis_mask_decoder import ModisMaskDecoder
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    parse_tile_id,
    sinusoidal_grid_latlon,
)
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import (
    DEFAULT_CMR_BASE_URL,
    search_cmr_granules,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_MPC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MODIS_PLATFORM: dict[str, str] = {
    "MOD14A1": "terra",
    "MYD14A1": "aqua",
}


def _safe_token(value: str) -> str:
    return _SAFE_TOKEN_RE.sub("_", Path(value).name).strip("._") or "item"


class _TileGranuleBatch:
    """Defers tile_granules COMPLETED commits until all items in a batch succeed."""

    def __init__(self, ledger: TileCacheLedgerPort, tile_id: str, product: str) -> None:
        self._ledger = ledger
        self._tile_id = tile_id
        self._product = product
        self._claimed_dates: list[date] = []
        self._pending: list[tuple[date, str, int]] = []

    def is_completed(self, obs_date: date) -> bool:
        return self._ledger.has_tile_granule(self._tile_id, self._product, obs_date)

    def claim(self, obs_date: date, source_uri: str) -> bool:
        if not self._ledger.claim_tile_granule(
            self._tile_id, self._product, obs_date, source_uri, WorkUnitStatus.IN_PROGRESS
        ):
            return False
        if obs_date not in self._claimed_dates:
            self._claimed_dates.append(obs_date)
        return True

    def stage_completed(self, obs_date: date, sha256: str, row_count: int) -> None:
        self._pending.append((obs_date, sha256, row_count))

    def commit_all(self) -> None:
        for obs_date, sha256, row_count in self._pending:
            self._ledger.mark_tile_granule_status(
                self._tile_id,
                self._product,
                obs_date,
                WorkUnitStatus.COMPLETED,
                sha256=sha256,
                row_count=row_count,
            )

    def fail_all(self) -> None:
        for obs_date in self._claimed_dates:
            self._ledger.mark_tile_granule_status(
                self._tile_id, self._product, obs_date, WorkUnitStatus.FAILED
            )


def _sinusoidal_tile_bbox(tile_id: str) -> BoundingBox:
    h, v = parse_tile_id(tile_id)
    lat_2d, lon_2d, valid = sinusoidal_grid_latlon(h, v, nrows=12, ncols=12)
    if not np.any(valid):
        return BoundingBox(-180.0, -90.0, 180.0, 90.0)
    v_lats = lat_2d[valid]
    v_lons = lon_2d[valid]
    min_lon = max(-180.0, float(v_lons.min()) - 0.5)
    max_lon = min(180.0, float(v_lons.max()) + 0.5)
    min_lat = max(-90.0, float(v_lats.min()) - 0.5)
    max_lat = min(90.0, float(v_lats.max()) + 0.5)
    if min_lon >= max_lon or (max_lon - min_lon) > 180.0:
        min_lon, max_lon = -180.0, 180.0
    if min_lat >= max_lat:
        min_lat, max_lat = -90.0, 90.0
    return BoundingBox(min_lon, min_lat, max_lon, max_lat)


def _search_mpc_stac_live(
    stac_url: str,
    query: dict[str, Any],
) -> list[Mapping[str, Any]]:
    try:
        import planetary_computer
        import pystac_client
    except ImportError as exc:
        raise ConfigurationError(
            "Optional dependencies 'pystac_client' and 'planetary_computer' are required "
            "for MPC STAC MODIS discovery; install via 'pip install .[planetary]'"
        ) from exc

    catalog = pystac_client.Client.open(
        stac_url,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=list(query["collections"]),
        datetime=str(query["datetime"]),
        query={
            "platform": {"eq": str(query["platform"])},
            "modis:horizontal-tile": {"eq": int(query["h"])},
            "modis:vertical-tile": {"eq": int(query["v"])},
        },
    )
    return [item.to_dict() for item in search.items()]


def _extract_asset_href(assets: Mapping[str, Any], candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(k).lower(): v for k, v in assets.items()}
    for name in candidates:
        entry = lower_map.get(name.lower())
        if isinstance(entry, Mapping) and isinstance(entry.get("href"), str):
            return str(entry["href"])
    return None


def _parse_item_date(item: Mapping[str, Any], fallback: date) -> date:
    props = item.get("properties", {})
    if isinstance(props, Mapping):
        for key in ("start_datetime", "datetime"):
            raw = props.get(key)
            if isinstance(raw, str) and len(raw) >= 10:
                return date.fromisoformat(raw[:10])
    return fallback


class CmrGlobalMaskExtractor(GlobalBatchExtractorPort):
    """Extracts global MODIS (MPC COG or CMR HDF4) and CMR VIIRS into compact H3 cells."""

    def __init__(
        self,
        search_client: ResilientHttpClient,
        download_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        tile_ledger: TileCacheLedgerPort,
        lut_store: SinusoidalH3LutStore,
        modis_decoder: ModisMaskDecoder,
        viirs_decoder: Hdf5ViirsDecoder,
        *,
        source_api: SourceAPI = SourceAPI.CMR_LPDAAC,
        mask_source: Literal["mpc_stac", "cmr_hdf4"] = "mpc_stac",
        grid_resolution: int = 6,
        executor: ThreadPoolExecutor | None = None,
        cmr_base_url: str = DEFAULT_CMR_BASE_URL,
        mpc_stac_url: str = DEFAULT_MPC_STAC_URL,
        stac_search_fn: Callable[[dict[str, Any]], Sequence[Mapping[str, Any]]] | None = None,
        public_download_client: ResilientHttpClient | None = None,
    ) -> None:
        self._search_client = search_client
        self._download_client = download_client
        self._public_download_client = public_download_client or download_client
        self._raw_blob_store = raw_blob_store
        self._tile_ledger = tile_ledger
        self._lut_store = lut_store
        self._modis_decoder = modis_decoder
        self._viirs_decoder = viirs_decoder
        self._source_api = source_api
        self._mask_source = mask_source
        self._grid_res = grid_resolution
        self._executor = executor
        self._cmr_base_url = cmr_base_url.rstrip("/")
        self._mpc_stac_url = mpc_stac_url.rstrip("/")
        self._stac_search_fn = stac_search_fn

    @property
    def source_api(self) -> SourceAPI:
        return self._source_api

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Extracts one tile-window unit using tile_granules dedup -> compact Bronze schema."""
        if not unit.tile_id:
            raise ConfigurationError(
                f"CmrGlobalMaskExtractor requires tile_id on GlobalWorkUnit {unit.unit_id}"
            )
        tile_id = unit.tile_id.lower()
        base_product = unit.product.upper().split(".", 1)[0]
        empty_audit = IngestionAudit(
            ingestion_id=f"mask-global-{tile_id}-{unit.product}-{unit.window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=self._source_api,
            source_endpoint=f"/global/{tile_id}/{unit.product}",
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=f"global/{unit.product}/{unit.window.start.isoformat()}/{tile_id}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )

        if self._mask_source == "mpc_stac" and base_product in _MODIS_PLATFORM:
            return await self._extract_mpc_modis_cogs(
                unit, tile_id, base_product, run_id, empty_audit
            )
        return await self._extract_cmr_granules(unit, tile_id, base_product, run_id, empty_audit)

    async def _extract_mpc_modis_cogs(
        self,
        unit: GlobalWorkUnit,
        tile_id: str,
        base_product: str,
        run_id: str,
        empty_audit: IngestionAudit,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        h, v = parse_tile_id(tile_id)
        platform = _MODIS_PLATFORM[base_product]
        dt_range = (
            f"{unit.window.start.isoformat()}T00:00:00Z/{unit.window.end.isoformat()}T23:59:59Z"
        )
        query: dict[str, Any] = {
            "collections": ["modis-14A1-061"],
            "platform": platform,
            "tile_id": tile_id,
            "h": h,
            "v": v,
            "datetime": dt_range,
        }
        loop = asyncio.get_running_loop()
        if self._stac_search_fn is not None:
            items = list(await loop.run_in_executor(self._executor, self._stac_search_fn, query))
        else:
            items = await loop.run_in_executor(
                self._executor, _search_mpc_stac_live, self._mpc_stac_url, query
            )
        if not items:
            return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA), empty_audit

        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        batch = _TileGranuleBatch(self._tile_ledger, tile_id, unit.product)
        with tempfile.TemporaryDirectory(prefix="pyrosync_mpc_cog_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            try:
                for idx, item in enumerate(items):
                    item_date = _parse_item_date(item, unit.window.start)
                    if batch.is_completed(item_date):
                        continue
                    assets = item.get("assets", {})
                    if not isinstance(assets, Mapping):
                        continue
                    fire_href = _extract_asset_href(assets, ("FireMask", "firemask", "fire_mask"))
                    if fire_href is None:
                        continue
                    if not batch.claim(item_date, fire_href.split("?", 1)[0]):
                        continue

                    qa_href = _extract_asset_href(assets, ("QA", "qa"))
                    frp_href = _extract_asset_href(assets, ("MaxFRP", "maxfrp", "max_frp"))
                    item_token = _safe_token(str(item.get("id") or f"item_{idx}"))
                    fire_tmp = tmp_dir / f"{idx}_{item_token}_fire.tif"
                    qa_tmp = tmp_dir / f"{idx}_{item_token}_qa.tif" if qa_href else None
                    frp_tmp = tmp_dir / f"{idx}_{item_token}_frp.tif" if frp_href else None

                    _, dl_sha = await self._public_download_client.stream_to_file(
                        fire_href, fire_tmp, tokens=1.0
                    )
                    if qa_href and qa_tmp is not None:
                        await self._public_download_client.stream_to_file(
                            qa_href, qa_tmp, tokens=1.0
                        )
                    if frp_href and frp_tmp is not None:
                        await self._public_download_client.stream_to_file(
                            frp_href, frp_tmp, tokens=1.0
                        )

                    rel_key = (
                        f"mpc_cog/{tile_id}/{unit.product}/{item_date:%Y%m%d}/{item_token}_fire.tif"
                    )
                    blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, fire_tmp)
                    sha = stored_sha or dl_sha
                    last_audit = IngestionAudit(
                        ingestion_id=f"mpc-{item_token}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=self._source_api,
                        source_endpoint=fire_href.split("?", 1)[0],
                        source_product=unit.product,
                        processing_tier=unit.tier,
                        partition_key=empty_audit.partition_key,
                        payload_checksum_sha256=sha,
                        raw_blob_uri=blob_uri,
                    )
                    decoded = await loop.run_in_executor(
                        self._executor,
                        partial(
                            self._modis_decoder.decode_cog_files,
                            fire_mask_path=fire_tmp,
                            qa_path=qa_tmp,
                            max_frp_path=frp_tmp,
                            tile_id=tile_id,
                            product=unit.product,
                            start_obs_date=item_date,
                            audit=last_audit,
                            target_shards=unit.target_shards,
                        ),
                    )
                    row_count = int(decoded.select(pl.len()).collect(engine="streaming").item())
                    batch.stage_completed(item_date, sha, row_count)
                    lfs.append(decoded)
            except BaseException:
                batch.fail_all()
                raise
        batch.commit_all()

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical_relaxed") if len(lfs) > 1 else lfs[0]
        return combined, last_audit

    async def _extract_cmr_granules(
        self,
        unit: GlobalWorkUnit,
        tile_id: str,
        base_product: str,
        run_id: str,
        empty_audit: IngestionAudit,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        bbox = _sinusoidal_tile_bbox(tile_id)
        granules = await search_cmr_granules(
            self._search_client, self._cmr_base_url, unit.product, bbox, unit.window
        )
        matching = [g for g in granules if g.tile_id is None or g.tile_id == tile_id]
        if not matching:
            return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        batch = _TileGranuleBatch(self._tile_ledger, tile_id, unit.product)

        with tempfile.TemporaryDirectory(prefix="pyrosync_cmr_global_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            try:
                for idx, granule in enumerate(matching):
                    obs_date = granule.time_start.date()
                    if batch.is_completed(obs_date):
                        continue
                    clean_url = granule.download_url.split("?", 1)[0]
                    if not batch.claim(obs_date, clean_url):
                        continue

                    ext = Path(clean_url).suffix or (
                        ".hdf" if base_product in _MODIS_PLATFORM else ".h5"
                    )
                    safe_gid = _safe_token(granule.granule_id)
                    local_tmp = tmp_dir / f"{idx}_{safe_gid}{ext}"
                    _, dl_sha = await self._download_client.stream_to_file(
                        granule.download_url, local_tmp, tokens=1.0
                    )
                    rel_key = (
                        f"cmr_global/{tile_id}/{unit.product}/{obs_date:%Y%m%d}/{safe_gid}{ext}"
                    )
                    blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_tmp)
                    sha = stored_sha or dl_sha
                    last_audit = IngestionAudit(
                        ingestion_id=f"cmr-global-{safe_gid}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=self._source_api,
                        source_endpoint=clean_url,
                        source_product=unit.product,
                        processing_tier=unit.tier,
                        partition_key=empty_audit.partition_key,
                        payload_checksum_sha256=sha,
                        raw_blob_uri=blob_uri,
                    )
                    if base_product in _MODIS_PLATFORM or ext.lower() == ".hdf":
                        decoded = await loop.run_in_executor(
                            self._executor,
                            partial(
                                self._modis_decoder.decode_hdf4_file,
                                blob_path=local_tmp,
                                tile_id=tile_id,
                                product=unit.product,
                                audit=last_audit,
                                obs_date=obs_date,
                                target_shards=unit.target_shards,
                            ),
                        )
                    else:
                        decoded = await loop.run_in_executor(
                            self._executor,
                            partial(
                                self._viirs_decoder.decode_file_compact,
                                blob_path=local_tmp,
                                tile_id=tile_id,
                                product=unit.product,
                                audit=last_audit,
                                lut_store=self._lut_store,
                                grid_resolution=self._grid_res,
                                obs_date=obs_date,
                                target_shards=unit.target_shards,
                            ),
                        )
                    row_count = int(decoded.select(pl.len()).collect(engine="streaming").item())
                    batch.stage_completed(obs_date, sha, row_count)
                    lfs.append(decoded)
            except BaseException:
                batch.fail_all()
                raise
        batch.commit_all()

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical_relaxed") if len(lfs) > 1 else lfs[0]
        return combined, last_audit
