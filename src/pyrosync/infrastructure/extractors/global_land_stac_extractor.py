"""Microsoft Planetary Computer COG + CMR Sinusoidal global land extractor (LUT-mapped)."""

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
import polars_h3 as plh3
import rasterio
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_APPEEARS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI, WorkUnitStatus
from pyrosync.domain.models.value_objects import DateWindow, IngestionAudit
from pyrosync.domain.ports.checkpoints import TileCacheLedgerPort
from pyrosync.domain.ports.extractors import GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
)
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    parse_tile_id,
)
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import (
    DEFAULT_MPC_STAC_URL,
    _extract_asset_href,
    _parse_item_date,
    _safe_token,
    _sinusoidal_tile_bbox,
)
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import (
    DEFAULT_CMR_BASE_URL,
    search_cmr_granules,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

_LAND_COLLECTION_BY_PRODUCT: dict[str, tuple[str, tuple[str, ...], bool]] = {
    "MCD12Q1": ("modis-12Q1-061", ("LC_Type1",), True),
    "MOD12Q1": ("modis-12Q1-061", ("LC_Type1",), True),
    "MOD13Q1": (
        "modis-13Q1-061",
        ("_250m_16_days_NDVI", "_250m_16_days_EVI", "_250m_16_days_VI_Quality"),
        False,
    ),
    "MYD13Q1": (
        "modis-13Q1-061",
        ("_250m_16_days_NDVI", "_250m_16_days_EVI", "_250m_16_days_VI_Quality"),
        False,
    ),
}
_CATEGORICAL_LAYERS = frozenset({"LC_Type1", "_250m_16_days_VI_Quality"})
_VI_SCALED_LAYERS = frozenset({"_250m_16_days_NDVI", "_250m_16_days_EVI"})


def _search_mpc_land_stac_live(
    stac_url: str,
    query: dict[str, Any],
) -> list[Mapping[str, Any]]:
    try:
        import planetary_computer
        import pystac_client
    except ImportError as exc:
        raise ConfigurationError(
            "Optional dependencies 'pystac_client' and 'planetary_computer' are required "
            "for MPC STAC land ingestion; install via 'pip install .[planetary]'"
        ) from exc

    catalog = pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=list(query["collections"]),
        datetime=str(query["datetime"]),
        query={
            "modis:horizontal-tile": {"eq": int(query["h"])},
            "modis:vertical-tile": {"eq": int(query["v"])},
        },
    )
    return [item.to_dict() for item in search.items()]


def _normalize_sds_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _scale_modis_land_array(
    raw: NDArray[Any],
    *,
    layer_name: str,
    nodata: float | None,
    scale: float,
    offset: float,
) -> NDArray[np.float64]:
    arr = raw.astype(np.float64)
    if nodata is not None and not np.isnan(nodata):
        arr = np.where(raw == nodata, np.nan, arr)
    if layer_name in _VI_SCALED_LAYERS and scale > 1.0:
        return np.where((arr < -2000.0) | (arr > 10000.0), np.nan, (arr - offset) / scale)
    if scale != 1.0 or offset != 0.0:
        return arr * scale + offset
    if layer_name in _VI_SCALED_LAYERS and (
        np.issubdtype(raw.dtype, np.integer)
        or (bool(np.any(np.isfinite(arr))) and float(np.nanmax(np.abs(arr))) > 2.0)
    ):
        return np.where((arr < -2000.0) | (arr > 10000.0), np.nan, arr * 0.0001)
    return arr


def _bin_sinusoidal_array_to_bronze(
    arr: NDArray[np.float64],
    *,
    tile_id: str,
    product: str,
    layer_name: str,
    obs_date: date,
    target_year: int,
    lc_source_year: int,
    lut_store: SinusoidalH3LutStore,
    grid_resolution: int,
    target_shards: Sequence[str],
    audit: IngestionAudit,
) -> pl.LazyFrame:
    h, v = parse_tile_id(tile_id)
    nrows, ncols = int(arr.shape[0]), int(arr.shape[1])
    lut_lf = lut_store.scan_or_build(h, v, nrows, ncols, grid_res=grid_resolution)
    if target_shards:
        lut_lf = lut_lf.filter(pl.col("shard_id").is_in(list(target_shards)))
    lut_df = lut_lf.select(["pixel_idx", "h3_cell_sk", "shard_id"]).collect()
    if lut_df.is_empty():
        return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

    px_idx = lut_df["pixel_idx"].to_numpy()
    vals = arr.ravel()[px_idx].astype(np.float32)
    df = pl.DataFrame(
        {
            "shard_id": lut_df["shard_id"],
            "h3_cell_sk": lut_df["h3_cell_sk"],
            "value_raw": pl.Series(vals, dtype=pl.Float32).fill_nan(None),
        }
    ).filter(pl.col("value_raw").is_not_null())
    if df.is_empty():
        return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

    val_agg = (
        pl.col("value_raw").mode().first().cast(pl.Float32).alias("value_raw")
        if layer_name in _CATEGORICAL_LAYERS
        else pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw")
    )
    grouped = (
        df.lazy()
        .group_by(["shard_id", "h3_cell_sk"])
        .agg(val_agg)
        .with_columns(
            pl.lit(target_year).cast(pl.Int16).alias("year"),
            pl.lit(lc_source_year).cast(pl.Int16).alias("lc_source_year"),
            plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index"),
            pl.lit(obs_date).cast(pl.Date).alias("obs_date"),
            pl.lit(product).cast(pl.Utf8).alias("product_id"),
            pl.lit(layer_name).cast(pl.Utf8).alias("layer_name"),
            pl.lit(None, dtype=pl.Float32).alias("slope_deg_raw"),
            pl.lit(None, dtype=pl.Float32).alias("aspect_deg_raw"),
        )
    )
    return attach_audit_and_align(grouped, audit, BRONZE_APPEEARS_ARROW_SCHEMA)


def _decode_sinusoidal_land_cog_sync(
    *,
    cog_path: Path,
    tile_id: str,
    product: str,
    layer_name: str,
    obs_date: date,
    target_year: int,
    lc_source_year: int,
    lut_store: SinusoidalH3LutStore,
    grid_resolution: int,
    target_shards: Sequence[str],
    audit: IngestionAudit,
) -> pl.LazyFrame:
    with rasterio.open(cog_path) as src:
        raw = src.read(1)
        scale = float(src.scales[0]) if src.scales else 1.0
        offset = float(src.offsets[0]) if src.offsets else 0.0
        arr = _scale_modis_land_array(
            raw, layer_name=layer_name, nodata=src.nodata, scale=scale, offset=offset
        )
    return _bin_sinusoidal_array_to_bronze(
        arr,
        tile_id=tile_id,
        product=product,
        layer_name=layer_name,
        obs_date=obs_date,
        target_year=target_year,
        lc_source_year=lc_source_year,
        lut_store=lut_store,
        grid_resolution=grid_resolution,
        target_shards=target_shards,
        audit=audit,
    )


def _decode_sinusoidal_land_hdf4_sync(
    *,
    hdf_path: Path,
    tile_id: str,
    product: str,
    candidate_layers: Sequence[str],
    obs_date: date,
    target_year: int,
    lc_source_year: int,
    lut_store: SinusoidalH3LutStore,
    grid_resolution: int,
    target_shards: Sequence[str],
    audit: IngestionAudit,
) -> list[pl.LazyFrame]:
    try:
        from pyhdf.SD import SD, SDC
    except ImportError as exc:
        raise ConfigurationError(
            "Optional dependency 'pyhdf' is required for CMR Sinusoidal HDF4 land decoding; "
            "install via 'pip install .[hdf4]'"
        ) from exc

    sd = SD(str(hdf_path), SDC.READ)
    decoded_layers: list[pl.LazyFrame] = []
    try:
        sds_by_norm = {_normalize_sds_name(str(name)): str(name) for name in sd.datasets()}
        for layer_name in candidate_layers:
            sds_key = sds_by_norm.get(_normalize_sds_name(layer_name))
            if sds_key is None:
                continue
            sds = sd.select(sds_key)
            raw = np.asarray(sds.get())
            attrs = sds.attributes() if hasattr(sds, "attributes") else {}
            raw_fill = attrs.get("_FillValue")
            nodata = float(raw_fill) if isinstance(raw_fill, (int, float)) else None
            scale = float(attrs.get("scale_factor", 1.0))
            offset = float(attrs.get("add_offset", 0.0))
            arr = _scale_modis_land_array(
                raw, layer_name=layer_name, nodata=nodata, scale=scale, offset=offset
            )
            decoded_layers.append(
                _bin_sinusoidal_array_to_bronze(
                    arr,
                    tile_id=tile_id,
                    product=product,
                    layer_name=layer_name,
                    obs_date=obs_date,
                    target_year=target_year,
                    lc_source_year=lc_source_year,
                    lut_store=lut_store,
                    grid_resolution=grid_resolution,
                    target_shards=target_shards,
                    audit=audit,
                )
            )
    finally:
        sd.end()
    return decoded_layers


class GlobalLandStacExtractor(GlobalBatchExtractorPort):
    """Global MODIS MCD12Q1/MOD13Q1 land extractor via MPC COGs or CMR HDF4 granules."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        tile_ledger: TileCacheLedgerPort,
        lut_store: SinusoidalH3LutStore,
        *,
        land_source: Literal["mpc_cog", "cmr_sinusoidal"] = "mpc_cog",
        grid_resolution: int = 6,
        max_prior_year_lookback: int = 2,
        executor: ThreadPoolExecutor | None = None,
        mpc_stac_url: str = DEFAULT_MPC_STAC_URL,
        cmr_base_url: str = DEFAULT_CMR_BASE_URL,
        stac_search_fn: Callable[[dict[str, Any]], Sequence[Mapping[str, Any]]] | None = None,
        download_client: ResilientHttpClient | None = None,
    ) -> None:
        self._http = http_client
        self._download_client = download_client or http_client
        self._raw_blob_store = raw_blob_store
        self._tile_ledger = tile_ledger
        self._lut_store = lut_store
        self._land_source = land_source
        self._grid_res = grid_resolution
        self._max_prior_year_lookback = max_prior_year_lookback
        self._executor = executor
        self._mpc_stac_url = mpc_stac_url.rstrip("/")
        self._cmr_base_url = cmr_base_url.rstrip("/")
        self._stac_search_fn = stac_search_fn

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.APPEEARS

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Extracts Sinusoidal tile-window land cover or VI onto Bronze AppEEARS schema."""
        if not unit.tile_id:
            raise ConfigurationError(
                f"GlobalLandStacExtractor requires tile_id on GlobalWorkUnit {unit.unit_id}"
            )
        tile_id = unit.tile_id.lower()
        base = unit.product.upper().split(".", 1)[0]
        collection, candidate_layers, is_annual_lc = _LAND_COLLECTION_BY_PRODUCT.get(
            base, ("modis-13Q1-061", ("_250m_16_days_NDVI",), False)
        )
        empty_audit = IngestionAudit(
            ingestion_id=f"land-stac-{tile_id}-{unit.product}-{unit.window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.APPEEARS,
            source_endpoint=f"/stac/{collection}/{tile_id}",
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=f"global/{unit.product}/{unit.window.start.year}/{tile_id}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        if self._land_source == "cmr_sinusoidal":
            return await self._extract_cmr_sinusoidal(
                unit=unit,
                tile_id=tile_id,
                candidate_layers=candidate_layers,
                is_annual_lc=is_annual_lc,
                run_id=run_id,
                empty_audit=empty_audit,
            )

        h, v = parse_tile_id(tile_id)
        loop = asyncio.get_running_loop()
        target_year = unit.window.start.year
        resolved_lc_year = target_year
        items: list[Mapping[str, Any]] = []

        if is_annual_lc:
            min_yr = max(2000, target_year - self._max_prior_year_lookback)
            for cand_year in range(target_year, min_yr - 1, -1):
                query = {
                    "collections": [collection],
                    "tile_id": tile_id,
                    "h": h,
                    "v": v,
                    "datetime": f"{cand_year}-01-01T00:00:00Z/{cand_year}-12-31T23:59:59Z",
                }
                found = await self._run_stac_search(loop, query)
                if found:
                    items = list(found)
                    resolved_lc_year = cand_year
                    break
        else:
            dt_range = (
                f"{unit.window.start.isoformat()}T00:00:00Z/{unit.window.end.isoformat()}T23:59:59Z"
            )
            query = {
                "collections": [collection],
                "tile_id": tile_id,
                "h": h,
                "v": v,
                "datetime": dt_range,
            }
            items = list(await self._run_stac_search(loop, query))

        if not items:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), empty_audit

        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        with tempfile.TemporaryDirectory(prefix="pyrosync_land_stac_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, item in enumerate(items):
                item_date = _parse_item_date(item, unit.window.start)
                obs_date = (
                    date(target_year, 1, 1)
                    if (is_annual_lc and resolved_lc_year != target_year)
                    else item_date
                )
                ledger_date = date(target_year, 1, 1) if is_annual_lc else item_date
                if self._tile_ledger.has_tile_granule(tile_id, unit.product, ledger_date):
                    continue
                assets = item.get("assets", {})
                if not isinstance(assets, Mapping):
                    continue
                item_token = _safe_token(str(item.get("id") or f"item_{idx}"))
                claimed = False
                item_row_count = 0
                try:
                    for layer_name in candidate_layers:
                        href = _extract_asset_href(assets, (layer_name,))
                        if href is None:
                            continue
                        if not claimed:
                            if not self._tile_ledger.claim_tile_granule(
                                tile_id,
                                unit.product,
                                ledger_date,
                                href.split("?", 1)[0],
                                WorkUnitStatus.IN_PROGRESS,
                            ):
                                break
                            claimed = True

                        local_tif = tmp_dir / f"{idx}_{item_token}_{layer_name}.tif"
                        _, dl_sha = await self._download_client.stream_to_file(
                            href, local_tif, tokens=1.0
                        )
                        rel_key = (
                            f"mpc_land/{tile_id}/{unit.product}/{item_date:%Y%m%d}/"
                            f"{item_token}_{layer_name}.tif"
                        )
                        blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_tif)
                        last_audit = IngestionAudit(
                            ingestion_id=f"land-{item_token}-{layer_name}-{run_id}",
                            ingested_at_utc=datetime.now(UTC),
                            source_api=SourceAPI.APPEEARS,
                            source_endpoint=href.split("?", 1)[0],
                            source_product=unit.product,
                            processing_tier=unit.tier,
                            partition_key=empty_audit.partition_key,
                            payload_checksum_sha256=stored_sha or dl_sha,
                            raw_blob_uri=blob_uri,
                        )
                        decoded = await loop.run_in_executor(
                            self._executor,
                            partial(
                                _decode_sinusoidal_land_cog_sync,
                                cog_path=local_tif,
                                tile_id=tile_id,
                                product=unit.product,
                                layer_name=layer_name,
                                obs_date=obs_date,
                                target_year=target_year,
                                lc_source_year=resolved_lc_year,
                                lut_store=self._lut_store,
                                grid_resolution=self._grid_res,
                                target_shards=unit.target_shards,
                                audit=last_audit,
                            ),
                        )
                        item_row_count += int(
                            decoded.select(pl.len()).collect(engine="streaming").item()
                        )
                        lfs.append(decoded)
                    if claimed:
                        self._tile_ledger.mark_tile_granule_status(
                            tile_id,
                            unit.product,
                            ledger_date,
                            WorkUnitStatus.COMPLETED,
                            sha256=last_audit.payload_checksum_sha256,
                            row_count=item_row_count,
                        )
                except Exception:
                    if claimed:
                        self._tile_ledger.mark_tile_granule_status(
                            tile_id, unit.product, ledger_date, WorkUnitStatus.FAILED
                        )
                    raise

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit

    async def _extract_cmr_sinusoidal(
        self,
        *,
        unit: GlobalWorkUnit,
        tile_id: str,
        candidate_layers: Sequence[str],
        is_annual_lc: bool,
        run_id: str,
        empty_audit: IngestionAudit,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        bbox = _sinusoidal_tile_bbox(tile_id)
        target_year = unit.window.start.year
        resolved_lc_year = target_year
        matching = []

        if is_annual_lc:
            min_yr = max(2000, target_year - self._max_prior_year_lookback)
            for cand_year in range(target_year, min_yr - 1, -1):
                win = DateWindow(date(cand_year, 1, 1), date(cand_year, 12, 31))
                granules = await search_cmr_granules(
                    self._http, self._cmr_base_url, unit.product, bbox, win
                )
                found = [g for g in granules if g.tile_id is None or g.tile_id == tile_id]
                if found:
                    matching = found
                    resolved_lc_year = cand_year
                    break
        else:
            granules = await search_cmr_granules(
                self._http, self._cmr_base_url, unit.product, bbox, unit.window
            )
            matching = [g for g in granules if g.tile_id is None or g.tile_id == tile_id]

        if not matching:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        with tempfile.TemporaryDirectory(prefix="pyrosync_land_cmr_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, granule in enumerate(matching):
                granule_date = granule.time_start.date()
                obs_date = (
                    date(target_year, 1, 1)
                    if (is_annual_lc and resolved_lc_year != target_year)
                    else granule_date
                )
                ledger_date = date(target_year, 1, 1) if is_annual_lc else granule_date
                if self._tile_ledger.has_tile_granule(tile_id, unit.product, ledger_date):
                    continue
                clean_url = granule.download_url.split("?", 1)[0]
                if not self._tile_ledger.claim_tile_granule(
                    tile_id, unit.product, ledger_date, clean_url, WorkUnitStatus.IN_PROGRESS
                ):
                    continue
                safe_gid = _safe_token(granule.granule_id)
                local_hdf = tmp_dir / f"{idx}_{safe_gid}.hdf"
                try:
                    _, dl_sha = await self._download_client.stream_to_file(
                        granule.download_url, local_hdf, tokens=1.0
                    )
                    rel_key = (
                        f"cmr_land/{tile_id}/{unit.product}/{granule_date:%Y%m%d}/{safe_gid}.hdf"
                    )
                    blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_hdf)
                    sha = stored_sha or dl_sha
                    last_audit = IngestionAudit(
                        ingestion_id=f"cmr-land-{safe_gid}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=SourceAPI.APPEEARS,
                        source_endpoint=clean_url,
                        source_product=unit.product,
                        processing_tier=unit.tier,
                        partition_key=empty_audit.partition_key,
                        payload_checksum_sha256=sha,
                        raw_blob_uri=blob_uri,
                    )
                    decoded_layers = await loop.run_in_executor(
                        self._executor,
                        partial(
                            _decode_sinusoidal_land_hdf4_sync,
                            hdf_path=local_hdf,
                            tile_id=tile_id,
                            product=unit.product,
                            candidate_layers=candidate_layers,
                            obs_date=obs_date,
                            target_year=target_year,
                            lc_source_year=resolved_lc_year,
                            lut_store=self._lut_store,
                            grid_resolution=self._grid_res,
                            target_shards=unit.target_shards,
                            audit=last_audit,
                        ),
                    )
                    item_row_count = 0
                    for decoded in decoded_layers:
                        item_row_count += int(
                            decoded.select(pl.len()).collect(engine="streaming").item()
                        )
                        lfs.append(decoded)
                    self._tile_ledger.mark_tile_granule_status(
                        tile_id,
                        unit.product,
                        ledger_date,
                        WorkUnitStatus.COMPLETED,
                        sha256=sha,
                        row_count=item_row_count,
                    )
                except Exception:
                    self._tile_ledger.mark_tile_granule_status(
                        tile_id, unit.product, ledger_date, WorkUnitStatus.FAILED
                    )
                    raise

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit

    async def _run_stac_search(
        self,
        loop: asyncio.AbstractEventLoop,
        query: dict[str, Any],
    ) -> Sequence[Mapping[str, Any]]:
        if self._stac_search_fn is not None:
            return await loop.run_in_executor(self._executor, self._stac_search_fn, query)
        return await loop.run_in_executor(
            self._executor, partial(_search_mpc_land_stac_live, self._mpc_stac_url), query
        )
