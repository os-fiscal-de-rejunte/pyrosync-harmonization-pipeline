"""CMR MODIS MOD44B.061 HDF4 annual percent tree cover fallback extractor (pyhdf)."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import polars_h3 as plh3

from pyrosync.domain.contracts.arrow_schemas import BRONZE_APPEEARS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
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
    _safe_token,
    _sinusoidal_tile_bbox,
)
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import (
    DEFAULT_CMR_BASE_URL,
    search_cmr_granules,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_MOD44B_PRODUCT = "MOD44B.061"


def _decode_mod44b_hdf4_sync(
    *,
    hdf_path: Path,
    tile_id: str,
    product: str,
    obs_date: date,
    target_year: int,
    lc_source_year: int,
    lut_store: SinusoidalH3LutStore,
    grid_resolution: int,
    target_shards: Sequence[str],
    audit: IngestionAudit,
) -> pl.LazyFrame:
    try:
        from pyhdf.SD import SD, SDC
    except ImportError as exc:
        raise ConfigurationError(
            "Optional dependency 'pyhdf' is required for CMR MOD44B HDF4 decoding; "
            "install via 'pip install .[hdf4]'"
        ) from exc

    sd = SD(str(hdf_path), SDC.READ)
    try:
        datasets = {name.lower(): name for name in sd.datasets()}
        ptc_key = datasets.get("percent_tree_cover")
        if ptc_key is None:
            raise PyroSyncError(f"Missing Percent_Tree_Cover SDS in MODIS HDF4 file {hdf_path}")
        raw_arr = np.asarray(sd.select(ptc_key).get())
    finally:
        sd.end()

    # Valid MOD44B Percent_Tree_Cover is [0, 100]; 200 water / 253 fill excluded
    valid_vals = np.where((raw_arr >= 0) & (raw_arr <= 100), raw_arr.astype(np.float32), np.nan)
    nrows, ncols = int(valid_vals.shape[0]), int(valid_vals.shape[1])
    h, v = parse_tile_id(tile_id)
    lut_lf = lut_store.scan_or_build(h, v, nrows, ncols, grid_res=grid_resolution)
    if target_shards:
        lut_lf = lut_lf.filter(pl.col("shard_id").is_in(list(target_shards)))
    lut_df = lut_lf.select(["pixel_idx", "h3_cell_sk", "shard_id"]).collect()
    if lut_df.is_empty():
        return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

    px_idx = lut_df["pixel_idx"].to_numpy()
    df = pl.DataFrame(
        {
            "shard_id": lut_df["shard_id"],
            "h3_cell_sk": lut_df["h3_cell_sk"],
            "value_raw": pl.Series(valid_vals.ravel()[px_idx], dtype=pl.Float32).fill_nan(None),
        }
    ).filter(pl.col("value_raw").is_not_null())
    if df.is_empty():
        return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA)

    grouped = (
        df.lazy()
        .group_by(["shard_id", "h3_cell_sk"])
        .agg(pl.col("value_raw").mean().cast(pl.Float32).alias("value_raw"))
        .with_columns(
            pl.lit(target_year).cast(pl.Int16).alias("year"),
            pl.lit(lc_source_year).cast(pl.Int16).alias("lc_source_year"),
            plh3.int_to_str("h3_cell_sk").cast(pl.Utf8).alias("h3_index"),
            pl.lit(obs_date).cast(pl.Date).alias("obs_date"),
            pl.lit(product).cast(pl.Utf8).alias("product_id"),
            pl.lit("Percent_Tree_Cover").cast(pl.Utf8).alias("layer_name"),
            pl.lit(None, dtype=pl.Float32).alias("slope_deg_raw"),
            pl.lit(None, dtype=pl.Float32).alias("aspect_deg_raw"),
        )
    )
    return attach_audit_and_align(grouped, audit, BRONZE_APPEEARS_ARROW_SCHEMA)


class CmrMod44bExtractor(GlobalBatchExtractorPort):
    """Extracts MODIS MOD44B.061 HDF4 annual percent tree cover granules via CMR."""

    def __init__(
        self,
        search_client: ResilientHttpClient,
        download_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        tile_ledger: TileCacheLedgerPort,
        lut_store: SinusoidalH3LutStore,
        *,
        grid_resolution: int = 6,
        max_prior_year_lookback: int = 2,
        executor: ThreadPoolExecutor | None = None,
        cmr_base_url: str = DEFAULT_CMR_BASE_URL,
    ) -> None:
        self._search_client = search_client
        self._download_client = download_client
        self._raw_blob_store = raw_blob_store
        self._tile_ledger = tile_ledger
        self._lut_store = lut_store
        self._grid_res = grid_resolution
        self._max_prior_year_lookback = max_prior_year_lookback
        self._executor = executor
        self._cmr_base_url = cmr_base_url.rstrip("/")

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.APPEEARS

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Discovers MOD44B.061 HDF4 via CMR (causal prior-year fallback) and decodes."""
        if not unit.tile_id:
            raise ConfigurationError(
                f"CmrMod44bExtractor requires tile_id on GlobalWorkUnit {unit.unit_id}"
            )
        tile_id = unit.tile_id.lower()
        target_year = unit.window.start.year
        product = unit.product or DEFAULT_MOD44B_PRODUCT
        empty_audit = IngestionAudit(
            ingestion_id=f"cmr-mod44b-{tile_id}-{target_year}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.APPEEARS,
            source_endpoint=f"/search/granules.json?short_name={product}",
            source_product=product,
            processing_tier=unit.tier,
            partition_key=f"global/{product}/{target_year}/{tile_id}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )

        bbox = _sinusoidal_tile_bbox(tile_id)
        resolved_lc_year = target_year
        matching = []
        min_year = max(2000, target_year - self._max_prior_year_lookback)
        for cand_year in range(target_year, min_year - 1, -1):
            win = DateWindow(date(cand_year, 1, 1), date(cand_year, 12, 31))
            granules = await search_cmr_granules(
                self._search_client, self._cmr_base_url, product, bbox, win
            )
            matching = [g for g in granules if g.tile_id is None or g.tile_id == tile_id]
            if matching:
                resolved_lc_year = cand_year
                break

        if not matching:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), empty_audit

        loop = asyncio.get_running_loop()
        lfs: list[pl.LazyFrame] = []
        last_audit = empty_audit
        with tempfile.TemporaryDirectory(prefix="pyrosync_mod44b_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, granule in enumerate(matching):
                granule_date = granule.time_start.date()
                obs_date = (
                    date(target_year, 1, 1) if resolved_lc_year != target_year else granule_date
                )
                ledger_date = date(target_year, 1, 1)
                if self._tile_ledger.has_tile_granule(tile_id, product, ledger_date):
                    continue
                clean_url = granule.download_url.split("?", 1)[0]
                if not self._tile_ledger.claim_tile_granule(
                    tile_id, product, ledger_date, clean_url, WorkUnitStatus.IN_PROGRESS
                ):
                    continue
                safe_gid = _safe_token(granule.granule_id)
                local_hdf = tmp_dir / f"{idx}_{safe_gid}.hdf"
                try:
                    _, dl_sha = await self._download_client.stream_to_file(
                        granule.download_url, local_hdf, tokens=1.0
                    )
                    rel_key = f"cmr_mod44b/{tile_id}/{product}/{granule_date:%Y%m%d}/{safe_gid}.hdf"
                    blob_uri, stored_sha = self._raw_blob_store.put_file(rel_key, local_hdf)
                    sha = stored_sha or dl_sha
                    last_audit = IngestionAudit(
                        ingestion_id=f"cmr-mod44b-{safe_gid}-{run_id}",
                        ingested_at_utc=datetime.now(UTC),
                        source_api=SourceAPI.APPEEARS,
                        source_endpoint=clean_url,
                        source_product=product,
                        processing_tier=unit.tier,
                        partition_key=empty_audit.partition_key,
                        payload_checksum_sha256=sha,
                        raw_blob_uri=blob_uri,
                    )
                    decoded = await loop.run_in_executor(
                        self._executor,
                        partial(
                            _decode_mod44b_hdf4_sync,
                            hdf_path=local_hdf,
                            tile_id=tile_id,
                            product=product,
                            obs_date=obs_date,
                            target_year=target_year,
                            lc_source_year=resolved_lc_year,
                            lut_store=self._lut_store,
                            grid_resolution=self._grid_res,
                            target_shards=unit.target_shards,
                            audit=last_audit,
                        ),
                    )
                    row_count = int(decoded.select(pl.len()).collect(engine="streaming").item())
                    self._tile_ledger.mark_tile_granule_status(
                        tile_id,
                        product,
                        ledger_date,
                        WorkUnitStatus.COMPLETED,
                        sha256=sha,
                        row_count=row_count,
                    )
                    lfs.append(decoded)
                except BaseException:
                    self._tile_ledger.mark_tile_granule_status(
                        tile_id, product, ledger_date, WorkUnitStatus.FAILED
                    )
                    raise

        if not lfs:
            return empty_bronze_lazyframe(BRONZE_APPEEARS_ARROW_SCHEMA), last_audit
        combined = pl.concat(lfs, how="vertical") if len(lfs) > 1 else lfs[0]
        return combined, last_audit
