"""NASA GES DISC MERRA-2 fallback weather extractor (M2T1NXSLV + M2T1NXLND NetCDF4)."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import polars as pl
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_POWER_ARROW_SCHEMA
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, IngestionAudit
from pyrosync.domain.ports.extractors import GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import empty_bronze_lazyframe
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import (
    DEFAULT_CMR_BASE_URL,
    search_cmr_granules,
)
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import (
    normalize_weather_grid_cube,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_SLV_SHORT_NAME = "M2T1NXSLV"
DEFAULT_LND_SHORT_NAME = "M2T1NXLND"
_GLOBAL_BBOX = BoundingBox(-180.0, -90.0, 180.0, 90.0)


def _clean_nc_array(var: Any) -> tuple[NDArray[np.float64], str]:
    raw = np.asarray(var[:], dtype=np.float64)
    units = str(getattr(var, "units", "")).strip()
    fill = getattr(var, "_FillValue", None)
    invalid = (~np.isfinite(raw)) | (np.abs(raw) > 1.0e10)
    if fill is not None:
        fill_f = float(np.asarray(fill).flat[0])
        if np.isfinite(fill_f):
            invalid |= raw == fill_f
    return np.where(invalid, np.nan, raw), units


def _safe_time_mean(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    if arr.ndim == 2:
        return arr
    valid = np.isfinite(arr)
    counts = valid.sum(axis=0)
    totals = np.where(valid, arr, 0.0).sum(axis=0)
    out_mean = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    np.divide(totals, counts, out=out_mean, where=counts > 0)
    return out_mean


def _compute_daily_from_slv(
    slv_path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    with netCDF4.Dataset(str(slv_path), "r") as nc:
        lats = np.asarray(nc.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(nc.variables["lon"][:], dtype=np.float64)
        vmap = nc.variables

        t2m_c: NDArray[np.float64] | None = None
        if "T2M" in vmap:
            t_raw, t_units = _clean_nc_array(vmap["T2M"])
            t_c_hr = (
                t_raw - 273.15
                if t_units.lower().startswith("k") or float(np.nanmedian(t_raw)) > 150.0
                else t_raw
            )
            t2m_c = _safe_time_mean(t_c_hr)
        else:
            t_c_hr = None

        rh2m: NDArray[np.float64] | None = None
        if "RH2M" in vmap:
            rh_raw, rh_units = _clean_nc_array(vmap["RH2M"])
            rh_hr = rh_raw * 100.0 if rh_units in {"1", "fraction"} else rh_raw
            rh2m = np.clip(_safe_time_mean(rh_hr), 0.0, 100.0)
        elif "QV2M" in vmap and "PS" in vmap and t_c_hr is not None:
            qv_raw, _ = _clean_nc_array(vmap["QV2M"])
            ps_raw, ps_units = _clean_nc_array(vmap["PS"])
            ps_kpa = (
                ps_raw / 1000.0
                if ps_units.lower() == "pa" or float(np.nanmedian(ps_raw)) > 2000.0
                else ps_raw
            )
            e_kpa = (qv_raw * ps_kpa) / np.maximum(0.622 + 0.378 * qv_raw, 1e-6)
            es_kpa = 0.61094 * np.exp((17.625 * t_c_hr) / np.maximum(t_c_hr + 243.04, 1e-3))
            rh_hr = np.clip(100.0 * (e_kpa / np.maximum(es_kpa, 1e-6)), 0.0, 100.0)
            rh2m = _safe_time_mean(rh_hr)

        ws10m: NDArray[np.float64] | None = None
        wd10m: NDArray[np.float64] | None = None
        if "U10M" in vmap and "V10M" in vmap:
            u_hr, _ = _clean_nc_array(vmap["U10M"])
            v_hr, _ = _clean_nc_array(vmap["V10M"])
            ws10m = _safe_time_mean(np.hypot(u_hr, v_hr))
            u_day = _safe_time_mean(u_hr)
            v_day = _safe_time_mean(v_hr)
            raw_deg = (np.degrees(np.arctan2(-u_day, -v_day)) + 360.0) % 360.0
            wd10m = np.where(
                (np.hypot(u_day, v_day) > 1e-12), np.where(raw_deg >= 360.0, 0.0, raw_deg), np.nan
            )
        elif "WS10M" in vmap:
            ws_hr, _ = _clean_nc_array(vmap["WS10M"])
            ws10m = _safe_time_mean(ws_hr)
            if "WD10M" in vmap:
                wd_hr, _ = _clean_nc_array(vmap["WD10M"])
                wd10m = _safe_time_mean(wd_hr)

    out: dict[str, NDArray[np.float64]] = {}
    if t2m_c is not None:
        out["t2m_raw"] = t2m_c
    if rh2m is not None:
        out["rh2m_raw"] = rh2m
    if ws10m is not None:
        out["ws10m_raw"] = ws10m
    if wd10m is not None:
        out["wd10m_raw"] = wd10m
    return lats, lons, out


def _compute_daily_from_lnd(lnd_path: Path) -> dict[str, NDArray[np.float64]]:
    with netCDF4.Dataset(str(lnd_path), "r") as nc:
        vmap = nc.variables
        out: dict[str, NDArray[np.float64]] = {}
        precip_name = next((n for n in ("PRECTOTCORR", "PRECTOT") if n in vmap), None)
        if precip_name is not None:
            p_raw, p_units = _clean_nc_array(vmap[precip_name])
            scale = 86400.0 if ("s-1" in p_units.lower() or "/s" in p_units.lower()) else 1.0
            out["prectotcorr_raw"] = _safe_time_mean(p_raw) * scale
        if "GWETTOP" in vmap:
            gt_raw, _ = _clean_nc_array(vmap["GWETTOP"])
            out["gwettop_raw"] = _safe_time_mean(gt_raw)
        if "GWETROOT" in vmap:
            gr_raw, _ = _clean_nc_array(vmap["GWETROOT"])
            out["gwetroot_raw"] = _safe_time_mean(gr_raw)
        return out


def _decode_daily_granules_sync(
    *,
    day_files: Sequence[tuple[date, Path | None, Path | None]],
    audit: IngestionAudit,
    shard_resolution: int,
    target_shards: Sequence[str],
) -> pl.LazyFrame:
    obs_dates: list[date] = []
    lats_ref: NDArray[np.float64] | None = None
    lons_ref: NDArray[np.float64] | None = None
    daily_slices: list[dict[str, NDArray[np.float64]]] = []

    for obs_day, slv_path, lnd_path in day_files:
        day_vars: dict[str, NDArray[np.float64]] = {}
        if slv_path is not None:
            lats, lons, slv_vars = _compute_daily_from_slv(slv_path)
            if lats_ref is None:
                lats_ref, lons_ref = lats, lons
            day_vars.update(slv_vars)
        if lnd_path is not None:
            if lats_ref is None:
                with netCDF4.Dataset(str(lnd_path), "r") as nc:
                    lats_ref = np.asarray(nc.variables["lat"][:], dtype=np.float64)
                    lons_ref = np.asarray(nc.variables["lon"][:], dtype=np.float64)
            day_vars.update(_compute_daily_from_lnd(lnd_path))
        if day_vars:
            obs_dates.append(obs_day)
            daily_slices.append(day_vars)

    if not obs_dates or lats_ref is None or lons_ref is None:
        return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA)

    stacked: dict[str, NDArray[Any] | None] = {}
    for col_name in (
        "t2m_raw",
        "rh2m_raw",
        "ws10m_raw",
        "wd10m_raw",
        "prectotcorr_raw",
        "gwettop_raw",
        "gwetroot_raw",
    ):
        if all(col_name in s for s in daily_slices):
            stacked[col_name] = np.stack([s[col_name] for s in daily_slices], axis=0)
        elif any(col_name in s for s in daily_slices):
            fill = np.full((lats_ref.size, lons_ref.size), np.nan, dtype=np.float64)
            stacked[col_name] = np.stack([s.get(col_name, fill) for s in daily_slices], axis=0)
        else:
            stacked[col_name] = None

    return normalize_weather_grid_cube(
        obs_dates=obs_dates,
        lats_1d=lats_ref,
        lons_1d=lons_ref,
        var_arrays=stacked,
        audit=audit,
        shard_resolution=shard_resolution,
        target_shards=target_shards,
    )


def _granule_obs_date(time_start: datetime | date | str, fallback: date) -> date:
    if isinstance(time_start, datetime):
        return time_start.date()
    if isinstance(time_start, date):
        return time_start
    if len(time_start) >= 10:
        try:
            return date.fromisoformat(time_start[:10])
        except ValueError:
            pass
    return fallback


class GesdiscMerra2Extractor(GlobalBatchExtractorPort):
    """Extracts global MERRA-2 daily weather by aggregating M2T1NXSLV + M2T1NXLND granules."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        *,
        cmr_base_url: str = DEFAULT_CMR_BASE_URL,
        slv_short_name: str = DEFAULT_SLV_SHORT_NAME,
        lnd_short_name: str = DEFAULT_LND_SHORT_NAME,
        shard_resolution: int = 1,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self._http = http_client
        self._raw_blob_store = raw_blob_store
        self._cmr_base_url = cmr_base_url.rstrip("/")
        self._slv_short_name = slv_short_name
        self._lnd_short_name = lnd_short_name
        self._shard_resolution = shard_resolution
        self._executor = executor

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.POWER

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Discovers M2T1NXSLV + M2T1NXLND NetCDF4 granules via CMR, downloads, and aggregates."""
        empty_audit = IngestionAudit(
            ingestion_id=f"gesdisc-merra2-{unit.window.start:%Y%m%d}-{unit.window.end:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.POWER,
            source_endpoint=f"/search/granules.json?short_name={self._slv_short_name}",
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=f"global/{unit.product}/{unit.window.start.isoformat()}",
            payload_checksum_sha256="0" * 64,
            raw_blob_uri=None,
        )
        slv_refs = await search_cmr_granules(
            self._http,
            self._cmr_base_url,
            self._slv_short_name,
            _GLOBAL_BBOX,
            unit.window,
        )
        lnd_refs = await search_cmr_granules(
            self._http,
            self._cmr_base_url,
            self._lnd_short_name,
            _GLOBAL_BBOX,
            unit.window,
        )
        if not slv_refs and not lnd_refs:
            return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA), empty_audit

        by_day: dict[date, list[str | None]] = {}
        day_cursor = unit.window.start
        while day_cursor <= unit.window.end:
            by_day[day_cursor] = [None, None]
            day_cursor += timedelta(days=1)

        for ref in slv_refs:
            d = _granule_obs_date(ref.time_start, unit.window.start)
            by_day.setdefault(d, [None, None])[0] = ref.download_url
        for ref in lnd_refs:
            d = _granule_obs_date(ref.time_start, unit.window.start)
            by_day.setdefault(d, [None, None])[1] = ref.download_url

        loop = asyncio.get_running_loop()
        last_uri: str | None = None
        last_sha = "0" * 64
        with tempfile.TemporaryDirectory(prefix="pyrosync_merra2_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            day_files: list[tuple[date, Path | None, Path | None]] = []
            for obs_day in sorted(by_day):
                slv_url, lnd_url = by_day[obs_day]
                if slv_url is None and lnd_url is None:
                    continue
                slv_local: Path | None = None
                lnd_local: Path | None = None
                if slv_url is not None:
                    slv_local = tmp_dir / f"slv_{obs_day:%Y%m%d}.nc4"
                    _, dl_sha = await self._http.stream_to_file(slv_url, slv_local, tokens=1.0)
                    rel_key = f"gesdisc/{self._slv_short_name}/{obs_day:%Y%m%d}/slv.nc4"
                    last_uri, stored_sha = self._raw_blob_store.put_file(rel_key, slv_local)
                    last_sha = (
                        stored_sha or dl_sha or hashlib.sha256(slv_local.read_bytes()).hexdigest()
                    )
                if lnd_url is not None:
                    lnd_local = tmp_dir / f"lnd_{obs_day:%Y%m%d}.nc4"
                    _, dl_sha = await self._http.stream_to_file(lnd_url, lnd_local, tokens=1.0)
                    rel_key = f"gesdisc/{self._lnd_short_name}/{obs_day:%Y%m%d}/lnd.nc4"
                    last_uri, stored_sha = self._raw_blob_store.put_file(rel_key, lnd_local)
                    last_sha = (
                        stored_sha or dl_sha or hashlib.sha256(lnd_local.read_bytes()).hexdigest()
                    )
                day_files.append((obs_day, slv_local, lnd_local))

            if not day_files:
                return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA), empty_audit

            audit = IngestionAudit(
                ingestion_id=empty_audit.ingestion_id,
                ingested_at_utc=datetime.now(UTC),
                source_api=SourceAPI.POWER,
                source_endpoint=f"/search/granules.json?short_name={self._slv_short_name}",
                source_product=unit.product,
                processing_tier=unit.tier,
                partition_key=empty_audit.partition_key,
                payload_checksum_sha256=last_sha,
                raw_blob_uri=last_uri,
            )
            lf = await loop.run_in_executor(
                self._executor,
                partial(
                    _decode_daily_granules_sync,
                    day_files=day_files,
                    audit=audit,
                    shard_resolution=self._shard_resolution,
                    target_shards=unit.target_shards,
                ),
            )
            return lf, audit
