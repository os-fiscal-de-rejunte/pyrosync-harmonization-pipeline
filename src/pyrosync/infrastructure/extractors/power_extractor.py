"""NASA POWER daily MERRA-2 extractor with 2.0-4.5 deg tiling, clamping, and /point fallback."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import polars as pl

from pyrosync.domain.contracts.arrow_schemas import BRONZE_POWER_ARROW_SCHEMA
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
from pyrosync.infrastructure.decoders.power_json_decoder import decode_power_regional_geojson
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_POWER_BASE_URL = "https://power.larc.nasa.gov"
POWER_PARAMETER_LIST: tuple[str, ...] = (
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR",
    "GWETTOP",
    "GWETROOT",
)
POWER_PARAMETERS = ",".join(POWER_PARAMETER_LIST)
_MERRA2_LAT_STEP = 0.5
_MERRA2_LON_STEP = 0.625


def _clamp_span_interval(
    lo: float,
    hi: float,
    abs_min: float,
    abs_max: float,
    target_min_span: float,
) -> tuple[float, float]:
    span = hi - lo
    if span >= target_min_span:
        return lo, hi
    mid = 0.5 * (lo + hi)
    half = 0.5 * target_min_span
    new_lo, new_hi = mid - half, mid + half
    if new_lo < abs_min:
        new_lo = abs_min
        new_hi = min(abs_max, abs_min + target_min_span)
    if new_hi > abs_max:
        new_hi = abs_max
        new_lo = max(abs_min, abs_max - target_min_span)
    return new_lo, new_hi


def _slice_axis_with_min_span(
    lo: float,
    hi: float,
    abs_min: float,
    abs_max: float,
    max_span: float = 4.0,
    min_span: float = 2.05,
) -> list[tuple[float, float]]:
    if (hi - lo) <= max_span:
        return [_clamp_span_interval(lo, hi, abs_min, abs_max, min_span)]

    segments: list[tuple[float, float]] = []
    cursor = lo
    while cursor < hi - 1e-9:
        seg_hi = min(hi, cursor + max_span)
        seg_lo = cursor
        if (seg_hi - seg_lo) < 2.0:
            seg_lo = max(abs_min, seg_hi - min_span)
            seg_hi = min(abs_max, seg_lo + min_span)
        segments.append((round(seg_lo, 6), round(seg_hi, 6)))
        if seg_hi >= hi - 1e-9:
            break
        cursor = seg_hi
    return segments


def snap_merra2_points(bbox: BoundingBox) -> list[tuple[float, float]]:
    """Returns snapped 0.5 x 0.625 deg MERRA-2 grid centroids intersecting bbox."""
    lat_start = math.ceil(bbox.south / _MERRA2_LAT_STEP) * _MERRA2_LAT_STEP
    lon_start = math.ceil(bbox.west / _MERRA2_LON_STEP) * _MERRA2_LON_STEP
    lats: list[float] = []
    lat = lat_start
    while lat <= bbox.north + 1e-9:
        lats.append(round(max(-90.0, min(90.0, lat)), 4))
        lat += _MERRA2_LAT_STEP
    lons: list[float] = []
    lon = lon_start
    while lon <= bbox.east + 1e-9:
        lons.append(round(max(-180.0, min(180.0, lon)), 4))
        lon += _MERRA2_LON_STEP
    if not lats or not lons:
        c_lat, c_lon = bbox.center
        return [(round(c_lat, 4), round(c_lon, 4))]
    return [(la, lo) for la in lats for lo in lons]


def plan_power_tiles(
    shard_id: str,
    bbox: BoundingBox,
    *,
    point_fallback: bool = False,
) -> list[SpatialTile]:
    """Slices bbox into NASA POWER [2.05, 4.0] deg clamped tiles or /point centroids."""
    is_sub_min = bbox.width_deg < 2.0 or bbox.height_deg < 2.0
    if point_fallback and is_sub_min:
        tiles: list[SpatialTile] = []
        for idx, (pt_lat, pt_lon) in enumerate(snap_merra2_points(bbox)):
            eps = 0.01
            pt_box = BoundingBox(
                west=max(-180.0, pt_lon - eps),
                south=max(-90.0, pt_lat - eps),
                east=min(180.0, pt_lon + eps),
                north=min(90.0, pt_lat + eps),
            )
            tiles.append(
                SpatialTile(
                    tile_id=f"{shard_id}_point_{idx:03d}",
                    bbox=pt_box,
                    center_lat=pt_lat,
                    center_lon=pt_lon,
                )
            )
        return tiles

    lon_spans = _slice_axis_with_min_span(bbox.west, bbox.east, -180.0, 180.0)
    lat_spans = _slice_axis_with_min_span(bbox.south, bbox.north, -90.0, 90.0)
    result: list[SpatialTile] = []
    for row_idx, (south, north) in enumerate(lat_spans):
        for col_idx, (west, east) in enumerate(lon_spans):
            sub_box = BoundingBox(west=west, south=south, east=east, north=north)
            c_lat, c_lon = sub_box.center
            result.append(
                SpatialTile(
                    tile_id=f"{shard_id}_pwr_r{row_idx:02d}_c{col_idx:02d}",
                    bbox=sub_box,
                    center_lat=c_lat,
                    center_lon=c_lon,
                )
            )
    return result


class PowerExtractor(DataExtractorPort):
    """Extracts NASA POWER daily AG weather with MERRA-2 lag clamping and [2.0, 4.5] deg checks."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        *,
        base_url: str = DEFAULT_POWER_BASE_URL,
        merra2_lag_days: int = 3,
        point_fallback: bool = False,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self._http = http_client
        self._raw_blob_store = raw_blob_store
        self._base_url = base_url.rstrip("/")
        self._merra2_lag_days = merra2_lag_days
        self._point_fallback = point_fallback
        self._today_fn = today_fn or (lambda: datetime.now(UTC).date())

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.POWER

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        max_ready = self._today_fn() - timedelta(days=self._merra2_lag_days)
        effective_end = min(window.end, max_ready)
        partition_key = (
            f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        )
        tile_tag = tile.tile_id if tile is not None else "regional"
        raw_bbox = tile.bbox if tile is not None else shard.primary_bbox

        if window.start > effective_end:
            empty_audit = IngestionAudit(
                ingestion_id=f"power-{shard.shard_id}-{tile_tag}-{window.start:%Y%m%d}-{run_id}",
                ingested_at_utc=datetime.now(UTC),
                source_api=SourceAPI.POWER,
                source_endpoint="/api/temporal/daily/regional",
                source_product=product,
                processing_tier=tier,
                partition_key=partition_key,
                payload_checksum_sha256="0" * 64,
                raw_blob_uri=None,
            )
            return empty_bronze_lazyframe(BRONZE_POWER_ARROW_SCHEMA), empty_audit

        use_point = (tile is not None and "_point_" in tile.tile_id) or (
            self._point_fallback and (raw_bbox.width_deg < 2.0 or raw_bbox.height_deg < 2.0)
        )
        if use_point:
            endpoint = "/api/temporal/daily/point"
            c_lat, c_lon = (
                (tile.center_lat, tile.center_lon) if tile is not None else raw_bbox.center
            )
            params: dict[str, str | float] = {
                "parameters": POWER_PARAMETERS,
                "community": "AG",
                "longitude": round(c_lon, 4),
                "latitude": round(c_lat, 4),
                "start": window.start.strftime("%Y%m%d"),
                "end": effective_end.strftime("%Y%m%d"),
                "format": "JSON",
            }
            response = await self._http.get(
                f"{self._base_url}{endpoint}", params=params, tokens=1.0
            )
            raw_content = response.content
        else:
            endpoint = "/api/temporal/daily/regional"
            west, east = _clamp_span_interval(raw_bbox.west, raw_bbox.east, -180.0, 180.0, 2.05)
            south, north = _clamp_span_interval(raw_bbox.south, raw_bbox.north, -90.0, 90.0, 2.05)
            base_params: dict[str, str | float] = {
                "community": "AG",
                "longitude-min": round(west, 4),
                "latitude-min": round(south, 4),
                "longitude-max": round(east, 4),
                "latitude-max": round(north, 4),
                "start": window.start.strftime("%Y%m%d"),
                "end": effective_end.strftime("%Y%m%d"),
                "format": "JSON",
            }
            raw_content = await self._fetch_regional_payload(endpoint, base_params)

        rel_key = (
            f"power/{shard.shard_id}/{window.start.isoformat()}_"
            f"{effective_end.isoformat()}_{tile_tag}_{run_id}.json"
        )
        blob_uri, sha256 = self._raw_blob_store.put_bytes(rel_key, raw_content)
        audit = IngestionAudit(
            ingestion_id=f"power-{shard.shard_id}-{tile_tag}-{window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.POWER,
            source_endpoint=endpoint,
            source_product=product,
            processing_tier=tier,
            partition_key=partition_key,
            payload_checksum_sha256=sha256,
            raw_blob_uri=blob_uri,
        )
        lf = decode_power_regional_geojson(raw_content, audit, shard_id=shard.shard_id)
        return lf, audit

    async def _fetch_regional_payload(
        self,
        endpoint: str,
        base_params: dict[str, str | float],
    ) -> bytes:
        """Fetches /regional one parameter at a time (NASA POWER max 1 param/req) and merges."""
        url = f"{self._base_url}{endpoint}"
        first_resp = await self._http.get(
            url,
            params={**base_params, "parameters": POWER_PARAMETER_LIST[0]},
            tokens=1.0,
        )
        first_data: dict[str, Any] = json.loads(first_resp.content)
        raw_features = first_data.get("features")
        if not isinstance(raw_features, list) or not raw_features:
            return first_resp.content

        present: set[str] = set()
        merged_by_coord: dict[tuple[float, float], dict[str, Any]] = {}
        for feat in raw_features:
            if not isinstance(feat, dict):
                continue
            coords = feat.get("geometry", {}).get("coordinates", [])
            if len(coords) < 2:
                continue
            key = (round(float(coords[0]), 6), round(float(coords[1]), 6))
            merged_by_coord[key] = feat
            param_map = feat.get("properties", {}).get("parameter", {})
            if isinstance(param_map, dict):
                present.update(param_map.keys())

        missing_params = [p for p in POWER_PARAMETER_LIST if p not in present]
        if not missing_params:
            return first_resp.content

        for param_name in missing_params:
            resp = await self._http.get(
                url,
                params={**base_params, "parameters": param_name},
                tokens=1.0,
            )
            payload: dict[str, Any] = json.loads(resp.content)
            for feat in payload.get("features", []):
                if not isinstance(feat, dict):
                    continue
                coords = feat.get("geometry", {}).get("coordinates", [])
                if len(coords) < 2:
                    continue
                key = (round(float(coords[0]), 6), round(float(coords[1]), 6))
                param_map = feat.get("properties", {}).get("parameter", {})
                if not isinstance(param_map, dict):
                    continue
                if key in merged_by_coord:
                    target_params = (
                        merged_by_coord[key]
                        .setdefault("properties", {})
                        .setdefault("parameter", {})
                    )
                    if isinstance(target_params, dict):
                        target_params.update(param_map)
                else:
                    merged_by_coord[key] = feat

        first_data["features"] = list(merged_by_coord.values())
        return json.dumps(first_data).encode("utf-8")
