"""Global NASA FIRMS batch extractor supporting 90-degree bands and static 24h feeds."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, date, datetime

import polars as pl
from pydantic import SecretStr

from pyrosync.domain.contracts.arrow_schemas import BRONZE_FIRMS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, IngestionAudit
from pyrosync.domain.policies.global_sharding import resolve_shard_id_expr
from pyrosync.domain.ports.extractors import DataAvailabilityPort, GlobalBatchExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
)
from pyrosync.infrastructure.extractors.firms_extractor import (
    DEFAULT_FIRMS_BASE_URL,
    MAX_FIRMS_DAY_RANGE,
    normalize_firms_csv_payload,
    parse_firms_availability_csv,
    validate_firms_map_key,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

GLOBAL_BAND_BBOXES: dict[str, BoundingBox] = {
    "band_w180_w090": BoundingBox(-180.0, -90.0, -90.0, 90.0),
    "band_w090_e000": BoundingBox(-90.0, -90.0, 0.0, 90.0),
    "band_e000_e090": BoundingBox(0.0, -90.0, 90.0, 90.0),
    "band_e090_e180": BoundingBox(90.0, -90.0, 180.0, 90.0),
}

STATIC_24H_CSV_PATHS: dict[str, str] = {
    "MODIS_NRT": "/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_24h.csv",
    "MODIS_C6_1": "/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_24h.csv",
    "VIIRS_SNPP_NRT": "/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_Global_24h.csv",
    "VIIRS_NOAA20_NRT": "/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Global_24h.csv",
    "VIIRS_NOAA21_NRT": "/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_Global_24h.csv",
}


class FirmsGlobalExtractor(GlobalBatchExtractorPort, DataAvailabilityPort):
    """Extracts global FIRMS CSVs via 90-degree area bands or static 24h planetary feeds."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        map_key: SecretStr | str,
        *,
        base_url: str = DEFAULT_FIRMS_BASE_URL,
        shard_resolution: int = 1,
        static_24h_paths: Mapping[str, str] | None = None,
    ) -> None:
        self._http = http_client
        self._raw_blob_store = raw_blob_store
        self._map_key = validate_firms_map_key(map_key)
        self._base_url = base_url.rstrip("/")
        self._shard_resolution = shard_resolution
        self._static_24h_paths = dict(STATIC_24H_CSV_PATHS)
        if static_24h_paths:
            self._static_24h_paths.update(static_24h_paths)

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.FIRMS

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        url = f"{self._base_url}/api/data_availability/csv/{self._map_key}/all"
        response = await self._http.get(url, tokens=1.0)
        return parse_firms_availability_csv(response.content)

    def _resolve_request_urls(self, unit: GlobalWorkUnit) -> tuple[str, str, float]:
        tile_id = unit.tile_id or "band_w180_w090"
        if tile_id == "global_24h":
            rel_path = self._static_24h_paths.get(unit.product)
            if rel_path is None:
                raise ConfigurationError(
                    f"No static 24h FIRMS CSV feed mapped for product {unit.product!r}"
                )
            return f"{self._base_url}{rel_path}", rel_path, 1.0

        if unit.window.days > MAX_FIRMS_DAY_RANGE:
            raise ConfigurationError(
                f"FIRMS /api/area allows at most {MAX_FIRMS_DAY_RANGE} days per call, "
                f"got {unit.window.days}"
            )
        bbox = GLOBAL_BAND_BBOXES.get(tile_id)
        if bbox is None:
            raise ConfigurationError(f"Unsupported FIRMS global band tile_id: {tile_id!r}")
        redacted = (
            f"/api/area/csv/{{MAP_KEY}}/{unit.product}/{bbox.as_csv_bbox()}"
            f"/{unit.window.days}/{unit.window.start.isoformat()}"
        )
        request_url = (
            f"{self._base_url}/api/area/csv/{self._map_key}/{unit.product}/{bbox.as_csv_bbox()}"
            f"/{unit.window.days}/{unit.window.start.isoformat()}"
        )
        return request_url, redacted, float(unit.window.days)

    async def extract_global_batch(
        self,
        unit: GlobalWorkUnit,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        """Extracts one global band or static 24h CSV and assigns shard_id vectorized."""
        request_url, redacted_endpoint, token_cost = self._resolve_request_urls(unit)
        tile_tag = unit.tile_id or "global"
        response = await self._http.get(request_url, tokens=token_cost)
        payload = response.content

        rel_key = (
            f"firms_global/{unit.product}/"
            f"{unit.window.start.isoformat()}_{unit.window.days}d_{tile_tag}_{run_id}.csv"
        )
        blob_uri, sha256 = self._raw_blob_store.put_bytes(rel_key, payload)
        audit = IngestionAudit(
            ingestion_id=f"firms-global-{tile_tag}-{unit.product}-{unit.window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.FIRMS,
            source_endpoint=redacted_endpoint,
            source_product=unit.product,
            processing_tier=unit.tier,
            partition_key=f"global/{unit.product}/{unit.window.start.isoformat()}/{tile_tag}",
            payload_checksum_sha256=sha256 or hashlib.sha256(payload).hexdigest(),
            raw_blob_uri=blob_uri,
        )

        normalized = normalize_firms_csv_payload(payload)
        if normalized is None:
            return empty_bronze_lazyframe(BRONZE_FIRMS_ARROW_SCHEMA), audit

        with_shard = normalized.with_columns(
            resolve_shard_id_expr("latitude", "longitude", shard_res=self._shard_resolution).alias(
                "shard_id"
            )
        )
        if unit.target_shards:
            with_shard = with_shard.filter(pl.col("shard_id").is_in(list(unit.target_shards)))
        return attach_audit_and_align(with_shard, audit, BRONZE_FIRMS_ARROW_SCHEMA), audit
