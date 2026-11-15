"""NASA FIRMS area CSV extractor and SP data_availability client."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, date, datetime

import polars as pl
from pydantic import SecretStr

from pyrosync.domain.contracts.arrow_schemas import BRONZE_FIRMS_ARROW_SCHEMA
from pyrosync.domain.exceptions import AuthenticationError, ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, IngestionAudit, SpatialTile
from pyrosync.domain.ports.extractors import DataAvailabilityPort, DataExtractorPort
from pyrosync.domain.ports.repositories import RawBlobStorePort
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient

DEFAULT_FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov"
MAX_FIRMS_DAY_RANGE = 5


def validate_firms_map_key(map_key: SecretStr | str) -> str:
    """Extracts and validates a non-empty NASA FIRMS MAP_KEY."""
    raw_key = map_key.get_secret_value() if isinstance(map_key, SecretStr) else map_key
    cleaned_key = raw_key.strip()
    if not cleaned_key:
        raise AuthenticationError("FIRMS_MAP_KEY must be non-empty")
    return cleaned_key


def parse_firms_availability_csv(content: bytes) -> dict[str, date]:
    """Parses NASA FIRMS data_availability CSV payload into {data_id: max_date}."""
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    if "invalid map_key" in text.lower():
        raise AuthenticationError("NASA FIRMS rejected MAP_KEY during availability lookup")
    df = pl.read_csv(
        io.BytesIO(content),
        schema_overrides={"data_id": pl.Utf8, "min_date": pl.Utf8, "max_date": pl.Utf8},
    )
    if "data_id" not in df.columns or "max_date" not in df.columns:
        raise PyroSyncError(f"Unexpected FIRMS data_availability header: {df.columns}")

    result: dict[str, date] = {}
    for data_id, max_date_str in zip(
        df["data_id"].to_list(), df["max_date"].to_list(), strict=True
    ):
        if data_id and max_date_str:
            result[str(data_id).strip()] = date.fromisoformat(str(max_date_str).strip()[:10])
    return result


def normalize_firms_csv_payload(payload: bytes) -> pl.LazyFrame | None:
    """Normalizes 14-col NRT or 15-col SP FIRMS CSV bytes into a LazyFrame (without shard_id)."""
    text = payload.decode("utf-8", errors="replace").strip()
    if not text:
        return None

    first_line = text.splitlines()[0].strip().lower()
    if "invalid map_key" in first_line:
        raise AuthenticationError("NASA FIRMS rejected MAP_KEY")
    if "latitude" not in first_line or "longitude" not in first_line:
        raise PyroSyncError(f"Unexpected non-CSV response from FIRMS API: {first_line[:120]}")

    df = pl.read_csv(io.BytesIO(payload), infer_schema_length=0)
    if df.height == 0:
        return None

    cols = set(df.columns)
    mir_col = "brightness" if "brightness" in cols else "bright_ti4"
    tir_col = "bright_t31" if "bright_t31" in cols else "bright_ti5"
    type_expr = pl.col("type").cast(pl.Int8) if "type" in cols else pl.lit(None, dtype=pl.Int8)

    return df.lazy().with_columns(
        pl.col("acq_date").str.slice(0, 4).cast(pl.Int16).alias("year"),
        pl.col("acq_date").str.slice(5, 2).cast(pl.Int8).alias("month"),
        pl.col(mir_col).cast(pl.Float32).alias("bright_mir_raw_k"),
        pl.col(tir_col).cast(pl.Float32).alias("bright_tir_raw_k"),
        pl.col("acq_time").str.strip_chars().str.zfill(4).alias("acq_time"),
        pl.col("confidence").str.strip_chars().alias("confidence_raw"),
        type_expr.alias("type_raw"),
    )


class FirmsExtractor(DataExtractorPort, DataAvailabilityPort):
    """Extracts 14-col NRT and 15-col SP FIRMS CSV hotspots and SP availability bounds."""

    def __init__(
        self,
        http_client: ResilientHttpClient,
        raw_blob_store: RawBlobStorePort,
        map_key: SecretStr | str,
        *,
        base_url: str = DEFAULT_FIRMS_BASE_URL,
    ) -> None:
        self._http = http_client
        self._raw_blob_store = raw_blob_store
        self._map_key = validate_firms_map_key(map_key)
        self._base_url = base_url.rstrip("/")

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.FIRMS

    async def fetch_sp_max_dates(self) -> dict[str, date]:
        url = f"{self._base_url}/api/data_availability/csv/{self._map_key}/all"
        response = await self._http.get(url, tokens=1.0)
        return parse_firms_availability_csv(response.content)

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        if window.days > MAX_FIRMS_DAY_RANGE:
            raise ConfigurationError(
                f"FIRMS /api/area allows at most {MAX_FIRMS_DAY_RANGE} days per call, "
                f"got {window.days}"
            )

        bbox = tile.bbox if tile is not None else shard.primary_bbox
        tile_tag = tile.tile_id if tile is not None else "full"
        partition_key = (
            f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        )
        redacted_endpoint = (
            f"/api/area/csv/{{MAP_KEY}}/{product}/{bbox.as_csv_bbox()}"
            f"/{window.days}/{window.start.isoformat()}"
        )
        request_url = (
            f"{self._base_url}/api/area/csv/{self._map_key}/{product}/{bbox.as_csv_bbox()}"
            f"/{window.days}/{window.start.isoformat()}"
        )

        response = await self._http.get(request_url, tokens=float(window.days))
        payload = response.content
        rel_key = (
            f"firms/{shard.shard_id}/{product}/"
            f"{window.start.isoformat()}_{window.days}d_{tile_tag}_{run_id}.csv"
        )
        blob_uri, sha256 = self._raw_blob_store.put_bytes(rel_key, payload)
        audit = IngestionAudit(
            ingestion_id=f"firms-{shard.shard_id}-{product}-{window.start:%Y%m%d}-{run_id}",
            ingested_at_utc=datetime.now(UTC),
            source_api=SourceAPI.FIRMS,
            source_endpoint=redacted_endpoint,
            source_product=product,
            processing_tier=tier,
            partition_key=partition_key,
            payload_checksum_sha256=sha256 or hashlib.sha256(payload).hexdigest(),
            raw_blob_uri=blob_uri,
        )

        normalized = normalize_firms_csv_payload(payload)
        if normalized is None:
            return empty_bronze_lazyframe(BRONZE_FIRMS_ARROW_SCHEMA), audit

        with_shard = normalized.with_columns(pl.lit(shard.shard_id).alias("shard_id"))
        return attach_audit_and_align(with_shard, audit, BRONZE_FIRMS_ARROW_SCHEMA), audit
