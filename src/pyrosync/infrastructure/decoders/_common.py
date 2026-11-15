"""Shared Bronze audit alignment and spatial region masking helpers for decoders."""

from __future__ import annotations

import os
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl
import pyarrow as pa
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import arrow_schema_to_polars
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.value_objects import IngestionAudit

_PARTITION_SHARD_RE = re.compile(r"shard_id=([^/]+)")

_PRODUCT_TO_SENSOR: dict[str, str] = {
    "MOD14A1": "MODIS_TERRA",
    "MYD14A1": "MODIS_AQUA",
    "VNP14A1": "VIIRS_SNPP",
    "VNP14IMG": "VIIRS_SNPP",
    "VJ114A1": "VIIRS_NOAA20",
    "VJ114IMG": "VIIRS_NOAA20",
    "VJ214A1": "VIIRS_NOAA21",
    "VJ214IMG": "VIIRS_NOAA21",
}


def empty_bronze_lazyframe(arrow_schema: pa.Schema) -> pl.LazyFrame:
    """Returns a 0-row LazyFrame matching the target Bronze PyArrow schema."""
    return pl.LazyFrame(schema=arrow_schema_to_polars(arrow_schema))


def attach_audit_and_align(
    lf: pl.LazyFrame,
    audit: IngestionAudit,
    arrow_schema: pa.Schema,
) -> pl.LazyFrame:
    """Appends the 9 mandatory Bronze provenance columns and aligns strictly to Arrow schema."""
    polars_schema = arrow_schema_to_polars(arrow_schema)
    raw_uri_expr = (
        pl.lit(audit.raw_blob_uri).cast(pl.Utf8)
        if audit.raw_blob_uri is not None
        else pl.lit(None, dtype=pl.Utf8)
    )
    enriched = lf.with_columns(
        pl.lit(audit.ingestion_id).cast(pl.Utf8).alias("ingestion_id"),
        pl.lit(audit.ingested_at_utc).cast(pl.Datetime("us", "UTC")).alias("ingested_at_utc"),
        pl.lit(audit.source_api.value).cast(pl.Utf8).alias("source_api"),
        pl.lit(audit.source_endpoint).cast(pl.Utf8).alias("source_endpoint"),
        pl.lit(audit.source_product).cast(pl.Utf8).alias("source_product"),
        pl.lit(audit.processing_tier.value).cast(pl.Utf8).alias("processing_tier"),
        pl.lit(audit.partition_key).cast(pl.Utf8).alias("partition_key"),
        pl.lit(audit.payload_checksum_sha256).cast(pl.Utf8).alias("payload_checksum_sha256"),
        raw_uri_expr.alias("raw_blob_uri"),
    )
    return enriched.select(list(polars_schema.names())).cast(polars_schema)


def extract_shard_id_from_partition_key(partition_key: str) -> str | None:
    """Parses shard_id from a canonical Hive partition_key if present."""
    match = _PARTITION_SHARD_RE.search(partition_key)
    return match.group(1) if match is not None else None


def infer_sensor_code(product: str) -> str:
    """Maps a NASA MODIS/VIIRS collection or short product name to canonical sensor_code."""
    base = product.strip().upper().split(".", 1)[0]
    return _PRODUCT_TO_SENSOR.get(base, base)


def shard_polygon_mask(
    shard: SpatialShardSpec,
    lons: NDArray[np.float64],
    lats: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Computes boolean mask for WGS84 coordinates inside shard geographic span."""
    finite = np.isfinite(lons) & np.isfinite(lats)
    bbox_mask = np.zeros(lons.shape, dtype=np.bool_)
    for bbox in shard.span.split_antimeridian():
        bbox_mask |= (
            (lons >= bbox.west) & (lons <= bbox.east) & (lats >= bbox.south) & (lats <= bbox.north)
        )
    mask: NDArray[np.bool_] = finite & bbox_mask
    return mask


def atomic_write_parquet(df: pl.DataFrame, target_path: Path) -> None:
    """Atomically writes a Polars DataFrame as ZSTD Parquet via temp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid4().hex[:8]}.tmp")
    try:
        df.write_parquet(tmp_path, compression="zstd")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
