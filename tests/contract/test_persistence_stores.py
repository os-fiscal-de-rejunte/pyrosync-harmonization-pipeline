"""Contract tests for QuarantineSink and RawBlobStore SHA-256 integrity."""

from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pyrosync.domain.contracts.arrow_schemas import (
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import (
    BlobIntegrityError,
    ConfigurationError,
    DatasetNotInitializedError,
)
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.object_storage_repository import (
    ObjectStorageParquetRepository,
    parse_s3_uri,
)
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink


def test_quarantine_sink_empty_short_circuit_and_streaming_write(
    lakehouse_dirs: dict[str, Path],
) -> None:
    sink = QuarantineSink(lakehouse_dirs["quarantine"])

    empty_lf = pl.DataFrame(schema={"shard_id": pl.String, "quarantine_reason": pl.String}).lazy()
    assert sink.write_quarantine(empty_lf, dataset_name="bronze_firms_hotspots", run_id="r0") == 0
    assert list(lakehouse_dirs["quarantine"].iterdir()) == []

    bad_lf = pl.DataFrame(
        {
            "shard_id": ["81817ffffffffff", "81a8cffffffffff"],
            "quarantine_reason": ["non_negative_frp", "dtype_coercion_failed:latitude"],
        }
    ).lazy()
    count = sink.write_quarantine(bad_lf, dataset_name="bronze_firms_hotspots", run_id="r1")
    assert count == 2

    run_dir = lakehouse_dirs["quarantine"] / "dataset=bronze_firms_hotspots" / "run_id=r1"
    part_files = sorted(run_dir.glob("part-*.parquet"))
    assert len(part_files) == 1
    staging_root = lakehouse_dirs["quarantine"] / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []

    persisted = pl.read_parquet(part_files[0])
    assert persisted.height == 2
    assert persisted["quarantine_reason"].to_list() == [
        "non_negative_frp",
        "dtype_coercion_failed:latitude",
    ]

    # Repeated (dataset_name, run_id) calls must append distinct part files without clobbering
    extra_lf = pl.DataFrame(
        {
            "shard_id": ["81283ffffffffff"],
            "quarantine_reason": ["missing_acq_time"],
        }
    ).lazy()
    assert sink.write_quarantine(extra_lf, dataset_name="bronze_firms_hotspots", run_id="r1") == 1
    part_files = sorted(run_dir.glob("part-*.parquet"))
    assert len(part_files) == 2
    combined = pl.read_parquet(part_files)
    assert combined.height == 3
    assert set(combined["quarantine_reason"].to_list()) == {
        "non_negative_frp",
        "dtype_coercion_failed:latitude",
        "missing_acq_time",
    }

    def _concurrent_write(idx: int) -> int:
        lf = pl.DataFrame(
            {"shard_id": ["81817ffffffffff"], "quarantine_reason": [f"reason_{idx}"]}
        ).lazy()
        return sink.write_quarantine(lf, dataset_name="bronze_firms_hotspots", run_id="r2")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(_concurrent_write, [1, 2])) == [1, 1]
    r2_dir = lakehouse_dirs["quarantine"] / "dataset=bronze_firms_hotspots" / "run_id=r2"
    r2_parts = sorted(r2_dir.glob("part-*.parquet"))
    assert len(r2_parts) == 2
    assert sorted(pl.read_parquet(r2_parts)["quarantine_reason"].to_list()) == [
        "reason_1",
        "reason_2",
    ]
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


def test_raw_blob_store_put_verify_corruption_and_traversal_guards(
    lakehouse_dirs: dict[str, Path], tmp_path: Path
) -> None:
    store = RawBlobStore(lakehouse_dirs["raw_blobs"])

    payload = b"latitude,longitude,frp\n-10.2,-45.5,14.3\n"
    uri, digest = store.put_bytes("firms/cerrado/2025_09.csv", payload)
    assert digest == hashlib.sha256(payload).hexdigest()
    assert store.verify_checksum(uri, digest.upper())
    assert store.verify_checksum("firms/cerrado/2025_09.csv", digest)
    local_blob_path = lakehouse_dirs["raw_blobs"] / "firms" / "cerrado" / "2025_09.csv"
    assert store.verify_checksum(str(local_blob_path), digest)
    assert not store.verify_checksum(uri, "0" * 64)
    assert not store.verify_checksum("firms/cerrado/missing.csv", digest)

    # put_file streams SHA-256 identically, guards missing source, and detects tampered blobs
    with pytest.raises(BlobIntegrityError, match="does not exist"):
        store.put_file("ornl/cerrado/missing.nc", tmp_path / "does_not_exist.nc")

    src_file = tmp_path / "granule.nc"
    src_bytes = b"\x89HDF\r\n\x1a\n" + (b"modis-mask-payload" * 500)
    src_file.write_bytes(src_bytes)
    file_uri, file_digest = store.put_file("ornl/cerrado/mod14a1.nc", src_file)
    assert file_digest == hashlib.sha256(src_bytes).hexdigest()
    assert store.verify_checksum(file_uri, file_digest)

    # Corrupt stored blob in place -> verify_checksum returns False
    stored_path = lakehouse_dirs["raw_blobs"] / "ornl" / "cerrado" / "mod14a1.nc"
    stored_path.write_bytes(b"corrupted")
    assert not store.verify_checksum(file_uri, file_digest)

    # Path traversal, null bytes, drive-relative keys, and invalid URI schemes must be rejected
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")
    for unsafe_key in (
        "",
        "../escape.csv",
        "a/../../escape.csv",
        "C:escape.csv",
        "bad\x00key.csv",
        str(outside_file),
    ):
        with pytest.raises(BlobIntegrityError):
            store.put_bytes(unsafe_key, b"x")
        with pytest.raises(BlobIntegrityError):
            store.verify_checksum(unsafe_key, digest)

    with pytest.raises(BlobIntegrityError):
        store.verify_checksum(outside_file.as_uri(), digest)
    with pytest.raises(BlobIntegrityError):
        store.verify_checksum("https://example.com/blob.csv", digest)


class _InMemoryS3Client:
    """Minimal in-memory boto3-compatible S3 client for offline write-once manifest tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": hashlib.sha256(Body).hexdigest()}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        payload = self.objects.get((Bucket, Key))
        if payload is None:
            raise KeyError(f"s3://{Bucket}/{Key} not found")
        return {"Body": io.BytesIO(payload)}

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, Any]:
        _ = ContinuationToken
        matched = [
            {"Key": key, "Size": len(body)}
            for (bucket, key), body in sorted(self.objects.items())
            if bucket == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": matched, "IsTruncated": False}


def test_object_storage_repository_write_once_parts_manifests_and_uri_guards(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigurationError):
        parse_s3_uri("https://not-s3/bucket")
    with pytest.raises(ConfigurationError):
        parse_s3_uri("s3:///missing-bucket")

    fake_s3 = _InMemoryS3Client()
    repo = ObjectStorageParquetRepository(
        "s3://pyrosync-cold-bucket/lake/silver/",
        cache_dir=tmp_path / "cache",
        s3_client=fake_s3,
    )

    from datetime import UTC, date, datetime

    w_schema = arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
    now_utc = datetime(2025, 9, 9, 0, 0, tzinfo=UTC)
    row_sep = {
        "merra2_cell_key": 11,
        "shard_id": "81817ffffffffff",
        "year": 2025,
        "month": 9,
        "obs_date": date(2025, 9, 8),
        "merra2_lat": -9.0,
        "merra2_lon": -45.625,
        "t2m_c": 29.0,
        "rh2m_pct": 40.0,
        "ws10m_ms": 3.5,
        "wd10m_deg": 120.0,
        "prectotcorr_mm_day": 0.0,
        "gwettop_frac": 0.3,
        "gwetroot_frac": 0.4,
        "vpd_kpa": 2.4,
        "dryness_index_composite": 0.7,
        "processing_tier": "REANALYSIS",
        "ingestion_id": "w-1",
        "ingested_at_utc": now_utc,
    }
    row_oct = {
        **row_sep,
        "merra2_cell_key": 12,
        "month": 10,
        "obs_date": date(2025, 10, 1),
        "ingestion_id": "w-2",
    }

    written_1, touched_1 = repo.write_partitioned_atomic_tracked(
        pl.DataFrame([row_sep, row_oct], schema=w_schema).lazy(),
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="run-1",
    )
    assert written_1 == 2
    assert touched_1 == (("81817ffffffffff", 2025, 10), ("81817ffffffffff", 2025, 9))

    sep_manifest_key = (
        "lake/silver/silver_meteorology_daily/"
        "shard_id=81817ffffffffff/year=2025/month=9/_manifest.json"
    )
    manifest_1 = json.loads(
        fake_s3.objects[("pyrosync-cold-bucket", sep_manifest_key)].decode("utf-8")
    )
    assert manifest_1["run_id"] == "run-1"
    assert len(manifest_1["files"]) == 1
    first_part_key = manifest_1["files"][0]
    assert "part-run-1-" in first_part_key and first_part_key.endswith(".parquet")

    # Replace only September (1 updated row); old part key stays write-once & October is intact
    written_2 = repo.write_partitioned_atomic(
        pl.DataFrame([{**row_sep, "t2m_c": 31.5}], schema=w_schema).lazy(),
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        SILVER_WEATHER_ARROW_SCHEMA,
        run_id="run-2",
        replace_partitions=True,
        target_partitions=[("81817ffffffffff", 2025, 9)],
    )
    assert written_2 == 1
    manifest_2 = json.loads(
        fake_s3.objects[("pyrosync-cold-bucket", sep_manifest_key)].decode("utf-8")
    )
    assert manifest_2["run_id"] == "run-2"
    assert manifest_2["files"][0] != first_part_key
    assert ("pyrosync-cold-bucket", first_part_key) in fake_s3.objects

    # Scan only reads manifest-pointed objects (sees 31.5, never stale first_part_key!)
    sep_df = repo.scan_partitions(
        "silver_meteorology_daily",
        ("shard_id", "year", "month"),
        [("81817ffffffffff", 2025, 9)],
        expected_arrow_schema=SILVER_WEATHER_ARROW_SCHEMA,
    ).collect()
    assert sep_df.height == 1
    assert sep_df["t2m_c"].item() == pytest.approx(31.5)

    # Full scan finds Sep (31.5) + Oct (29.0)
    full_df = repo.scan(
        "silver_meteorology_daily", expected_arrow_schema=SILVER_WEATHER_ARROW_SCHEMA
    ).collect()
    assert full_df.height == 2

    # Unpartitioned table & missing dataset without schema raises DatasetNotInitializedError
    grid_schema = arrow_schema_to_polars(GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
    assert (
        repo.write_partitioned_atomic(
            pl.DataFrame(
                [
                    {
                        "merra2_cell_key": 7,
                        "grid_lat": -9.0,
                        "grid_lon": -45.0,
                        "grid_resolution_deg": "0.5x0.625",
                    }
                ],
                schema=grid_schema,
            ).lazy(),
            "dim_merra2_grid",
            (),
            GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
            run_id="run-unpart",
        )
        == 1
    )
    assert (
        repo.scan("dim_merra2_grid", expected_arrow_schema=GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA)
        .collect()
        .height
        == 1
    )
    with pytest.raises(DatasetNotInitializedError):
        repo.scan("never_written")
