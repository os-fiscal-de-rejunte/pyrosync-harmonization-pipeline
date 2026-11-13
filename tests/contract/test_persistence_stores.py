"""Contract tests for QuarantineSink and RawBlobStore SHA-256 integrity."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pytest

from pyrosync.domain.exceptions import BlobIntegrityError
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink


def test_quarantine_sink_empty_short_circuit_and_streaming_write(
    lakehouse_dirs: dict[str, Path],
) -> None:
    sink = QuarantineSink(lakehouse_dirs["quarantine"])

    empty_lf = pl.DataFrame(schema={"region_id": pl.String, "quarantine_reason": pl.String}).lazy()
    assert sink.write_quarantine(empty_lf, dataset_name="bronze_firms_hotspots", run_id="r0") == 0
    assert list(lakehouse_dirs["quarantine"].iterdir()) == []

    bad_lf = pl.DataFrame(
        {
            "region_id": ["cerrado_matopiba", "pantanal_basin"],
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
            "region_id": ["california_sierra"],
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
            {"region_id": ["cerrado_matopiba"], "quarantine_reason": [f"reason_{idx}"]}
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
