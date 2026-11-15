"""S3 / R2 object-storage Parquet repository using write-once parts and manifest pointers."""

from __future__ import annotations

import importlib
import json
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import polars as pl
import pyarrow as pa

from pyrosync.domain.contracts.arrow_schemas import arrow_schema_to_polars
from pyrosync.domain.exceptions import (
    ConfigurationError,
    DatasetNotInitializedError,
    SchemaContractViolationError,
)
from pyrosync.domain.ports.repositories import PartitionedParquetRepositoryPort
from pyrosync.infrastructure.persistence.parquet_repository import (
    _validate_staged_parquet_file,
    format_hive_relpath,
    parse_hive_relpath,
)

_MANIFEST_FILENAME = "_manifest.json"
_UNPARTITIONED_DIR = "__unpartitioned__"


class S3ObjectClientProtocol(Protocol):
    """Minimal boto3-compatible S3 interface allowing offline test injection."""

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]: ...

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, Any]: ...


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Splits an ``s3://bucket/prefix`` URI into validated ``(bucket, clean_prefix)``."""
    trimmed = uri.strip()
    parsed = urlsplit(trimmed)
    if parsed.scheme.lower() != "s3" or not parsed.netloc:
        raise ConfigurationError(f"Expected s3://bucket/prefix URI, got {uri!r}")
    bucket = parsed.netloc.strip()
    prefix = parsed.path.strip("/")
    return bucket, prefix


def _default_s3_client(endpoint_url: str | None, region_name: str) -> S3ObjectClientProtocol:
    try:
        boto3 = importlib.import_module("boto3")
    except ImportError as exc:
        raise ConfigurationError(
            "S3 cold-store backend requires optional [planetary] extra (`boto3`)"
        ) from exc
    kwargs: dict[str, Any] = {"region_name": region_name}
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    return boto3.client("s3", **kwargs)  # type: ignore[no-any-return]


class ObjectStorageParquetRepository(PartitionedParquetRepositoryPort):
    """Cold-store Hive-partitioned Parquet repository over S3 / Cloudflare R2 with manifests."""

    def __init__(
        self,
        store_uri: str,
        *,
        cache_dir: Path | None = None,
        endpoint_url: str | None = None,
        region_name: str = "us-east-1",
        s3_client: S3ObjectClientProtocol | None = None,
    ) -> None:
        self._bucket, self._prefix = parse_s3_uri(store_uri)
        self._cache_root = cache_dir or (
            Path(tempfile.gettempdir()) / "pyrosync_s3_cache" / self._bucket
        )
        self._endpoint_url = endpoint_url
        self._region_name = region_name
        self._client = s3_client

    def _s3(self) -> S3ObjectClientProtocol:
        if self._client is None:
            self._client = _default_s3_client(self._endpoint_url, self._region_name)
        return self._client

    def _dataset_prefix(self, dataset_name: str) -> str:
        return f"{self._prefix}/{dataset_name}" if self._prefix else dataset_name

    def _read_manifest(self, manifest_key: str) -> dict[str, Any] | None:
        try:
            resp = self._s3().get_object(Bucket=self._bucket, Key=manifest_key)
        except Exception:
            return None
        body = resp["Body"].read()
        raw = json.loads(body.decode("utf-8"))
        return dict(raw) if isinstance(raw, dict) else None

    def _list_manifest_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token: str | None = None
        client = self._s3()
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if token is not None:
                kwargs["ContinuationToken"] = token
            resp = client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []):
                key = str(item.get("Key", ""))
                if key.endswith(f"/{_MANIFEST_FILENAME}"):
                    keys.append(key)
            if not resp.get("IsTruncated"):
                break
            token = str(resp.get("NextContinuationToken", "")) or None
            if token is None:
                break
        return sorted(keys)

    def _materialize_manifest_files(
        self,
        dataset_name: str,
        manifest_keys: Sequence[str],
    ) -> list[str]:
        ds_prefix = self._dataset_prefix(dataset_name).rstrip("/") + "/"
        local_files: list[str] = []
        client = self._s3()
        for manifest_key in manifest_keys:
            manifest = self._read_manifest(manifest_key)
            if not manifest:
                continue
            rel_leaf = manifest_key[len(ds_prefix) :].removesuffix(f"/{_MANIFEST_FILENAME}")
            if ".." in Path(rel_leaf).parts:
                raise ConfigurationError(f"Unsafe partition path in S3 manifest: {rel_leaf!r}")
            local_leaf_dir = self._cache_root / dataset_name / rel_leaf
            local_leaf_dir.mkdir(parents=True, exist_ok=True)
            active_names: set[str] = set()
            for obj_key in manifest.get("files", []):
                key_str = str(obj_key)
                filename = key_str.rsplit("/", maxsplit=1)[-1]
                active_names.add(filename)
                dest_path = local_leaf_dir / filename
                if not dest_path.exists():
                    payload = client.get_object(Bucket=self._bucket, Key=key_str)["Body"].read()
                    tmp_dest = local_leaf_dir / f".{uuid.uuid4().hex[:8]}.tmp"
                    tmp_dest.write_bytes(payload)
                    tmp_dest.replace(dest_path)
                local_files.append(str(dest_path))
            for stale in local_leaf_dir.glob("*.parquet"):
                if stale.name not in active_names:
                    stale.unlink(missing_ok=True)
        return local_files

    def _scan_files(
        self,
        *,
        dataset_name: str,
        data_files: list[str],
        columns: Sequence[str] | None,
        filters: pl.Expr | None,
        expected_arrow_schema: pa.Schema | None,
        partition_cols: Sequence[str] | None = None,
    ) -> pl.LazyFrame:
        if not data_files:
            if expected_arrow_schema is not None:
                empty_lf = pl.LazyFrame(schema=arrow_schema_to_polars(expected_arrow_schema))
                if filters is not None:
                    empty_lf = empty_lf.filter(filters)
                return empty_lf.select(list(columns)) if columns is not None else empty_lf
            raise DatasetNotInitializedError(
                f"No committed S3 manifests under s3://{self._bucket}/{self._dataset_prefix(dataset_name)}"
            )

        use_hive = bool(partition_cols) or any("=" in Path(f).parent.name for f in data_files)
        hive_schema = (
            dict(arrow_schema_to_polars(expected_arrow_schema))
            if use_hive and expected_arrow_schema is not None
            else None
        )
        lf = pl.scan_parquet(data_files, hive_partitioning=use_hive, hive_schema=hive_schema)
        if filters is not None:
            lf = lf.filter(filters)
        if columns is not None:
            lf = lf.select(list(columns))
        elif expected_arrow_schema is not None:
            lf = lf.select(list(expected_arrow_schema.names))
        return lf

    def scan(
        self,
        dataset_name: str,
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        prefix = self._dataset_prefix(dataset_name).rstrip("/") + "/"
        manifest_keys = self._list_manifest_keys(prefix)
        data_files = self._materialize_manifest_files(dataset_name, manifest_keys)
        return self._scan_files(
            dataset_name=dataset_name,
            data_files=data_files,
            columns=columns,
            filters=filters,
            expected_arrow_schema=expected_arrow_schema,
        )

    def scan_partitions(
        self,
        dataset_name: str,
        partition_cols: Sequence[str],
        partitions: Sequence[tuple[str | int, ...]],
        columns: Sequence[str] | None = None,
        filters: pl.Expr | None = None,
        expected_arrow_schema: pa.Schema | None = None,
    ) -> pl.LazyFrame:
        if not partition_cols:
            return self.scan(
                dataset_name=dataset_name,
                columns=columns,
                filters=filters,
                expected_arrow_schema=expected_arrow_schema,
            )
        ds_prefix = self._dataset_prefix(dataset_name).rstrip("/")
        manifest_keys: list[str] = []
        seen: set[str] = set()
        for part_tuple in partitions:
            rel_posix = format_hive_relpath(partition_cols, part_tuple).as_posix()
            m_key = f"{ds_prefix}/{rel_posix}/{_MANIFEST_FILENAME}"
            if m_key not in seen:
                seen.add(m_key)
                manifest_keys.append(m_key)
        data_files = self._materialize_manifest_files(dataset_name, manifest_keys)
        return self._scan_files(
            dataset_name=dataset_name,
            data_files=data_files,
            columns=columns,
            filters=filters,
            expected_arrow_schema=expected_arrow_schema,
            partition_cols=partition_cols,
        )

    def write_partitioned_atomic(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> int:
        total_rows, _ = self.write_partitioned_atomic_tracked(
            lf=lf,
            dataset_name=dataset_name,
            partition_cols=partition_cols,
            expected_arrow_schema=expected_arrow_schema,
            run_id=run_id,
            replace_partitions=replace_partitions,
            target_partitions=target_partitions,
        )
        return total_rows

    def write_partitioned_atomic_tracked(
        self,
        lf: pl.LazyFrame,
        dataset_name: str,
        partition_cols: Sequence[str],
        expected_arrow_schema: pa.Schema,
        run_id: str,
        replace_partitions: bool = True,
        target_partitions: Sequence[tuple[str | int, ...]] | None = None,
    ) -> tuple[int, tuple[tuple[str | int, ...], ...]]:
        """Writes immutable S3 part files first, then atomically updates _manifest.json pointers."""
        if not replace_partitions and not partition_cols:
            raise ValueError("replace_partitions=False is not supported for unpartitioned datasets")

        polars_schema = arrow_schema_to_polars(expected_arrow_schema)
        aligned_lf = lf.select(list(polars_schema.names())).cast(polars_schema)

        touched_partitions: set[tuple[str | int, ...]] = set()
        if partition_cols and replace_partitions and target_partitions is not None:
            touched_partitions.update(tuple(pt) for pt in target_partitions)

        staging_dir = Path(tempfile.mkdtemp(prefix=f"pyrosync_s3_stage_{run_id}_"))
        total_rows = 0
        try:
            staged_files: list[Path] = []
            leaf_rows: dict[str, int] = {}
            is_empty = aligned_lf.limit(1).collect(engine="streaming").is_empty()
            if not is_empty:
                part_col_set = set(partition_cols)
                non_null_part_cols = [
                    f.name
                    for f in expected_arrow_schema
                    if not f.nullable and f.name in part_col_set
                ]
                if non_null_part_cols:
                    part_nulls = aligned_lf.select(
                        [pl.col(col).null_count().alias(col) for col in non_null_part_cols]
                    ).collect(engine="streaming")
                    for col_name in non_null_part_cols:
                        if int(part_nulls[col_name][0]) > 0:
                            raise SchemaContractViolationError(
                                f"Non-nullable partition column '{col_name}' "
                                f"contains nulls in {dataset_name}"
                            )
                if partition_cols:
                    aligned_lf.sink_parquet(
                        pl.PartitionBy(
                            base_path=staging_dir,
                            key=list(partition_cols),
                            include_key=False,
                        ),
                        compression="zstd",
                        compression_level=3,
                        mkdir=True,
                        engine="streaming",
                    )
                else:
                    aligned_lf.sink_parquet(
                        staging_dir / "data.parquet",
                        compression="zstd",
                        compression_level=3,
                        mkdir=True,
                        engine="streaming",
                    )
                staged_files = sorted(staging_dir.rglob("*.parquet"))
                non_part_expected = pa.schema(
                    [f for f in expected_arrow_schema if f.name not in part_col_set]
                )
                for pq_file in staged_files:
                    n_rows = _validate_staged_parquet_file(pq_file, non_part_expected)
                    total_rows += n_rows
                    if partition_cols:
                        rel_dir = pq_file.parent.relative_to(staging_dir)
                        touched_partitions.add(
                            parse_hive_relpath(rel_dir, partition_cols, expected_arrow_schema)
                        )
                        rel_posix = rel_dir.as_posix()
                    else:
                        rel_posix = _UNPARTITIONED_DIR
                    leaf_rows[rel_posix] = leaf_rows.get(rel_posix, 0) + n_rows

            self._upload_and_commit_manifests(
                dataset_name=dataset_name,
                staging_dir=staging_dir,
                staged_files=staged_files,
                leaf_rows=leaf_rows,
                partition_cols=partition_cols,
                run_id=run_id,
                replace_partitions=replace_partitions,
                target_partitions=target_partitions,
            )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

        ordered = tuple(sorted(touched_partitions, key=lambda pt: tuple(str(v) for v in pt)))
        return total_rows, ordered

    def _upload_and_commit_manifests(
        self,
        *,
        dataset_name: str,
        staging_dir: Path,
        staged_files: list[Path],
        leaf_rows: dict[str, int],
        partition_cols: Sequence[str],
        run_id: str,
        replace_partitions: bool,
        target_partitions: Sequence[tuple[str | int, ...]] | None,
    ) -> None:
        client = self._s3()
        ds_prefix = self._dataset_prefix(dataset_name).rstrip("/")
        batch_token = uuid.uuid4().hex[:8]
        uploaded_by_leaf: dict[str, list[str]] = {}

        # Step 1: Write-once upload of immutable parquet parts
        for idx, pq_file in enumerate(staged_files):
            rel_posix = (
                pq_file.parent.relative_to(staging_dir).as_posix()
                if partition_cols
                else _UNPARTITIONED_DIR
            )
            part_key = f"{ds_prefix}/{rel_posix}/part-{run_id}-{batch_token}-{idx}.parquet"
            client.put_object(Bucket=self._bucket, Key=part_key, Body=pq_file.read_bytes())
            uploaded_by_leaf.setdefault(rel_posix, []).append(part_key)

        # Step 2: Commit manifest pointers per touched/retired partition leaf
        leaves_to_commit = set(uploaded_by_leaf)
        if replace_partitions:
            if not partition_cols:
                leaves_to_commit.add(_UNPARTITIONED_DIR)
            elif target_partitions is not None:
                leaves_to_commit.update(
                    format_hive_relpath(partition_cols, pt).as_posix() for pt in target_partitions
                )

        for rel_posix in sorted(leaves_to_commit):
            manifest_key = f"{ds_prefix}/{rel_posix}/{_MANIFEST_FILENAME}"
            new_files = uploaded_by_leaf.get(rel_posix, [])
            new_rows = leaf_rows.get(rel_posix, 0)
            if not replace_partitions:
                existing = self._read_manifest(manifest_key) or {}
                files_list = [*list(existing.get("files", [])), *new_files]
                row_count = int(existing.get("rows", 0)) + new_rows
            else:
                files_list = new_files
                row_count = new_rows
            payload = json.dumps(
                {"run_id": run_id, "files": files_list, "rows": row_count},
                sort_keys=True,
            ).encode("utf-8")
            client.put_object(Bucket=self._bucket, Key=manifest_key, Body=payload)
