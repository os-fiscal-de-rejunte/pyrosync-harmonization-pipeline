"""Streaming atomic Parquet dead-letter sink for quarantined records."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from pyrosync.domain.ports.repositories import QuarantineSinkPort


class QuarantineSink(QuarantineSinkPort):
    """Persists invalid or drift-quarantined LazyFrames to ZSTD Parquet without empty files."""

    def __init__(self, quarantine_dir: Path) -> None:
        self._quarantine_dir = quarantine_dir

    def write_quarantine(self, quarantine_lf: pl.LazyFrame, dataset_name: str, run_id: str) -> int:
        if quarantine_lf.limit(1).collect(engine="streaming").is_empty():
            return 0

        batch_token = uuid.uuid4().hex
        staging_dir = self._quarantine_dir / ".staging" / f"{run_id}_{batch_token}"
        staging_file = staging_dir / f"{dataset_name}.parquet"
        target_file = (
            self._quarantine_dir
            / f"dataset={dataset_name}"
            / f"run_id={run_id}"
            / f"part-{batch_token}.parquet"
        )
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            quarantine_lf.sink_parquet(
                staging_file,
                compression="zstd",
                compression_level=3,
                mkdir=True,
                engine="streaming",
            )
            with pq.ParquetFile(staging_file, memory_map=False) as pf:
                row_count = int(pf.metadata.num_rows)
            target_file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging_file, target_file)
            return row_count
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
