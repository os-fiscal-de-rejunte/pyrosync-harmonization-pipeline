from __future__ import annotations

import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path

import polars as pl
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from psycopg import sql

from pyrosync.infrastructure.persistence.lake_guard import MARKER, database_id, validate_lake
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.postgres_sink import MEDALLION_DATASET_SPECS


def _arrow_rows(rows: list[tuple], schema: pa.Schema) -> pa.Table:
    columns = []
    for index, field in enumerate(schema):
        values = [row[index] for row in rows]
        if pa.types.is_integer(field.type):
            values = [int(value) if isinstance(value, Decimal) else value for value in values]
        columns.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(columns, schema=schema)


def hydrate_lake(path: Path, dsn: str) -> None:
    path = path.resolve()
    if path.exists():
        validate_lake(path, dsn)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hidratacao-", dir=path.parent) as temporary:
        root = Path(temporary)
        lake = root / "lake"
        lake.mkdir()
        with psycopg.connect(dsn, connect_timeout=20) as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            for name, spec in MEDALLION_DATASET_SPECS.items():
                chunks = root / "chunks"
                chunks.mkdir(exist_ok=True)
                query = sql.SQL("SELECT {} FROM {}.{}").format(
                    sql.SQL(", ").join(map(sql.Identifier, spec.arrow_schema.names)),
                    sql.Identifier(spec.db_schema),
                    sql.Identifier(name),
                )
                count = 0
                with connection.cursor(name=f"hydrate_{name}") as cursor:
                    cursor.execute(query)
                    while rows := cursor.fetchmany(5000):
                        pq.write_table(
                            _arrow_rows(rows, spec.arrow_schema), chunks / f"{count}.parquet"
                        )
                        count += 1
                if count:
                    repo = AtomicPartitionedParquetRepository(lake / spec.db_schema)
                    repo.write_partitioned_atomic(
                        pl.scan_parquet(str(chunks / "*.parquet")),
                        name,
                        spec.partition_cols,
                        spec.arrow_schema,
                        "hidratacao",
                    )
                    for chunk in chunks.glob("*.parquet"):
                        chunk.unlink()
                print(f"Lakehouse: {spec.db_schema}.{name} preparado", flush=True)
        (lake / MARKER).write_text(
            json.dumps({"version": 1, "database_id": database_id(dsn)}), encoding="utf-8"
        )
        os.replace(lake, path)
