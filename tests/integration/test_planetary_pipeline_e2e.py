"""End-to-end planetary sharding, cold/hot tiering, ML feature, and CLI integration tests."""

from __future__ import annotations

import asyncio
import io
import re
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import polars as pl
import psycopg
import pytest
import respx
from typer.testing import CliRunner

import pyrosync.infrastructure.config.container as container_mod
from pyrosync.application.coordination.async_dispatcher import AsyncDispatcher
from pyrosync.application.coordination.partition_planner import PartitionPlanner
from pyrosync.application.coordination.pipeline_runner import PipelineRunner
from pyrosync.application.coordination.watermark_service import WatermarkService
from pyrosync.application.dto.requests import RunPipelineRequest
from pyrosync.application.use_cases.bronze_ingestion import BronzeIngestionUseCase
from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.application.use_cases.gold_harmonization import GoldHarmonizationUseCase
from pyrosync.application.use_cases.gold_ml_features import GoldMLFeatureUseCase
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.cli.main import app
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_FIRMS_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit, PartitionWatermark, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SensorFamily, SourceAPI
from pyrosync.domain.models.value_objects import (
    DateWindow,
    GeoSpan,
    IngestionAudit,
    SpatialTile,
)
from pyrosync.domain.ports.extractors import DataAvailabilityPort, DataExtractorPort
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.yaml_loader import load_sensors
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    SinusoidalTileResolver,
)
from pyrosync.infrastructure.extractors.cmr_mod44b_extractor import CmrMod44bExtractor
from pyrosync.infrastructure.harmonization.empirical_frp_strategy import (
    EmpiricalPowerLawFrpStrategy,
)
from pyrosync.infrastructure.harmonization.h3_grid_strategy import H3HexGridStrategy
from pyrosync.infrastructure.harmonization.sp_nrt_watermark_strategy import (
    WatermarkSupersedingStrategy,
)
from pyrosync.infrastructure.harmonization.st_dbscan_strategy import STDBSCANEventStrategy
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.object_storage_repository import (
    ObjectStorageParquetRepository,
)
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink
from pyrosync.infrastructure.persistence.selective_hot_sink import (
    BoundedHotTierSyncPolicy,
    SelectiveHotGoldMirrorRepository,
)
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.sharding.land_shard_registry import LandShardRegistry
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
)
from pyrosync.infrastructure.transformers.silver_firms_transformer import SilverFirmsTransformer
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer
from pyrosync.infrastructure.transformers.silver_masks_transformer import SilverMasksTransformer
from pyrosync.infrastructure.transformers.silver_weather_transformer import SilverWeatherTransformer

_RUNNER = CliRunner()


def _copy_configs(cfg_dir: Path, repo_root: Path) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("settings.yaml", "harmonization.yaml", "sensors.yaml", "shards.yaml"):
        (cfg_dir / name).write_text(
            (repo_root / "configs" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )


def _install_fast_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    t_now = [0.0]

    async def _fast_sleep(seconds: float) -> None:
        t_now[0] += max(0.0, seconds)

    orig_limiter = TokenBucketRateLimiter

    def _make(capacity: float, refill_rate_per_sec: float, **kwargs: Any) -> TokenBucketRateLimiter:
        return orig_limiter(
            capacity,
            refill_rate_per_sec,
            **{**kwargs, "now_fn": lambda: t_now[0], "sleep_fn": _fast_sleep},
        )

    monkeypatch.setattr(container_mod, "TokenBucketRateLimiter", _make)


class _InMemoryS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": f'"{len(Body)}"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(f"Missing S3 key: s3://{Bucket}/{Key}")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, Any]:
        _ = ContinuationToken
        matched = sorted(k for (b, k) in self.objects if b == Bucket and k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in matched], "IsTruncated": False}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}


class _FakePgCopy:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __enter__(self) -> _FakePgCopy:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def write(self, data: bytes | str) -> None:
        self._chunks.append(data.encode("utf-8") if isinstance(data, str) else bytes(data))


class _FakePgCursor:
    def __init__(self, conn: _FakePgConnection) -> None:
        self._conn = conn
        self._rows: list[tuple[Any, ...]] = []
        self.rowcount = 0

    def __enter__(self) -> _FakePgCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> None:
        q = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._conn.executed.append((q, params))
        if "information_schema.columns" in q and isinstance(params, tuple) and len(params) == 2:
            cols = self._conn.existing_columns.get((str(params[0]), str(params[1])), [])
            self._rows = [(c,) for c in cols]
            self.rowcount = len(self._rows)
        elif q.startswith("DELETE FROM "):
            self._rows = []
            self.rowcount = self._conn.delete_rowcount
        else:
            self._rows = []
            self.rowcount = 0

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def executemany(self, query: Any, params_seq: Any) -> None:
        q = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._conn.executed.append((q, list(params_seq)))

    def copy(self, query: Any) -> _FakePgCopy:
        q = query.as_string(None) if hasattr(query, "as_string") else str(query)
        chunks: list[bytes] = []
        self._conn.copied.append((q, chunks))
        return _FakePgCopy(chunks)


class _FakePgConnection:
    def __init__(
        self,
        *,
        existing_columns: dict[tuple[str, str], list[str]] | None = None,
        delete_rowcount: int = 2,
    ) -> None:
        self.closed = False
        self.committed = 0
        self.existing_columns = dict(existing_columns or {})
        self.delete_rowcount = delete_rowcount
        self.executed: list[tuple[str, Any]] = []
        self.copied: list[tuple[str, list[bytes]]] = []

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self)

    def commit(self) -> None:
        self.committed += 1

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


async def test_planetary_container_s3_and_selective_hot_gold_wiring(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _copy_configs(cfg_dir, repo_root)
    lake_dir = tmp_path / "lake"

    monkeypatch.setenv("PYROSYNC_COLD_BACKEND", "s3")
    monkeypatch.delenv("PYROSYNC_COLD_STORE_URI", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ConfigurationError, match="PYROSYNC_COLD_STORE_URI"):
        build_container(data_dir=lake_dir, config_dir=cfg_dir, require_credentials=False)

    fake_s3 = _InMemoryS3Client()
    fake_boto3 = ModuleType("boto3")
    fake_boto3.client = lambda *_a, **_k: fake_s3  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    pg_conns: list[_FakePgConnection] = []

    def _connect(*_a: Any, **_k: Any) -> _FakePgConnection:
        c = _FakePgConnection()
        pg_conns.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", _connect)
    monkeypatch.setenv("PYROSYNC_COLD_STORE_URI", "s3://pyrosync-cold/lake")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:pw@ep-hot.neon.tech/neondb")

    container = build_container(data_dir=lake_dir, config_dir=cfg_dir, require_credentials=False)
    try:
        assert isinstance(container.bronze_repo, ObjectStorageParquetRepository)
        assert isinstance(container.silver_repo, ObjectStorageParquetRepository)
        assert isinstance(container.gold_repo, SelectiveHotGoldMirrorRepository)
        assert isinstance(container.gold_ml_features, GoldMLFeatureUseCase)
        assert isinstance(container.hot_policy, BoundedHotTierSyncPolicy)

        # Writing Bronze, cold dim_weather, and cold ml_grid_daily_features must NOT touch Neon
        bronze_schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        container.bronze_repo.write_partitioned_atomic(
            pl.LazyFrame(schema=bronze_schema),
            "bronze_firms_hotspots",
            ["shard_id", "year", "month"],
            BRONZE_FIRMS_ARROW_SCHEMA,
            run_id="cold-bronze",
        )
        weather_schema = arrow_schema_to_polars(GOLD_DIM_WEATHER_ARROW_SCHEMA)
        container.gold_repo.write_partitioned_atomic(
            pl.LazyFrame(schema=weather_schema),
            "dim_weather",
            ["shard_id", "year", "month"],
            GOLD_DIM_WEATHER_ARROW_SCHEMA,
            run_id="cold-weather",
        )
        ml_schema = arrow_schema_to_polars(GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA)
        container.gold_repo.write_partitioned_atomic(
            pl.LazyFrame(schema=ml_schema),
            "ml_grid_daily_features",
            ["shard_id", "year", "month"],
            GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
            run_id="cold-ml",
        )
        assert pg_conns == []

        # Writing dim_h3_cell projects cleanly to HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA
        h3_schema = arrow_schema_to_polars(GOLD_DIM_H3_CELL_ARROW_SCHEMA)
        sample_h3 = pl.DataFrame(
            [
                {
                    "h3_cell_sk": 123,
                    "shard_id": "81817ffffffffff",
                    "h3_index": "86817264fffffff",
                    "grid_resolution": 6,
                    "h3_index_res5_parent": "85817267fffffff",
                    "h3_index_res6_parent": "86817264fffffff",
                    "centroid_lat": -8.75,
                    "centroid_lon": -45.5,
                    "cell_area_km2": 36.1,
                    "merra2_cell_key": 10,
                    "biome_group": "SAVANNA",
                    "is_polar_ice": False,
                    "static_water_mask": False,
                }
            ],
            schema=h3_schema,
        ).lazy()
        container.gold_repo.write_partitioned_atomic(
            sample_h3,
            "dim_h3_cell",
            ["shard_id"],
            GOLD_DIM_H3_CELL_ARROW_SCHEMA,
            run_id="hot-h3",
            target_partitions=[("81817ffffffffff",)],
        )
        assert len(pg_conns) == 1
        copy_sql = pg_conns[0].copied[0][0]
        for col in HOT_GOLD_DIM_H3_CELL_ARROW_SCHEMA.names:
            assert f'"{col}"' in copy_sql
        for cold_only_col in (
            "h3_index_res5_parent",
            "h3_index_res6_parent",
            "cell_area_km2",
            "merra2_cell_key",
        ):
            assert f'"{cold_only_col}"' not in copy_sql
    finally:
        await container.aclose()


class _StubAvailability(DataAvailabilityPort):
    async def fetch_sp_max_dates(self) -> dict[str, date]:
        return {"MODIS_SP": date(2025, 9, 10), "VIIRS_SNPP_SP": date(2025, 9, 10)}


class _TwoShardFirmsExtractor(DataExtractorPort):
    def __init__(self, shard_points: dict[str, tuple[float, float]]) -> None:
        self._shard_points = shard_points

    @property
    def source_api(self) -> SourceAPI:
        return SourceAPI.FIRMS

    async def extract_partition(
        self,
        shard: SpatialShardSpec,
        window: DateWindow,
        tile: SpatialTile | None,
        product: str,
        tier: ProcessingTier,
        run_id: str,
    ) -> tuple[pl.LazyFrame, IngestionAudit]:
        _ = tile
        lat, lon = self._shard_points[shard.shard_id]
        part_key = f"shard_id={shard.shard_id}/year={window.start.year}/month={window.start.month}"
        audit = IngestionAudit(
            ingestion_id=f"stub-{shard.shard_id}-{run_id}",
            ingested_at_utc=datetime(2025, 9, 12, tzinfo=UTC),
            source_api=SourceAPI.FIRMS,
            source_endpoint="stub://firms",
            source_product=product,
            processing_tier=tier,
            partition_key=part_key,
            payload_checksum_sha256="a" * 64,
            raw_blob_uri=None,
        )
        schema = arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        if product != "MODIS_SP":
            return pl.LazyFrame(schema=schema), audit
        row = {
            "ingestion_id": audit.ingestion_id,
            "ingested_at_utc": audit.ingested_at_utc,
            "source_api": SourceAPI.FIRMS.value,
            "source_endpoint": audit.source_endpoint,
            "source_product": product,
            "processing_tier": tier.value,
            "partition_key": part_key,
            "payload_checksum_sha256": audit.payload_checksum_sha256,
            "raw_blob_uri": None,
            "shard_id": shard.shard_id,
            "year": window.start.year,
            "month": window.start.month,
            "latitude": lat,
            "longitude": lon,
            "bright_mir_raw_k": 332.0,
            "bright_tir_raw_k": 295.0,
            "scan": 1.0,
            "track": 1.0,
            "acq_date": window.start.isoformat(),
            "acq_time": "1400",
            "satellite": "T",
            "instrument": "MODIS",
            "confidence_raw": "92",
            "version": "6.1",
            "frp": 25.0,
            "daynight": "D",
            "type_raw": 0,
        }
        return pl.DataFrame([row], schema=schema).lazy(), audit


async def test_pipeline_runner_7step_with_ml_features_and_hot_ttl_pruning(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    registry = LandShardRegistry(
        cache_dir=tmp_path / "land_shards",
        shard_resolution=1,
    )
    antimeridian_shards = registry.shards_for_bbox(
        GeoSpan(west=175.0, south=64.0, east=-175.0, north=68.0)
    )
    assert len(antimeridian_shards) >= 2
    s_west, s_east = antimeridian_shards[0], antimeridian_shards[1]
    selected_shards = (s_west, s_east)
    shard_points = {
        s_west.shard_id: (s_west.center_lat, s_west.center_lon),
        s_east.shard_id: (s_east.center_lat, s_east.center_lon),
    }

    sensors = [
        s for s in load_sensors(repo_root / "configs") if s.sensor_family == SensorFamily.MODIS
    ]
    bronze_repo = AtomicPartitionedParquetRepository(tmp_path / "bronze")
    silver_repo = AtomicPartitionedParquetRepository(tmp_path / "silver")
    gold_repo = AtomicPartitionedParquetRepository(tmp_path / "gold")
    db_path = tmp_path / "state.db"
    checkpoints = SqliteCheckpointStore(db_path)
    logger = StructlogTelemetryLogger(component="test")
    metrics = InMemoryMetricsCollector()
    dispatcher = AsyncDispatcher(checkpoints, logger, metrics)

    try:
        watermarks = WatermarkService(checkpoints, _StubAvailability(), sp_safety_lag_days=2)
        planner = PartitionPlanner(SinusoidalTileResolver())
        bronze_uc = BronzeIngestionUseCase(
            extractors={SourceAPI.FIRMS: _TwoShardFirmsExtractor(shard_points)},
            bronze_repo=bronze_repo,
            checkpoint_store=checkpoints,
            planner=planner,
            watermark_service=watermarks,
            dispatcher=dispatcher,
            shards=selected_shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
        )
        silver_uc = SilverCleaningUseCase(
            bronze_repo=bronze_repo,
            silver_repo=silver_repo,
            quarantine_sink=QuarantineSink(tmp_path / "quarantine"),
            transformers={
                "firms": SilverFirmsTransformer(h3_res=6, sub_h3_res=8),
                "masks": SilverMasksTransformer(h3_res=6),
                "weather": SilverWeatherTransformer(),
                "land": SilverLandTransformer(),
            },
            shards=selected_shards,
            logger=logger,
            metrics=metrics,
            shard_registry=registry,
        )
        gold_dims = GoldDimensionBuilderUseCase(silver_repo, gold_repo, grid_resolution=6)
        gold_harm = GoldHarmonizationUseCase(
            silver_repo=silver_repo,
            gold_repo=gold_repo,
            temporal_strategy=WatermarkSupersedingStrategy(),
            spatial_grid_strategy=H3HexGridStrategy(),
            frp_calibration_strategy=EmpiricalPowerLawFrpStrategy(),
            clustering_strategy=STDBSCANEventStrategy(),
            h3_resolution=6,
            sub_h3_resolution=8,
        )
        gold_ml = GoldMLFeatureUseCase(gold_repo)
        pruned_dates: list[date] = []

        def _prune_spy(as_of: date) -> dict[str, int]:
            pruned_dates.append(as_of)
            return {"fact_fire_detections": 1}

        runner = PipelineRunner(
            gold_dimensions=gold_dims,
            bronze_ingestion=bronze_uc,
            silver_cleaning=silver_uc,
            gold_harmonization=gold_harm,
            watermark_service=watermarks,
            shards=selected_shards,
            sensors=sensors,
            logger=logger,
            metrics=metrics,
            gold_ml_features=gold_ml,
            shard_registry=registry,
            hot_prune_fn=_prune_spy,
        )
        report = await runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 5),
                end_date=date(2025, 9, 6),
                shard_ids=(s_west.shard_id, s_east.shard_id),
                source_apis=(SourceAPI.FIRMS,),
                include_static=False,
                run_id="e2e-7step",
            ),
            today=date(2025, 9, 10),
        )
        assert report.succeeded is True
        assert report.ml_features is not None
        assert report.ml_features.units_succeeded == 2
        assert report.ml_features.total_rows_written > 0
        assert pruned_dates == [date(2025, 9, 10)]

        ml_df = gold_repo.scan(
            "ml_grid_daily_features",
            expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
        ).collect()
        assert not ml_df.is_empty()
        assert set(ml_df["shard_id"].unique().to_list()) == {s_west.shard_id, s_east.shard_id}

        events_df = gold_repo.scan(
            "dim_fire_event",
            expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
        ).collect()
        assert events_df.height == events_df.select("fire_event_key").n_unique()
    finally:
        dispatcher.close()


def _setup_mock_firms_and_power_http(respx_router: respx.Router) -> None:
    def _avail(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="\n".join(
                [
                    "data_id,min_date,max_date",
                    "MODIS_SP,2000-11-01,2025-09-10",
                    "VIIRS_SNPP_SP,2012-01-20,2025-09-10",
                ]
            ),
        )

    firms_area_re = re.compile(
        r"^https://firms\.modaps\.eosdis\.nasa\.gov/api/area/csv/[^/]+/"
        r"(?P<product>[^/]+)/[^/]+/(?P<days>\d+)/(?P<start>\d{4}-\d{2}-\d{2})$"
    )

    def _area(request: httpx.Request, **_: Any) -> httpx.Response:
        m = firms_area_re.match(str(request.url))
        assert m is not None
        prod = m.group("product")
        is_sp = prod.endswith("_SP")
        header = (
            "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,"
            "instrument,confidence,version,bright_t31,frp,daynight" + (",type" if is_sp else "")
        )
        rows = [header]
        if prod == "MODIS_SP":
            rows.append(
                "-8.7508,-45.5015,328.4,1.10,1.05,2025-09-05,0430,T,MODIS,88,6.1,294.0,22.5,N,0"
            )
            rows.append(
                "-8.7510,-45.5018,330.0,1.10,1.05,2025-09-05,0440,A,MODIS,90,6.1,294.5,24.0,N,0"
            )
        return httpx.Response(200, text="\n".join(rows) + "\n")

    def _power(_: httpx.Request) -> httpx.Response:
        dates = ["20250905", "20250906"]
        params = {
            "T2M": {d: 28.0 for d in dates},
            "RH2M": {d: 35.0 for d in dates},
            "WS10M": {d: 3.0 for d in dates},
            "WD10M": {d: 90.0 for d in dates},
            "PRECTOTCORR": {d: 0.0 for d in dates},
            "GWETTOP": {d: 0.25 for d in dates},
            "GWETROOT": {d: 0.40 for d in dates},
        }
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [lon, lat, 400.0]},
                        "properties": {"parameter": params},
                    }
                    for lat in (-10.0, -9.0, -8.0)
                    for lon in (-47.0, -45.625, -44.375)
                ],
            },
        )

    respx_router.get(
        re.compile(
            r"^https://firms\.modaps\.eosdis\.nasa\.gov/api/data_availability/csv/[^/]+/all$"
        )
    ).mock(side_effect=_avail)
    respx_router.get(firms_area_re).mock(side_effect=_area)
    respx_router.get(
        re.compile(r"^https://power\.larc\.nasa\.gov/api/temporal/daily/regional.*$")
    ).mock(side_effect=_power)


@respx.mock
def test_planetary_cli_commands_and_hot_tier_guards(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fast_limiter(monkeypatch)
    _setup_mock_firms_and_power_http(respx.mock)

    cfg_dir = tmp_path / "cfg"
    _copy_configs(cfg_dir, repo_root)
    lake_dir = tmp_path / "lake"

    monkeypatch.setenv("FIRMS_MAP_KEY", "test_firms_key")
    monkeypatch.setenv("PYROSYNC_WEATHER_SOURCE", "power_rest")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # 1. seed-shards CLI command builds land_shards_res1.parquet + sinusoidal_tile_shard_map.parquet
    res_seed = _RUNNER.invoke(
        app,
        ["seed-shards", "--rebuild", "--data-dir", str(lake_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_seed.exit_code == 0, res_seed.output
    assert (lake_dir / "reference" / "land_shards" / "land_shards_res1.parquet").exists()
    assert (lake_dir / "reference" / "land_shards" / "sinusoidal_tile_shard_map.parquet").exists()

    # 2. Mutually exclusive --global and --shard fails cleanly
    res_conflict = _RUNNER.invoke(
        app,
        [
            "run-all",
            "--start-date",
            "2025-09-05",
            "--end-date",
            "2025-09-06",
            "--global",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_conflict.exit_code != 0

    # 3. run-all with --aoi-preset cerrado_matopiba runs end-to-end including ML features
    res_run = _RUNNER.invoke(
        app,
        [
            "run-all",
            "--start-date",
            "2025-09-05",
            "--end-date",
            "2025-09-06",
            "--aoi-preset",
            "cerrado_matopiba",
            "--source-api",
            "FIRMS",
            "--source-api",
            "POWER",
            "--no-include-static",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_run.exit_code == 0, res_run.output

    gold_repo = AtomicPartitionedParquetRepository(lake_dir / "gold")
    ml_grid_df = gold_repo.scan(
        "ml_grid_daily_features",
        expected_arrow_schema=GOLD_ML_GRID_DAILY_FEATURES_ARROW_SCHEMA,
    ).collect()
    assert not ml_grid_df.is_empty()

    # 4. build-ml-features & build-training-set CLI commands
    res_ml = _RUNNER.invoke(
        app,
        [
            "build-ml-features",
            "--start-date",
            "2025-09-05",
            "--end-date",
            "2025-09-06",
            "--aoi-preset",
            "cerrado_matopiba",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_ml.exit_code == 0, res_ml.output

    res_train = _RUNNER.invoke(
        app,
        [
            "build-training-set",
            "--year",
            "2025",
            "--aoi-preset",
            "cerrado_matopiba",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    train_df = gold_repo.scan(
        "ml_training_samples",
        expected_arrow_schema=GOLD_ML_TRAINING_SAMPLES_ARROW_SCHEMA,
    ).collect()
    assert isinstance(train_df, pl.DataFrame)

    # 5. sync-db guards + default hot Gold mode + --hot-window-days + --force-cold-sync + drift
    pg_conns: list[_FakePgConnection] = []

    def _connect(*_a: Any, **_k: Any) -> _FakePgConnection:
        c = _FakePgConnection()
        pg_conns.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", _connect)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:pw@ep-hot.neon.tech/neondb")

    # Blocking bronze/silver without --force-cold-sync
    res_guard = _RUNNER.invoke(
        app,
        [
            "sync-db",
            "--layer",
            "bronze",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_guard.exit_code == 1
    assert "--force-cold-sync" in res_guard.output

    # Default sync-db (defaults to --layer gold hot tier + TTL pruning)
    res_hot_sync = _RUNNER.invoke(
        app,
        [
            "sync-db",
            "--hot-window-days",
            "7",
            "--as-of-date",
            "2025-09-10",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_hot_sync.exit_code == 0, res_hot_sync.output
    assert len(pg_conns) == 1
    delete_queries = [q for q, _ in pg_conns[0].executed if q.startswith("DELETE FROM ")]
    assert any('"fact_fire_detections"' in q for q in delete_queries)
    copied_sql = "\n".join(q for q, _ in pg_conns[0].copied)
    assert '"gold"."dim_weather"' not in copied_sql
    assert '"gold"."ml_grid_daily_features"' not in copied_sql

    # Explicit --layer all --force-cold-sync succeeds across Bronze, Silver, and full Gold
    res_cold_sync = _RUNNER.invoke(
        app,
        [
            "sync-db",
            "--layer",
            "all",
            "--force-cold-sync",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_cold_sync.exit_code == 0, res_cold_sync.output
    all_copied_sql = "\n".join(q for q, _ in pg_conns[1].copied)
    assert '"bronze"."bronze_firms_hotspots"' in all_copied_sql
    assert '"silver"."silver_firms_detections"' in all_copied_sql
    assert '"gold"."dim_weather"' in all_copied_sql

    # Legacy region_id drift raises without flag and recreates with --recreate-on-schema-drift
    drifted_conns: list[_FakePgConnection] = []

    def _connect_drifted(*_a: Any, **_k: Any) -> _FakePgConnection:
        c = _FakePgConnection(
            existing_columns={("gold", "dim_h3_cell"): ["h3_cell_sk", "region_id"]}
        )
        drifted_conns.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", _connect_drifted)
    res_drift_fail = _RUNNER.invoke(
        app,
        ["sync-db", "--data-dir", str(lake_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_drift_fail.exit_code == 1

    res_drift_recreate = _RUNNER.invoke(
        app,
        [
            "sync-db",
            "--recreate-on-schema-drift",
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_drift_recreate.exit_code == 0, res_drift_recreate.output
    assert any(
        'DROP TABLE IF EXISTS "gold"."dim_h3_cell" CASCADE' in q
        for q, _ in drifted_conns[-1].executed
    )


async def test_cmr_mod44b_extractor_marks_failed_on_cancelled_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "state.db"
    checkpoints = SqliteCheckpointStore(db_path)
    raw_blobs = RawBlobStore(tmp_path / "blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "lut", shard_resolution=1)
    async with httpx.AsyncClient() as http_client:
        res_client = ResilientHttpClient(
            http_client,
            rate_limiter=TokenBucketRateLimiter(capacity=10.0, refill_rate_per_sec=10.0),
            max_concurrency=2,
            max_attempts=1,
        )
        extractor = CmrMod44bExtractor(
            res_client,
            res_client,
            raw_blobs,
            checkpoints,
            lut_store,
            grid_resolution=6,
        )

        async def _fake_search(*_a: Any, **_k: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    granule_id="MOD44B.A2025065.h12v10.061",
                    tile_id="h12v10",
                    time_start=datetime(2025, 3, 6, tzinfo=UTC),
                    download_url="https://example.org/mod44b.hdf",
                )
            ]

        async def _cancel_download(*_a: Any, **_k: Any) -> tuple[Path, str]:
            raise asyncio.CancelledError("user cancelled")

        monkeypatch.setattr(
            "pyrosync.infrastructure.extractors.cmr_mod44b_extractor.search_cmr_granules",
            _fake_search,
        )
        monkeypatch.setattr(res_client, "stream_to_file", _cancel_download)

        unit = GlobalWorkUnit(
            unit_id="mod44b-cancel-test",
            source_api=SourceAPI.APPEEARS,
            product="MOD44B.061",
            tier=ProcessingTier.STATIC,
            window=DateWindow(date(2025, 1, 1), date(2025, 1, 1)),
            tile_id="h12v10",
            target_shards=("81817ffffffffff",),
        )
        with pytest.raises(asyncio.CancelledError):
            await extractor.extract_global_batch(unit, "cancel-run")

    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT status FROM tile_granules WHERE tile_id = ? AND product = ?",
            ("h12v10", "MOD44B.061"),
        ).fetchone()
    assert row is not None
    assert row[0] == "FAILED"


def test_standalone_harmonize_cli_propagates_dirty_neighbor_shards(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    import h3

    cfg_dir = tmp_path / "cfg"
    _copy_configs(cfg_dir, repo_root)
    lake_dir = tmp_path / "lake"

    registry = LandShardRegistry(cache_dir=tmp_path / "land_shards", shard_resolution=1)
    land_ids = {s.shard_id for s in registry.all_land_shards()}
    c0 = h3.latlng_to_cell(-8.75, -45.5, 1)
    nb = next(n for n in h3.grid_ring(c0, 1) if n in land_ids)
    lat0, lon0 = h3.cell_to_latlng(c0)
    lat1, lon1 = h3.cell_to_latlng(nb)
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = (lo + hi) / 2.0
        cur = h3.latlng_to_cell(lat0 + mid * (lat1 - lat0), lon0 + mid * (lon1 - lon0), 1)
        if cur == c0:
            lo = mid
        else:
            hi = mid
    lat_a, lon_a = lat0 + lo * (lat1 - lat0), lon0 + lo * (lon1 - lon0)
    lat_b, lon_b = lat0 + hi * (lat1 - lat0), lon0 + hi * (lon1 - lon0)
    shard_a = h3.latlng_to_cell(lat_a, lon_a, 1)
    shard_b = h3.latlng_to_cell(lat_b, lon_b, 1)
    assert shard_a == c0 and shard_b != shard_a and shard_b in land_ids

    silver_repo = AtomicPartitionedParquetRepository(lake_dir / "silver")
    silver_schema = arrow_schema_to_polars(SILVER_FIRMS_ARROW_SCHEMA)
    now_ts = datetime(2025, 9, 10, 0, 0, tzinfo=UTC)

    def _det_row(
        nk: int,
        sid: str,
        lat: float,
        lon: float,
        acq_dt: datetime,
        *,
        tier: str = "SP",
    ) -> dict[str, Any]:
        return {
            "detection_nk": nk,
            "shard_id": sid,
            "year": 2025,
            "month": 9,
            "acq_date": acq_dt.date(),
            "acq_datetime_utc": acq_dt,
            "local_solar_hour": 9.0,
            "diurnal_window": "MORNING_DAY",
            "sensor_family": "MODIS",
            "sensor_code": "MODIS_TERRA",
            "instrument": "MODIS",
            "satellite": "Terra",
            "source_product": f"MODIS_{tier}",
            "processing_tier": tier,
            "is_provisional": tier == "NRT",
            "latitude": lat,
            "longitude": lon,
            "h3_cell_sk": h3.str_to_int(h3.latlng_to_cell(lat, lon, 6)),
            "h3_index_res7": h3.latlng_to_cell(lat, lon, 7),
            "h3_index_res8": h3.latlng_to_cell(lat, lon, 8),
            "bright_mir_k": 330.0,
            "bright_tir_k": 295.0,
            "scan_km": 1.0,
            "track_km": 1.0,
            "pixel_area_km2": 1.0,
            "est_scan_angle_deg": 0.0,
            "frp_mw": 25.0,
            "frp_density_mw_km2": 25.0,
            "confidence_pct": 90,
            "confidence_tier": "HIGH",
            "thermal_anomaly_type": 0,
            "daynight": "D",
            "ingestion_id": f"seed-{nk}",
            "ingested_at_utc": now_ts,
            "payload_checksum_sha256": f"sha-{nk}",
        }

    # Pre-seed neighbor shard_b Silver (1 SP + 1 stale NRT at 12:10) & harmonize shard_b first
    silver_repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                _det_row(201, shard_b, lat_b, lon_b, datetime(2025, 9, 2, 12, 10, tzinfo=UTC)),
                _det_row(
                    202, shard_b, lat_b, lon_b, datetime(2025, 9, 2, 12, 10, tzinfo=UTC), tier="NRT"
                ),
            ],
            schema=silver_schema,
        ).lazy(),
        "silver_firms_detections",
        ["shard_id", "year", "month"],
        SILVER_FIRMS_ARROW_SCHEMA,
        "seed-b",
        replace_partitions=True,
        target_partitions=[(shard_b, 2025, 9)],
    )
    checkpoints = SqliteCheckpointStore(lake_dir / "checkpoints" / "pyrosync_state.db")

    checkpoints.upsert_watermark(
        PartitionWatermark(
            sensor_family=SensorFamily.MODIS,
            shard_id=shard_b,
            sp_finalized_watermark=date(2025, 9, 5),
            nrt_watermark=date(2025, 9, 5),
            last_availability_max_sp=date(2025, 9, 10),
            updated_at_utc=now_ts,
        )
    )
    res_b = _RUNNER.invoke(
        app,
        [
            "harmonize",
            "--start-date",
            "2025-09-01",
            "--end-date",
            "2025-09-03",
            "--shard",
            shard_b,
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_b.exit_code == 0, res_b.output

    # Now shard_a receives an earlier (12:00) cross-border hotspot and runs standalone `harmonize`
    silver_repo.write_partitioned_atomic(
        pl.DataFrame(
            [
                _det_row(101, shard_a, lat_a, lon_a, datetime(2025, 9, 2, 12, 0, tzinfo=UTC)),
            ],
            schema=silver_schema,
        ).lazy(),
        "silver_firms_detections",
        ["shard_id", "year", "month"],
        SILVER_FIRMS_ARROW_SCHEMA,
        "seed-a",
        replace_partitions=True,
        target_partitions=[(shard_a, 2025, 9)],
    )
    res_a = _RUNNER.invoke(
        app,
        [
            "harmonize",
            "--start-date",
            "2025-09-01",
            "--end-date",
            "2025-09-03",
            "--shard",
            shard_a,
            "--data-dir",
            str(lake_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_a.exit_code == 0, res_a.output

    gold_repo = AtomicPartitionedParquetRepository(lake_dir / "gold")
    facts = gold_repo.scan(
        "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
    ).collect()
    # Neighbor SP cutoff excluded shard_b's stale NRT duplicate, leaving 2 detections in 1 event
    assert facts.height == 2
    event_keys = set(facts["fire_event_key"].to_list())
    assert len(event_keys) == 1
    unified_key = next(iter(event_keys))
    assert unified_key.startswith(f"{shard_a}_20250902_")

    events = gold_repo.scan(
        "dim_fire_event",
        filters=pl.col("fire_event_key") != "-1",
        expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    ).collect()
    assert events["fire_event_key"].to_list() == [unified_key]
    assert events["detection_count"].item() == 2
