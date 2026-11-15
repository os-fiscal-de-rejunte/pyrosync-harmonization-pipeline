"""TDD unit tests for Commit 9: compact masks, 8-band MODIS COGs, 3D HDF5 fix, and CMR dedup."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import h3
import h5py
import httpx
import numpy as np
import polars_h3 as plh3
import pytest
import rasterio
import respx
from pydantic import SecretStr
from rasterio.transform import from_origin

from pyrosync.application.dto.requests import CleanRequest
from pyrosync.application.use_cases.silver_cleaning import SilverCleaningUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import GlobalWorkUnit, SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, GeoSpan, IngestionAudit
from pyrosync.infrastructure.auth.earthdata_auth import EarthdataRedirectAuth
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.modis_mask_decoder import ModisMaskDecoder
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    R_EARTH_M,
    SinusoidalH3LutStore,
    sinusoidal_tile_bounds_m,
)
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import CmrGlobalMaskExtractor
from pyrosync.infrastructure.extractors.global_land_stac_extractor import GlobalLandStacExtractor
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)
from pyrosync.infrastructure.persistence.quarantine_sink import QuarantineSink
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.telemetry.structlog_logger import (
    InMemoryMetricsCollector,
    StructlogTelemetryLogger,
)
from pyrosync.infrastructure.transformers.silver_firms_transformer import SilverFirmsTransformer
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer
from pyrosync.infrastructure.transformers.silver_masks_transformer import SilverMasksTransformer
from pyrosync.infrastructure.transformers.silver_weather_transformer import SilverWeatherTransformer


async def _instant_sleep(_: float) -> None:
    return None


def _write_sinu_multiband_tif(
    path: Path,
    bands: np.ndarray[Any, Any],
    h: int = 13,
    v: int = 9,
) -> Path:
    n_bands, height, width = bands.shape
    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(h, v)
    px_x = (x_max - x_min) / width
    px_y = (x_max - x_min) / height
    crs_proj4 = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={R_EARTH_M} +units=m +no_defs"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_bands,
        dtype=bands.dtype,
        crs=crs_proj4,
        transform=from_origin(x_min, y_max, px_x, px_y),
    ) as dst:
        dst.write(bands)
    return path


def _make_h13v09_shard() -> SpatialShardSpec:
    # Covers center of Sinusoidal h13v09 (-10..0 lat, -50..-40 lon)
    sid = str(h3.latlng_to_cell(-8.75, -45.5, 1))
    return SpatialShardSpec(
        shard_id=sid,
        shard_resolution=1,
        center_lat=-8.75,
        center_lon=-45.5,
        span=GeoSpan(west=-55.0, south=-15.0, east=-38.0, north=2.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=("h13v09",),
        is_land_bearing=True,
        is_polar_ice=False,
    )


def test_modis_mask_decoder_8_band_cog_and_missing_pyhdf_guard(tmp_path: Path) -> None:
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    shard = _make_h13v09_shard()

    fire_cube = np.full((8, 24, 24), 5, dtype=np.uint8)
    qa_cube = np.full((8, 24, 24), 0b10, dtype=np.uint8)
    frp_cube = np.full((8, 24, 24), 0.0, dtype=np.float32)
    for b in range(8):
        fire_cube[b, 16, 10] = 8 if b % 2 == 0 else 4  # fire or cloud on alternating days
        frp_cube[b, 16, 10] = 25.0 + b

    fire_tif = _write_sinu_multiband_tif(tmp_path / "fire.tif", fire_cube)
    qa_tif = _write_sinu_multiband_tif(tmp_path / "qa.tif", qa_cube)
    frp_tif = _write_sinu_multiband_tif(tmp_path / "frp.tif", frp_cube)

    from datetime import UTC, datetime

    audit = IngestionAudit(
        ingestion_id="modis-8band-1",
        ingested_at_utc=datetime(2025, 9, 10, tzinfo=UTC),
        source_api=SourceAPI.ORNL_MODIS,
        source_endpoint="https://mpc.test/modis-14A1-061/h13v09",
        source_product="MOD14A1",
        processing_tier=ProcessingTier.SP,
        partition_key="global/MOD14A1/2025-09-01/h13v09",
        payload_checksum_sha256="a" * 64,
    )
    lf = decoder.decode_cog_files(
        fire_mask_path=fire_tif,
        qa_path=qa_tif,
        max_frp_path=frp_tif,
        tile_id="h13v09",
        product="MOD14A1",
        start_obs_date=date(2025, 9, 1),
        audit=audit,
        target_shards=(shard.shard_id,),
    )
    df = lf.collect()
    assert df.schema == arrow_schema_to_polars(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)
    distinct_dates = sorted(df["obs_date"].unique().to_list())
    assert distinct_dates == [date(2025, 9, 1) + timedelta(days=d) for d in range(8)]
    assert (tmp_path / "luts" / "res6" / "24x24" / "h13v09.parquet").exists()

    # Lazy pyhdf guard must raise ConfigurationError cleanly when missing under .[dev]
    dummy_hdf = tmp_path / "MOD14A1.A2025244.h13v09.061.hdf"
    dummy_hdf.write_bytes(b"not-real-hdf4")
    with pytest.raises(ConfigurationError, match="pyhdf"):
        decoder.decode_hdf4_file(
            blob_path=dummy_hdf,
            tile_id="h13v09",
            product="MOD14A1",
            audit=audit,
            obs_date=date(2025, 9, 1),
        )


def test_hdf5_viirs_3d_slicing_and_compact_to_silver_equivalence(
    tmp_path: Path,
    synthetic_vnp14a1_hdf5: Path,
    lakehouse_dirs: dict[str, Path],
) -> None:
    shard = _make_h13v09_shard()
    decoder = Hdf5ViirsDecoder()
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    from datetime import UTC, datetime

    audit = IngestionAudit(
        ingestion_id="vnp-3d-1",
        ingested_at_utc=datetime(2025, 9, 5, tzinfo=UTC),
        source_api=SourceAPI.CMR_LPDAAC,
        source_endpoint="https://cmr.test/vnp14a1",
        source_product="VNP14A1",
        processing_tier=ProcessingTier.SP,
        partition_key=f"shard_id={shard.shard_id}/year=2025/month=9",
        payload_checksum_sha256="b" * 64,
    )

    # 1. Verify 3D (T, H, W) and (H, W, T) HDF5 cubes emit ALL slices (not dropped after band 0)
    h5_3d = tmp_path / "VNP14A1.A2025245.h13v09.002.h5"
    fire_3d = np.full((3, 24, 24), 5, dtype=np.uint8)
    fire_3d[1, 16, 10] = 8
    qa_3d = np.full((3, 24, 24), 0b10, dtype=np.uint32)
    with h5py.File(h5_3d, "w") as hf:
        hf.attrs["HorizontalTileNumber"] = 13
        hf.attrs["VerticalTileNumber"] = 9
        hf.attrs["RangeBeginningDate"] = b"2025-09-02"
        grp = hf.create_group("HDFEOS/GRIDS/VNP_Grid_1km_Fire/Data Fields")
        grp.create_dataset("FireMask", data=fire_3d)
        grp.create_dataset("QA", data=qa_3d)

    pix_3d_df = decoder.decode_file(h5_3d, shard, "VNP14A1", audit).collect()
    assert sorted(pix_3d_df["obs_date"].unique().to_list()) == [
        date(2025, 9, 2),
        date(2025, 9, 3),
        date(2025, 9, 4),
    ]

    # 2. Equivalence: raw pixel vs compact cell Silver path on identical L3 granule
    raw_pixels_lf = decoder.decode_file(synthetic_vnp14a1_hdf5, shard, "VNP14A1", audit)
    compact_cells_lf = decoder.decode_file_compact(
        synthetic_vnp14a1_hdf5,
        tile_id="h13v09",
        product="VNP14A1",
        audit=audit,
        lut_store=lut_store,
        grid_resolution=6,
        target_shards=(shard.shard_id,),
    )
    compact_df = compact_cells_lf.collect()
    assert compact_df.schema == arrow_schema_to_polars(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)
    assert set(compact_df["shard_id"].unique().to_list()) == {shard.shard_id}

    transformer = SilverMasksTransformer(grid_resolution=6)
    silver_from_pixels, _ = transformer.transform(raw_pixels_lf, "run-pix")
    silver_from_compact, _ = transformer.transform(compact_cells_lf, "run-cmp")

    p_df = (
        silver_from_pixels.collect()
        .filter(plh3.int_to_str(plh3.cell_to_parent("h3_cell_sk", 1)) == shard.shard_id)
        .sort("h3_cell_sk")
    )
    c_df = silver_from_compact.collect().sort("h3_cell_sk")
    assert not p_df.is_empty()
    assert p_df.schema == arrow_schema_to_polars(SILVER_MASKS_ARROW_SCHEMA)
    assert c_df.schema == arrow_schema_to_polars(SILVER_MASKS_ARROW_SCHEMA)
    assert p_df["h3_cell_sk"].to_list() == c_df["h3_cell_sk"].to_list()
    assert p_df["total_px"].to_list() == c_df["total_px"].to_list()
    assert p_df["clear_land_px"].to_list() == c_df["clear_land_px"].to_list()
    assert p_df["fire_px"].to_list() == c_df["fire_px"].to_list()
    assert p_df["cloud_px"].to_list() == c_df["cloud_px"].to_list()
    assert p_df["clear_land_fraction"].to_list() == pytest.approx(
        c_df["clear_land_fraction"].to_list(), abs=1e-6
    )
    assert p_df["qa_valid_fraction"].to_list() == pytest.approx(
        c_df["qa_valid_fraction"].to_list(), abs=1e-6
    )

    # 3. SilverCleaningUseCase transforms bronze_compact_mask_cells transparently
    bronze_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["bronze"])
    silver_repo = AtomicPartitionedParquetRepository(lakehouse_dirs["silver"])
    quarantine = QuarantineSink(lakehouse_dirs["quarantine"])
    bronze_repo.write_partitioned_atomic(
        compact_cells_lf,
        dataset_name="bronze_compact_mask_cells",
        partition_cols=["shard_id", "year", "month"],
        expected_arrow_schema=BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA,
        run_id="seed-cmp",
    )
    silver_uc = SilverCleaningUseCase(
        bronze_repo=bronze_repo,
        silver_repo=silver_repo,
        quarantine_sink=quarantine,
        transformers={
            "firms": SilverFirmsTransformer(),
            "masks": transformer,
            "weather": SilverWeatherTransformer(),
            "land": SilverLandTransformer(),
        },
        logger=StructlogTelemetryLogger(),
        metrics=InMemoryMetricsCollector(),
        shards=[shard],
    )
    summary = silver_uc.execute(
        CleanRequest(
            start_date=date(2025, 9, 1),
            end_date=date(2025, 9, 30),
            shard_ids=(shard.shard_id,),
            datasets=("masks",),
            run_id="clean-cmp",
        )
    )
    assert summary.total_rows_written == c_df.height


@respx.mock
async def test_cmr_global_mask_extractor_mpc_platform_and_tile_granules_dedup(
    tmp_path: Path,
    lakehouse_dirs: dict[str, Path],
    synthetic_vnp14a1_hdf5: Path,
) -> None:
    shard = _make_h13v09_shard()
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    # 8-band GeoTIFF fixtures served over HTTPS for MPC COG path
    fire_tif = _write_sinu_multiband_tif(
        tmp_path / "cog_fire.tif", np.full((8, 24, 24), 5, dtype=np.uint8)
    )
    qa_tif = _write_sinu_multiband_tif(
        tmp_path / "cog_qa.tif", np.full((8, 24, 24), 0b10, dtype=np.uint8)
    )
    frp_tif = _write_sinu_multiband_tif(
        tmp_path / "cog_frp.tif", np.full((8, 24, 24), 10.0, dtype=np.float32)
    )

    respx.get("https://mpc-blobs.test/mod14a1_fire.tif").mock(
        return_value=httpx.Response(200, content=fire_tif.read_bytes())
    )
    respx.get("https://mpc-blobs.test/mod14a1_qa.tif").mock(
        return_value=httpx.Response(200, content=qa_tif.read_bytes())
    )
    respx.get("https://mpc-blobs.test/mod14a1_frp.tif").mock(
        return_value=httpx.Response(200, content=frp_tif.read_bytes())
    )

    recorded_stac_queries: list[dict[str, Any]] = []

    def _fake_stac_search(query: dict[str, Any]) -> list[dict[str, Any]]:
        recorded_stac_queries.append(query)
        return [
            {
                "id": "MOD14A1.A2025244.h13v09.061",
                "properties": {"datetime": "2025-09-01T00:00:00Z", "platform": "terra"},
                "assets": {
                    "FireMask": {"href": "https://mpc-blobs.test/mod14a1_fire.tif"},
                    "QA": {"href": "https://mpc-blobs.test/mod14a1_qa.tif"},
                    "MaxFRP": {"href": "https://mpc-blobs.test/mod14a1_frp.tif"},
                },
            }
        ]

    # CMR VIIRS L3 endpoint mock + HDF5 payload
    cmr_route = respx.get("https://cmr.test/search/granules.json").mock(
        return_value=httpx.Response(
            200,
            text=json.dumps(
                {
                    "feed": {
                        "entry": [
                            {
                                "id": "G1",
                                "producer_granule_id": "VNP14A1.A2025245.h13v09.002.h5",
                                "time_start": "2025-09-02T00:00:00Z",
                                "time_end": "2025-09-02T23:59:59Z",
                                "links": [
                                    {
                                        "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                        "href": "https://lpdaac.test/VNP14A1.h5",
                                    }
                                ],
                            }
                        ]
                    }
                }
            ),
        )
    )
    dl_route = respx.get("https://lpdaac.test/VNP14A1.h5").mock(
        return_value=httpx.Response(200, content=synthetic_vnp14a1_hdf5.read_bytes())
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(
            raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
        ) as http_client,
    ):
        # 1. Verify missing pystac_client/planetary_computer raises ConfigurationError cleanly
        no_stac_extractor = CmrGlobalMaskExtractor(
            search_client=http_client,
            download_client=http_client,
            raw_blob_store=blob_store,
            tile_ledger=checkpoints,
            lut_store=lut_store,
            modis_decoder=modis_decoder,
            viirs_decoder=viirs_decoder,
            source_api=SourceAPI.ORNL_MODIS,
            mask_source="mpc_stac",
            cmr_base_url="https://cmr.test",
        )
        modis_unit = GlobalWorkUnit(
            unit_id="u-mod14a1",
            source_api=SourceAPI.ORNL_MODIS,
            product="MOD14A1",
            tier=ProcessingTier.SP,
            window=DateWindow(date(2025, 9, 1), date(2025, 9, 8)),
            tile_id="h13v09",
            target_shards=(shard.shard_id,),
        )
        with pytest.raises(ConfigurationError, match="pystac_client|planetary"):
            await no_stac_extractor.extract_global_batch(modis_unit, "run-no-opt")

        # 2. With injected STAC search callback: checks platform="terra" & platform="aqua" filters
        mpc_extractor = CmrGlobalMaskExtractor(
            search_client=http_client,
            download_client=http_client,
            raw_blob_store=blob_store,
            tile_ledger=checkpoints,
            lut_store=lut_store,
            modis_decoder=modis_decoder,
            viirs_decoder=viirs_decoder,
            source_api=SourceAPI.ORNL_MODIS,
            mask_source="mpc_stac",
            cmr_base_url="https://cmr.test",
            stac_search_fn=_fake_stac_search,
        )
        m_lf, _ = await mpc_extractor.extract_global_batch(modis_unit, "run-mpc-terra")
        m_df = m_lf.collect()
        assert m_df.schema == arrow_schema_to_polars(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)
        assert recorded_stac_queries[-1]["platform"] == "terra"
        assert m_df["obs_date"].n_unique() == 8

        aqua_unit = GlobalWorkUnit(
            unit_id="u-myd14a1",
            source_api=SourceAPI.ORNL_MODIS,
            product="MYD14A1",
            tier=ProcessingTier.SP,
            window=DateWindow(date(2025, 9, 1), date(2025, 9, 8)),
            tile_id="h13v09",
            target_shards=(shard.shard_id,),
        )
        await mpc_extractor.extract_global_batch(aqua_unit, "run-mpc-aqua")
        assert recorded_stac_queries[-1]["platform"] == "aqua"

        # 3. CMR VIIRS compact mask extraction + tile_granules ledger deduplication on repeat
        cmr_extractor = CmrGlobalMaskExtractor(
            search_client=http_client,
            download_client=http_client,
            raw_blob_store=blob_store,
            tile_ledger=checkpoints,
            lut_store=lut_store,
            modis_decoder=modis_decoder,
            viirs_decoder=viirs_decoder,
            source_api=SourceAPI.CMR_LPDAAC,
            mask_source="mpc_stac",
            cmr_base_url="https://cmr.test",
        )
        viirs_unit = GlobalWorkUnit(
            unit_id="u-vnp",
            source_api=SourceAPI.CMR_LPDAAC,
            product="VNP14A1",
            tier=ProcessingTier.SP,
            window=DateWindow(date(2025, 9, 2), date(2025, 9, 2)),
            tile_id="h13v09",
            target_shards=(shard.shard_id,),
        )
        v_lf, _ = await cmr_extractor.extract_global_batch(viirs_unit, "run-cmr-1")
        assert not v_lf.collect().is_empty()
        assert checkpoints.has_tile_granule("h13v09", "VNP14A1", date(2025, 9, 2))
        assert dl_route.call_count == 1
        assert cmr_route.call_count == 1

        # Second identical extraction skips HTTP download cleanly via tile_granules ledger
        v_lf_repeat, _ = await cmr_extractor.extract_global_batch(viirs_unit, "run-cmr-2")
        assert v_lf_repeat.collect().is_empty()
        assert dl_route.call_count == 1
        assert checkpoints.has_tile_granule("h13v09", "VNP14A1", date(2025, 9, 2))


@pytest.mark.asyncio
async def test_cmr_global_mask_isolates_public_cog_downloads_from_earthdata_auth(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    cog_fire = tmp_path / "mpc_fire.tif"
    _write_sinu_multiband_tif(cog_fire, np.full((8, 24, 24), 5, dtype=np.uint8))
    cog_bytes = cog_fire.read_bytes()

    with respx.mock(assert_all_called=False) as router:

        def _mpc_dl(request: httpx.Request) -> httpx.Response:
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=cog_bytes)

        mpc_route = router.get("https://mpc.blob.test/mod14a1_fire.tif").mock(side_effect=_mpc_dl)

        def _fake_stac(_q: dict[str, Any]) -> list[dict[str, Any]]:
            return [
                {
                    "id": "MOD14A1.A2025244.h13v09.061",
                    "properties": {"datetime": "2025-09-01T00:00:00Z"},
                    "assets": {"FireMask": {"href": "https://mpc.blob.test/mod14a1_fire.tif"}},
                }
            ]

        async with (
            httpx.AsyncClient(headers={"Authorization": "Bearer secret-edl"}) as ed_raw,
            httpx.AsyncClient() as pub_raw,
            ResilientHttpClient(
                ed_raw, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as ed_client,
            ResilientHttpClient(
                pub_raw, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as pub_client,
        ):
            ext = CmrGlobalMaskExtractor(
                search_client=pub_client,
                download_client=ed_client,
                public_download_client=pub_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=_fake_stac,
            )
            unit = GlobalWorkUnit(
                unit_id="u-iso-mod14",
                source_api=SourceAPI.ORNL_MODIS,
                product="MOD14A1",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2025, 9, 1), date(2025, 9, 8)),
                tile_id="h13v09",
                target_shards=(),
            )
            lf, _ = await ext.extract_global_batch(unit, "run-iso")
            assert not lf.collect().is_empty()
            assert mpc_route.call_count == 1

    c = build_container(
        settings=PyroSyncSettings(
            data_dir=tmp_path / "lake_iso",
            config_dir=repo_root / "configs",
            firms_map_key=SecretStr(""),
        ),
        require_credentials=False,
    )
    async with c:
        modis_ext = c.extractor_factory.create_global(SourceAPI.ORNL_MODIS)
        assert isinstance(modis_ext, CmrGlobalMaskExtractor)
        assert isinstance(modis_ext._download_client._client.auth, EarthdataRedirectAuth)
        assert modis_ext._public_download_client._client.auth is None
        assert modis_ext._public_download_client is not modis_ext._download_client

        land_ext = c.extractor_factory.create_global(SourceAPI.APPEEARS)
        assert isinstance(land_ext, GlobalLandStacExtractor)
        assert land_ext._download_client._client.auth is None


@pytest.mark.asyncio
async def test_cmr_global_mask_defers_ledger_commits_until_unit_succeeds(
    tmp_path: Path,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    cog_bytes = _write_sinu_multiband_tif(
        tmp_path / "defer_fire.tif", np.full((8, 24, 24), 5, dtype=np.uint8)
    ).read_bytes()
    fail_second = True

    def _second_side_effect(_request: httpx.Request) -> httpx.Response:
        if fail_second:
            return httpx.Response(500, text="transient failure")
        return httpx.Response(200, content=cog_bytes)

    def _fake_stac(_q: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": "MOD14A1.A2025244.h13v09.061",
                "properties": {"datetime": "2025-09-01T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/ok_fire.tif"}},
            },
            {
                "id": "MOD14A1.A2025252.h13v09.061",
                "properties": {"datetime": "2025-09-09T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/fail_fire.tif"}},
            },
        ]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://mpc.blob.test/ok_fire.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )
        router.get("https://mpc.blob.test/fail_fire.tif").mock(side_effect=_second_side_effect)

        async with (
            httpx.AsyncClient() as pub_raw,
            ResilientHttpClient(
                pub_raw,
                rate_limiter=limiter,
                max_attempts=1,
                min_wait_seconds=0.01,
                sleep_fn=_instant_sleep,
            ) as pub_client,
        ):
            ext = CmrGlobalMaskExtractor(
                search_client=pub_client,
                download_client=pub_client,
                public_download_client=pub_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=_fake_stac,
            )
            unit = GlobalWorkUnit(
                unit_id="u-defer-mod14",
                source_api=SourceAPI.ORNL_MODIS,
                product="MOD14A1",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2025, 9, 1), date(2025, 9, 16)),
                tile_id="h13v09",
                target_shards=(),
            )
            with pytest.raises(PyroSyncError, match="HTTP 500"):
                await ext.extract_global_batch(unit, "run-defer-1")

            # Item 1 MUST NOT be marked COMPLETED when Item 2 failed mid-unit
            assert not checkpoints.has_tile_granule("h13v09", "MOD14A1", date(2025, 9, 1))
            assert not checkpoints.has_tile_granule("h13v09", "MOD14A1", date(2025, 9, 9))
            with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
                rows = dict(
                    conn.execute(
                        "SELECT obs_date, status FROM tile_granules WHERE product = 'MOD14A1'"
                    ).fetchall()
                )
            assert rows == {"2025-09-01": "FAILED", "2025-09-09": "FAILED"}

            # Retry once Item 2 recovers -> BOTH granules decode and commit COMPLETED
            fail_second = False
            lf, _ = await ext.extract_global_batch(unit, "run-defer-2")
            df = lf.collect()
            obs_dates = set(df["obs_date"].to_list())
            assert {date(2025, 9, 1), date(2025, 9, 9)}.issubset(obs_dates)
            assert checkpoints.has_tile_granule("h13v09", "MOD14A1", date(2025, 9, 1))
            assert checkpoints.has_tile_granule("h13v09", "MOD14A1", date(2025, 9, 9))


@pytest.mark.asyncio
async def test_cmr_global_mask_cancellation_marks_claimed_granules_failed(
    tmp_path: Path,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    modis_decoder = ModisMaskDecoder(lut_store, grid_resolution=6)
    viirs_decoder = Hdf5ViirsDecoder()
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    cog_bytes = _write_sinu_multiband_tif(
        tmp_path / "cancel_fire.tif", np.full((8, 24, 24), 5, dtype=np.uint8)
    ).read_bytes()
    second_started = asyncio.Event()

    async def _stall_second(_request: httpx.Request) -> httpx.Response:
        second_started.set()
        await asyncio.sleep(10.0)
        return httpx.Response(200, content=cog_bytes)

    def _fake_stac(_q: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": "MOD14A1.A2025244.h13v09.061",
                "properties": {"datetime": "2025-09-01T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/cancel_1.tif"}},
            },
            {
                "id": "MOD14A1.A2025252.h13v09.061",
                "properties": {"datetime": "2025-09-09T00:00:00Z"},
                "assets": {"FireMask": {"href": "https://mpc.blob.test/cancel_2.tif"}},
            },
        ]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://mpc.blob.test/cancel_1.tif").mock(
            return_value=httpx.Response(200, content=cog_bytes)
        )
        router.get("https://mpc.blob.test/cancel_2.tif").mock(side_effect=_stall_second)

        async with (
            httpx.AsyncClient() as pub_raw,
            ResilientHttpClient(
                pub_raw,
                rate_limiter=limiter,
                max_attempts=1,
                min_wait_seconds=0.01,
                sleep_fn=_instant_sleep,
            ) as pub_client,
        ):
            ext = CmrGlobalMaskExtractor(
                search_client=pub_client,
                download_client=pub_client,
                public_download_client=pub_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                modis_decoder=modis_decoder,
                viirs_decoder=viirs_decoder,
                source_api=SourceAPI.ORNL_MODIS,
                mask_source="mpc_stac",
                stac_search_fn=_fake_stac,
            )
            unit = GlobalWorkUnit(
                unit_id="u-cancel-mod14",
                source_api=SourceAPI.ORNL_MODIS,
                product="MOD14A1",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2025, 9, 1), date(2025, 9, 16)),
                tile_id="h13v09",
                target_shards=(),
            )
            task = asyncio.create_task(ext.extract_global_batch(unit, "run-cancel-1"))
            await asyncio.wait_for(second_started.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
                rows = dict(
                    conn.execute(
                        "SELECT obs_date, status FROM tile_granules WHERE product = 'MOD14A1'"
                    ).fetchall()
                )
            assert rows == {"2025-09-01": "FAILED", "2025-09-09": "FAILED"}
