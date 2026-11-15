"""TDD unit tests for Commit 11: Copernicus DEM, MPC Land, MOD44B, and mode switches."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import ExitStack, closing
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import h3
import httpx
import numpy as np
import polars as pl
import pytest
import rasterio
import respx
from pydantic import SecretStr
from rasterio.transform import from_origin

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow
from pyrosync.domain.ports.auth import AuthProviderPort
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.config.settings import PyroSyncSettings
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import GeoTiffAppeearsDecoder
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    R_EARTH_M,
    SinusoidalH3LutStore,
    sinusoidal_tile_bounds_m,
)
from pyrosync.infrastructure.extractors.appeears_extractor import AppeearsExtractor
from pyrosync.infrastructure.extractors.cmr_global_mask_extractor import CmrGlobalMaskExtractor
from pyrosync.infrastructure.extractors.cmr_mod44b_extractor import CmrMod44bExtractor
from pyrosync.infrastructure.extractors.copernicus_dem_s3_extractor import (
    CopernicusDemS3Extractor,
    build_copernicus_dem_uri,
    copernicus_glo90_tile_width,
)
from pyrosync.infrastructure.extractors.gesdisc_merra2_extractor import GesdiscMerra2Extractor
from pyrosync.infrastructure.extractors.global_land_stac_extractor import GlobalLandStacExtractor
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import PowerS3ZarrExtractor
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore
from pyrosync.infrastructure.transformers.silver_land_transformer import SilverLandTransformer


async def _instant_sleep(_: float) -> None:
    return None


class _StubAuthProvider(AuthProviderPort):
    async def get_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer fake-token"}

    async def refresh(self) -> None:
        return None


def _write_wgs84_geotiff(
    path: Path,
    data: np.ndarray[Any, Any],
    *,
    west: float,
    north: float,
    east: float,
    south: float,
    nodata: float | None = -9999.0,
) -> Path:
    nrows, ncols = data.shape
    px_w = (east - west) / ncols
    px_h = (north - south) / nrows
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=from_origin(west, north, px_w, px_h),
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)
    return path


def _write_sinu_geotiff(
    path: Path,
    data: np.ndarray[Any, Any],
    *,
    h: int = 13,
    v: int = 9,
    nodata: float | None = None,
) -> Path:
    nrows, ncols = data.shape
    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(h, v)
    px_x = (x_max - x_min) / ncols
    px_y = (x_max - x_min) / nrows
    crs_proj4 = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={R_EARTH_M} +units=m +no_defs"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype=data.dtype,
        crs=crs_proj4,
        transform=from_origin(x_min, y_max, px_x, px_y),
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)
    return path


@pytest.mark.asyncio
async def test_copernicus_dem_uris_widths_antimeridian_stitch_404_skip_and_silver(
    tmp_path: Path,
) -> None:
    # 1. Valid GDAL URI schemes (never /vsicurl/s3://)
    vsis3_uri = build_copernicus_dem_uri(-17, 179, vsi_scheme="vsis3")
    vsicurl_uri = build_copernicus_dem_uri(55, -5, vsi_scheme="vsicurl")
    assert vsis3_uri == (
        "/vsis3/copernicus-dem-90m/"
        "Copernicus_DSM_COG_30_S17_00_E179_00_DEM/"
        "Copernicus_DSM_COG_30_S17_00_E179_00_DEM.tif"
    )
    assert vsicurl_uri == (
        "/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/"
        "Copernicus_DSM_COG_30_N55_00_W005_00_DEM/"
        "Copernicus_DSM_COG_30_N55_00_W005_00_DEM.tif"
    )
    assert "/vsicurl/s3://" not in vsicurl_uri

    # 2. Latitude-dependent GLO-90 pixel widths across all 5 latitude zones
    assert copernicus_glo90_tile_width(0) == 1200
    assert copernicus_glo90_tile_width(49) == 1200
    assert copernicus_glo90_tile_width(-50) == 1200
    assert copernicus_glo90_tile_width(50) == 800
    assert copernicus_glo90_tile_width(-51) == 800
    assert copernicus_glo90_tile_width(60) == 600
    assert copernicus_glo90_tile_width(70) == 400
    assert copernicus_glo90_tile_width(80) == 240
    assert copernicus_glo90_tile_width(85) == 240

    # 3. Continuous slope ramp across E179 (+179..+180) <-> W180 (-180..-179) + 404 skip
    # Ramp increases West -> East so seam column E179[-1] and W180[0] get valid slope
    e179_arr = np.tile(np.linspace(100.0, 200.0, 12, dtype=np.float32), (12, 1))
    w180_arr = np.tile(np.linspace(210.0, 310.0, 12, dtype=np.float32), (12, 1))
    e179_tif = _write_wgs84_geotiff(
        tmp_path / "e179.tif", e179_arr, west=179.0, north=-16.0, east=180.0, south=-17.0
    )
    w180_tif = _write_wgs84_geotiff(
        tmp_path / "w180.tif", w180_arr, west=-180.0, north=-16.0, east=-179.0, south=-17.0
    )
    tiles_by_coord: dict[tuple[int, int], Path] = {
        (-17, 179): e179_tif,
        (-17, -180): w180_tif,
    }
    e179_uri = build_copernicus_dem_uri(-17, 179, vsi_scheme="vsicurl")
    w180_uri = build_copernicus_dem_uri(-17, -180, vsi_scheme="vsicurl")
    uri_map = {e179_uri: str(e179_tif), w180_uri: str(w180_tif)}

    def _tile_reader(uri: str) -> rasterio.DatasetReader:
        local = uri_map.get(uri)
        if local is None:
            raise rasterio.errors.RasterioIOError(f"HTTP 404 NoSuchKey: {uri}")
        return rasterio.open(local)

    # Confirm tiles exist in map while neighbor (south=-17, west=178) triggers 404 skip
    assert len(tiles_by_coord) == 2
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    extractor = CopernicusDemS3Extractor(
        grid_resolution=6,
        shard_resolution=1,
        vsi_scheme="vsicurl",
        tile_ledger=checkpoints,
        dataset_opener=_tile_reader,
    )
    # Bounding tile_id format "s17e178:s17w180" or explicit tile_ids via constructor/unit:
    # Also verify global unit wrapping a region touching E178 (ocean 404), E179, and W180
    unit = GlobalWorkUnit(
        unit_id="cop-dem-seam",
        source_api=SourceAPI.APPEEARS,
        product="COPERNICUS_DEM_90M",
        tier=ProcessingTier.SP,
        window=DateWindow(date(2000, 2, 11), date(2000, 2, 11)),
        tile_id="-17,178;-17,179;-17,-180",
        target_shards=(),
    )
    bronze_lf, audit = await extractor.extract_global_batch(unit, run_id="run-dem")
    bronze_df = bronze_lf.collect()

    assert bronze_df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    assert not bronze_df.is_empty()
    assert audit.source_product == "COPERNICUS_DEM_90M"
    # Verify boundary seam pixels from E179[-1] & W180[0] received stitched slope/aspect (not NaN)
    seam_lat = -16.0 - 5.5 / 12.0
    seam_e = h3.str_to_int(h3.latlng_to_cell(seam_lat, 179.0 + 11.5 / 12.0, 6))
    seam_w = h3.str_to_int(h3.latlng_to_cell(seam_lat, -180.0 + 0.5 / 12.0, 6))
    assert seam_e != seam_w
    seam_rows = bronze_df.filter(pl.col("h3_cell_sk").is_in([seam_e, seam_w]))
    assert seam_rows.height == 2
    assert seam_rows["slope_deg_raw"].null_count() == 0
    assert seam_rows["aspect_deg_raw"].null_count() == 0
    assert all(s > 0.0 for s in seam_rows["slope_deg_raw"].to_list())

    # SilverLandTransformer processes Copernicus DEM output without any quarantine
    silver_lf, q_lf = SilverLandTransformer().transform(bronze_lf, "run-dem")
    silver_df = silver_lf.collect()
    assert silver_df.schema == arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
    assert q_lf.collect().is_empty()
    assert silver_df["elevation_m"].null_count() == 0
    # 2 * 12x12 = 288 pixels; 68 outer perimeter pixels bordering 404 ocean tiles remain null,
    # while all 220 interior + E179/W180 antimeridian seam pixels receive valid Horn slopes.
    assert silver_df["slope_deg"].drop_nulls().len() == 220
    seam_silver = silver_df.filter(pl.col("h3_cell_sk").is_in([seam_e, seam_w]))
    assert seam_silver.height == 2
    assert seam_silver["slope_deg"].null_count() == 0
    assert seam_silver["aspect_deg"].null_count() == 0


@pytest.mark.asyncio
async def test_global_land_stac_cog_2400_4800_causal_prior_year_and_cmr_mod44b(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    # Create 24x24 IGBP tile (MOD12Q1 2400x2400 LUT) & 48x48 NDVI tile (MOD13Q1 4800x4800)
    lc_tif = _write_sinu_geotiff(
        tmp_path / "mod12q1_2025.tif", np.full((24, 24), 4, dtype=np.uint8), nodata=255
    )
    ndvi_tif = _write_sinu_geotiff(
        tmp_path / "mod13q1_ndvi.tif", np.full((48, 48), 6500, dtype=np.int16), nodata=-3000
    )

    respx_mock = respx.mock(assert_all_called=False)
    with respx_mock as router:
        router.get("https://mpc-land.test/mod12q1_2025_lc.tif").mock(
            return_value=httpx.Response(200, content=lc_tif.read_bytes())
        )
        router.get("https://mpc-land.test/mod13q1_2026_ndvi.tif").mock(
            return_value=httpx.Response(200, content=ndvi_tif.read_bytes())
        )
        router.get("https://cmr.test/search/granules.json").mock(
            return_value=httpx.Response(
                200,
                json={
                    "feed": {
                        "entry": [
                            {
                                "id": "MOD44B-h13v09-2025",
                                "producer_granule_id": "MOD44B.A2025065.h13v09.061.hdf",
                                "time_start": "2025-03-06T00:00:00Z",
                                "time_end": "2025-03-06T23:59:59Z",
                                "links": [
                                    {
                                        "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                        "href": "https://lpdaac.test/MOD44B.A2025065.h13v09.061.hdf",
                                    }
                                ],
                            }
                        ]
                    }
                },
            )
        )
        router.get("https://lpdaac.test/MOD44B.A2025065.h13v09.061.hdf").mock(
            return_value=httpx.Response(200, content=b"FAKE_HDF4_MOD44B_BYTES")
        )

        async with (
            httpx.AsyncClient() as raw_client,
            ResilientHttpClient(
                raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as http_client,
        ):
            # 1. Missing optional STAC libs -> ConfigurationError cleanly
            monkeypatch.setitem(sys.modules, "pystac_client", None)
            monkeypatch.setitem(sys.modules, "planetary_computer", None)
            guard_stac = GlobalLandStacExtractor(
                http_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
            )
            lc_unit_2026 = GlobalWorkUnit(
                unit_id="land-lc-2026",
                source_api=SourceAPI.APPEEARS,
                product="MCD12Q1.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 1), date(2026, 1, 1)),
                tile_id="h13v09",
                target_shards=(),
            )
            with pytest.raises(ConfigurationError, match="planetary"):
                await guard_stac.extract_global_batch(lc_unit_2026, run_id="run-guard")

            # 2. Causal prior-year LC fallback: 2026 empty -> walks back to 2025
            stac_queries: list[dict[str, Any]] = []

            def _fake_stac(query: dict[str, Any]) -> list[dict[str, Any]]:
                stac_queries.append(query)
                col = query["collections"][0]
                dt_str = str(query["datetime"])
                if col == "modis-12Q1-061":
                    if dt_str.startswith("2026"):
                        return []
                    if dt_str.startswith("2025"):
                        return [
                            {
                                "id": "MCD12Q1.A2025001.h13v09.061",
                                "properties": {"datetime": "2025-01-01T00:00:00Z"},
                                "assets": {
                                    "LC_Type1": {
                                        "href": "https://mpc-land.test/mod12q1_2025_lc.tif"
                                    }
                                },
                            }
                        ]
                if col == "modis-13Q1-061":
                    return [
                        {
                            "id": "MOD13Q1.A2026017.h13v09.061",
                            "properties": {"datetime": "2026-01-17T00:00:00Z"},
                            "assets": {
                                "_250m_16_days_NDVI": {
                                    "href": "https://mpc-land.test/mod13q1_2026_ndvi.tif"
                                }
                            },
                        }
                    ]
                return []

            land_extractor = GlobalLandStacExtractor(
                http_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                grid_resolution=6,
                stac_search_fn=_fake_stac,
            )
            lc_lf, _ = await land_extractor.extract_global_batch(lc_unit_2026, run_id="run-lc")
            lc_df = lc_lf.collect()
            assert lc_df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
            assert set(lc_df["year"].to_list()) == {2026}
            assert set(lc_df["lc_source_year"].to_list()) == {2025}
            assert set(lc_df["obs_date"].to_list()) == {date(2026, 1, 1)}
            assert set(lc_df["value_raw"].to_list()) == {4.0}
            with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
                lc_rc = conn.execute(
                    "SELECT row_count FROM tile_granules "
                    "WHERE tile_id=? AND product=? AND obs_date=?",
                    ("h13v09", "MCD12Q1.061", "2026-01-01"),
                ).fetchone()
            assert lc_rc is not None and int(lc_rc[0]) == lc_df.height
            # Different resolution (48x48 vs 24x24) LUT built separately for MOD13Q1 250m VI
            ndvi_unit = GlobalWorkUnit(
                unit_id="land-vi-2026",
                source_api=SourceAPI.APPEEARS,
                product="MOD13Q1.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 17), date(2026, 1, 17)),
                tile_id="h13v09",
                target_shards=(),
            )
            ndvi_lf, _ = await land_extractor.extract_global_batch(ndvi_unit, run_id="run-vi")
            ndvi_df = ndvi_lf.collect()
            assert ndvi_df["value_raw"].to_list() == pytest.approx(
                [0.65] * ndvi_df.height, abs=1e-4
            )
            assert (tmp_path / "luts" / "res6" / "24x24" / "h13v09.parquet").exists()
            assert (tmp_path / "luts" / "res6" / "48x48" / "h13v09.parquet").exists()

            # 3. CmrMod44bExtractor: pyhdf ConfigurationError guard + fake pyhdf HDF4 decode
            monkeypatch.setitem(sys.modules, "pyhdf", None)
            monkeypatch.setitem(sys.modules, "pyhdf.SD", None)
            mod44b_extractor = CmrMod44bExtractor(
                search_client=http_client,
                download_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                cmr_base_url="https://cmr.test",
            )
            mod44b_unit = GlobalWorkUnit(
                unit_id="mod44b-h13v09-2025",
                source_api=SourceAPI.APPEEARS,
                product="MOD44B.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
                tile_id="h13v09",
                target_shards=(),
            )
            with pytest.raises(ConfigurationError, match="hdf4"):
                await mod44b_extractor.extract_global_batch(mod44b_unit, run_id="run-m44b-guard")

            # Inject minimal stub pyhdf.SD module for HDF4 Percent_Tree_Cover decode test
            ptc_arr = np.full((24, 24), 42, dtype=np.uint8)
            ptc_arr[0, 0] = 200  # fill/water > 100 must be masked

            class _FakeSdFile:
                def __init__(self, _path: str, _mode: int) -> None:
                    self._arr = ptc_arr

                def datasets(self) -> dict[str, tuple[Any, ...]]:
                    return {"Percent_Tree_Cover": ((24, 24),)}

                def select(self, _name: str) -> Any:
                    return SimpleNamespace(get=lambda: self._arr)

                def end(self) -> None:
                    return None

            fake_sd_mod = ModuleType("pyhdf.SD")
            fake_sd_mod.SD = _FakeSdFile  # type: ignore[attr-defined]
            fake_sd_mod.SDC = SimpleNamespace(READ=1)  # type: ignore[attr-defined]
            fake_pyhdf_pkg = ModuleType("pyhdf")
            fake_pyhdf_pkg.SD = fake_sd_mod  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "pyhdf", fake_pyhdf_pkg)
            monkeypatch.setitem(sys.modules, "pyhdf.SD", fake_sd_mod)

            m44b_lf, _ = await mod44b_extractor.extract_global_batch(mod44b_unit, run_id="run-m44b")
            m44b_df = m44b_lf.collect()
            assert m44b_df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
            assert set(m44b_df["layer_name"].to_list()) == {"Percent_Tree_Cover"}
            assert m44b_df["value_raw"].to_list() == pytest.approx(
                [42.0] * m44b_df.height, abs=1e-4
            )

            # Combined land Bronze transforms into valid SilverLandContract
            combined_land = pl.concat([lc_lf, ndvi_lf, m44b_lf], how="vertical")
            silver_lf, q_lf = SilverLandTransformer().transform(combined_land, "run-land-silver")
            silver_df = silver_lf.collect()
            assert silver_df.schema == arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
            assert q_lf.collect().is_empty()
            assert silver_df["lc_source_year"].null_count() == 0
            # Fine 48x48 NDVI cells not sampled by coarse 24x24 MOD44B remain null;
            # every H3 cell present in MOD44B receives exact non-null percent_tree_cover = 42.0
            m44b_cells = m44b_df["h3_cell_sk"].to_list()
            m44b_silver = silver_df.filter(pl.col("h3_cell_sk").is_in(m44b_cells))
            assert not m44b_silver.is_empty()
            assert m44b_silver["percent_tree_cover"].null_count() == 0
            assert m44b_silver["percent_tree_cover"].to_list() == pytest.approx(
                [42.0] * m44b_silver.height, abs=1e-4
            )


@pytest.mark.asyncio
async def test_appeears_continental_annual_cursor_and_mode_switch_wiring(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    # Continental South America MOD44B GeoTIFF fixture spanning Cerrado shard center (-10, -48)
    tif_path = _write_wgs84_geotiff(
        tmp_path / "mod44b_sa_2025.tif",
        np.full((6, 6), 55, dtype=np.uint8),
        west=-50.0,
        north=-8.0,
        east=-44.0,
        south=-14.0,
        nodata=255,
    )
    appeears_base = "https://appeears.test/api"

    with ExitStack() as stack:
        router = stack.enter_context(respx.mock(assert_all_called=False))
        post_route = router.post(f"{appeears_base}/task").mock(
            return_value=httpx.Response(200, json={"task_id": "cont-sa-2025-tid"})
        )
        router.get(f"{appeears_base}/task/cont-sa-2025-tid").mock(
            return_value=httpx.Response(200, json={"status": "done"})
        )
        router.get(f"{appeears_base}/bundle/cont-sa-2025-tid").mock(
            return_value=httpx.Response(
                200,
                json={
                    "files": [
                        {
                            "file_id": "f1",
                            "file_name": "MOD44B.061_Percent_Tree_Cover_doy2025065.tif",
                        }
                    ]
                },
            )
        )
        router.get(f"{appeears_base}/bundle/cont-sa-2025-tid/f1").mock(
            return_value=httpx.Response(200, content=tif_path.read_bytes())
        )

        async with (
            httpx.AsyncClient() as raw_client,
            ResilientHttpClient(
                raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as http_client,
        ):
            appeears = AppeearsExtractor(
                http_client=http_client,
                auth_provider=_StubAuthProvider(),
                checkpoint_store=checkpoints,
                raw_blob_store=blob_store,
                decoder=GeoTiffAppeearsDecoder(grid_resolution=6),
                tile_ledger=checkpoints,
                shard_resolution=1,
                base_url=appeears_base,
                initial_poll_seconds=0.0,
                sleep_fn=_instant_sleep,
            )
            cont_unit = GlobalWorkUnit(
                unit_id="cont-SA-2025",
                source_api=SourceAPI.APPEEARS,
                product="MOD44B.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
                tile_id="SA",
                target_shards=(),
            )
            # First execution submits + records (SA, 2025, MOD44B.061)
            lf1, _ = await appeears.extract_global_batch(cont_unit, run_id="run-cont-1")
            df1 = lf1.collect()
            assert df1.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
            assert df1["value_raw"].to_list() == pytest.approx([55.0] * df1.height, abs=1e-4)
            assert post_route.call_count == 1
            assert checkpoints.get_continental_appeears_task("SA", 2025, "MOD44B.061") == (
                "cont-sa-2025-tid",
                "done",
            )

            # Second execution resumes existing task from continental cursor without re-POSTing
            lf2, _ = await appeears.extract_global_batch(cont_unit, run_id="run-cont-2")
            assert post_route.call_count == 1
            assert lf2.collect().height == df1.height

    # Verify all 4 mode switches wire cleanly inside build_container with zero network/optional deps
    config_dir = repo_root / "configs"
    c_default = build_container(
        settings=PyroSyncSettings(
            data_dir=tmp_path / "data_def",
            config_dir=config_dir,
            firms_map_key=SecretStr(""),
        ),
        require_credentials=False,
    )
    async with c_default:
        assert isinstance(
            c_default.extractor_factory.create_global(SourceAPI.POWER), PowerS3ZarrExtractor
        )
        assert isinstance(
            c_default.extractor_factory.create_global(SourceAPI.CMR_LPDAAC), CmrGlobalMaskExtractor
        )
        assert isinstance(
            c_default.extractor_factory.create_global(SourceAPI.APPEEARS), GlobalLandStacExtractor
        )
        assert isinstance(c_default.extractor_factory.create_mod44b(), AppeearsExtractor)

    c_alt = build_container(
        settings=PyroSyncSettings(
            data_dir=tmp_path / "data_alt",
            config_dir=config_dir,
            firms_map_key=SecretStr(""),
            mask_source="cmr_hdf4",
            weather_source="gesdisc_merra2",
            land_source="appeears",
            mod44b_source="cmr_hdf4",
        ),
        require_credentials=False,
    )
    async with c_alt:
        assert isinstance(
            c_alt.extractor_factory.create_global(SourceAPI.POWER), GesdiscMerra2Extractor
        )
        assert isinstance(
            c_alt.extractor_factory.create_global(SourceAPI.ORNL_MODIS), CmrGlobalMaskExtractor
        )
        assert isinstance(
            c_alt.extractor_factory.create_global(SourceAPI.APPEEARS), AppeearsExtractor
        )
        assert isinstance(c_alt.extractor_factory.create_mod44b(), CmrMod44bExtractor)


@pytest.mark.asyncio
async def test_cmr_sinusoidal_land_fallback_s3_bucket_and_client_isolation(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    # 1. CopernicusDemS3Extractor forwards custom s3_bucket into ledger URI
    dem_arr = np.full((12, 12), 410.0, dtype=np.float32)
    dem_tif = _write_wgs84_geotiff(
        tmp_path / "custom_dem.tif", dem_arr, west=-48.0, north=-11.0, east=-47.0, south=-12.0
    )
    expected_custom_uri = build_copernicus_dem_uri(
        -12, -48, vsi_scheme="vsis3", s3_bucket="custom-dem-bucket"
    )

    def _custom_opener(uri: str) -> rasterio.DatasetReader:
        if uri != expected_custom_uri:
            raise rasterio.errors.RasterioIOError(f"404 {uri}")
        return rasterio.open(dem_tif)

    dem_ext = CopernicusDemS3Extractor(
        grid_resolution=6,
        shard_resolution=1,
        vsi_scheme="vsis3",
        s3_bucket="custom-dem-bucket",
        tile_ledger=checkpoints,
        dataset_opener=_custom_opener,
    )
    await dem_ext.extract_global_batch(
        GlobalWorkUnit(
            unit_id="dem-custom-bucket",
            source_api=SourceAPI.APPEEARS,
            product="COPERNICUS_DEM_90M",
            tier=ProcessingTier.STATIC,
            window=DateWindow(date(2000, 2, 11), date(2000, 2, 11)),
            tile_id="-12,-48",
            target_shards=(),
        ),
        run_id="run-dem-bucket",
    )
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        dem_uri_row = conn.execute(
            "SELECT source_uri FROM tile_granules WHERE product = 'COPERNICUS_DEM_90M'"
        ).fetchone()
    assert dem_uri_row is not None and str(dem_uri_row[0]) == expected_custom_uri

    # 2. CmrMod44bExtractor prior-year fallback emits obs_date aligned to target_year (2026-01-01)
    # 3. GlobalLandStacExtractor(land_source="cmr_sinusoidal") runs full CMR + pyhdf HDF4 path
    #    with zero MPC STAC calls, strict search/download client separation, and exact row_count.
    with respx.mock(assert_all_called=False) as router:

        def _cmr_handler(request: httpx.Request) -> httpx.Response:
            short_name = request.url.params.get("short_name", "")
            temporal = request.url.params.get("temporal", "")
            if temporal.startswith("2026") and short_name in {"MOD44B", "MCD12Q1"}:
                return httpx.Response(200, json={"feed": {"entry": []}})
            if short_name == "MOD44B":
                href = "https://lpdaac.test/MOD44B.A2025065.h13v09.061.hdf"
                t_start = "2025-03-06T00:00:00Z"
            elif short_name == "MCD12Q1":
                href = "https://lpdaac.test/MCD12Q1.A2025001.h13v09.061.hdf"
                t_start = "2025-01-01T00:00:00Z"
            else:
                href = "https://lpdaac.test/MOD13Q1.A2026017.h13v09.061.hdf"
                t_start = "2026-01-17T00:00:00Z"
            return httpx.Response(
                200,
                json={
                    "feed": {
                        "entry": [
                            {
                                "id": f"{short_name}-h13v09",
                                "producer_granule_id": href.rsplit("/", 1)[-1],
                                "time_start": t_start,
                                "time_end": t_start,
                                "links": [
                                    {
                                        "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                        "href": href,
                                    }
                                ],
                            }
                        ]
                    }
                },
            )

        cmr_route = router.get("https://cmr.test/search/granules.json").mock(
            side_effect=_cmr_handler
        )
        router.get("https://lpdaac.test/MOD44B.A2025065.h13v09.061.hdf").mock(
            return_value=httpx.Response(200, content=b"MOD44B_HDF4")
        )
        router.get("https://lpdaac.test/MCD12Q1.A2025001.h13v09.061.hdf").mock(
            return_value=httpx.Response(200, content=b"MCD12Q1_HDF4")
        )
        router.get("https://lpdaac.test/MOD13Q1.A2026017.h13v09.061.hdf").mock(
            return_value=httpx.Response(200, content=b"MOD13Q1_HDF4")
        )

        stac_calls = 0

        def _forbid_stac(_q: dict[str, Any]) -> list[dict[str, Any]]:
            nonlocal stac_calls
            stac_calls += 1
            return []

        async with (
            httpx.AsyncClient() as search_raw,
            httpx.AsyncClient(headers={"Authorization": "Bearer ed-dl"}) as dl_raw,
            ResilientHttpClient(
                search_raw, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as search_client,
            ResilientHttpClient(
                dl_raw, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as dl_client,
        ):
            # Missing pyhdf raises ConfigurationError on cmr_sinusoidal before STAC
            monkeypatch.setitem(sys.modules, "pyhdf", None)
            monkeypatch.setitem(sys.modules, "pyhdf.SD", None)
            cmr_land = GlobalLandStacExtractor(
                http_client=search_client,
                download_client=dl_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                land_source="cmr_sinusoidal",
                grid_resolution=6,
                cmr_base_url="https://cmr.test",
                stac_search_fn=_forbid_stac,
            )
            lc_2026_unit = GlobalWorkUnit(
                unit_id="cmr-lc-2026",
                source_api=SourceAPI.APPEEARS,
                product="MCD12Q1.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 1), date(2026, 12, 31)),
                tile_id="h13v09",
                target_shards=(),
            )
            with pytest.raises(ConfigurationError, match="hdf4"):
                await cmr_land.extract_global_batch(lc_2026_unit, run_id="run-hdf4-guard")
            assert stac_calls == 0

            # Stub pyhdf.SD supporting MCD12Q1, MOD13Q1 ("250m 16 days NDVI"), and MOD44B
            class _FakeSds:
                def __init__(self, arr: np.ndarray[Any, Any], attrs: dict[str, Any]) -> None:
                    self._arr = arr
                    self._attrs = attrs

                def get(self) -> np.ndarray[Any, Any]:
                    return self._arr

                def attributes(self) -> dict[str, Any]:
                    return self._attrs

            class _FakeLandSd:
                def __init__(self, path: str, _mode: int) -> None:
                    self._name = Path(path).name

                def datasets(self) -> dict[str, tuple[Any, ...]]:
                    if "MCD12Q1" in self._name:
                        return {"LC_Type1": ((24, 24),)}
                    if "MOD13Q1" in self._name:
                        return {"250m 16 days NDVI": ((48, 48),)}
                    return {"Percent_Tree_Cover": ((24, 24),)}

                def select(self, sds_name: str) -> _FakeSds:
                    if sds_name == "LC_Type1":
                        lc_arr = np.full((24, 24), 8, dtype=np.uint8)
                        lc_arr[0, :] = 255
                        return _FakeSds(lc_arr, {"_FillValue": np.uint8(255)})
                    if sds_name == "250m 16 days NDVI":
                        return _FakeSds(
                            np.full((48, 48), 5500, dtype=np.int16),
                            {"_FillValue": -3000, "scale_factor": 10000.0, "add_offset": 0.0},
                        )
                    return _FakeSds(np.full((24, 24), 47, dtype=np.uint8), {})

                def end(self) -> None:
                    return None

            fake_sd_mod = ModuleType("pyhdf.SD")
            fake_sd_mod.SD = _FakeLandSd  # type: ignore[attr-defined]
            fake_sd_mod.SDC = SimpleNamespace(READ=1)  # type: ignore[attr-defined]
            fake_pyhdf_pkg = ModuleType("pyhdf")
            fake_pyhdf_pkg.SD = fake_sd_mod  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "pyhdf", fake_pyhdf_pkg)
            monkeypatch.setitem(sys.modules, "pyhdf.SD", fake_sd_mod)

            lc_lf, _ = await cmr_land.extract_global_batch(lc_2026_unit, run_id="run-cmr-lc")
            lc_df = lc_lf.collect()
            assert lc_df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
            assert set(lc_df["year"].to_list()) == {2026}
            assert set(lc_df["lc_source_year"].to_list()) == {2025}
            assert set(lc_df["obs_date"].to_list()) == {date(2026, 1, 1)}
            assert set(lc_df["value_raw"].to_list()) == {8.0}

            vi_unit = GlobalWorkUnit(
                unit_id="cmr-vi-2026",
                source_api=SourceAPI.APPEEARS,
                product="MOD13Q1.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 17), date(2026, 1, 17)),
                tile_id="h13v09",
                target_shards=(),
            )
            vi_lf, _ = await cmr_land.extract_global_batch(vi_unit, run_id="run-cmr-vi")
            vi_df = vi_lf.collect()
            assert vi_df["value_raw"].to_list() == pytest.approx([0.55] * vi_df.height, abs=1e-4)
            assert stac_calls == 0

            with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
                row_lc = conn.execute(
                    "SELECT row_count FROM tile_granules WHERE product=? AND obs_date=?",
                    ("MCD12Q1.061", "2026-01-01"),
                ).fetchone()
            assert row_lc is not None and int(row_lc[0]) == lc_df.height

            mod44b_ext = CmrMod44bExtractor(
                search_client=search_client,
                download_client=dl_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                cmr_base_url="https://cmr.test",
            )
            m44b_2026_unit = GlobalWorkUnit(
                unit_id="mod44b-h13v09-2026",
                source_api=SourceAPI.APPEEARS,
                product="MOD44B.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 1), date(2026, 12, 31)),
                tile_id="h13v09",
                target_shards=(),
            )
            m44b_lf, _ = await mod44b_ext.extract_global_batch(m44b_2026_unit, run_id="run-m44b-26")
            m44b_df = m44b_lf.collect()
            assert set(m44b_df["year"].to_list()) == {2026}
            assert set(m44b_df["lc_source_year"].to_list()) == {2025}
            assert set(m44b_df["obs_date"].to_list()) == {date(2026, 1, 1)}
            assert cmr_route.call_count >= 4

    c_cmr_land = build_container(
        settings=PyroSyncSettings(
            data_dir=tmp_path / "data_cmr_land",
            config_dir=repo_root / "configs",
            firms_map_key=SecretStr(""),
            land_source="cmr_sinusoidal",
        ),
        require_credentials=False,
    )
    async with c_cmr_land:
        land_ext = c_cmr_land.extractor_factory.create_global(SourceAPI.APPEEARS)
        assert isinstance(land_ext, GlobalLandStacExtractor)
        assert land_ext._http._client.auth is None
        assert land_ext._download_client._client.auth is not None
        assert land_ext._http is not land_ext._download_client


@pytest.mark.asyncio
async def test_global_land_stac_defers_ledger_commits_until_unit_succeeds(
    tmp_path: Path,
) -> None:
    checkpoints = SqliteCheckpointStore(tmp_path / "state.db")
    blob_store = RawBlobStore(tmp_path / "raw_blobs")
    lut_store = SinusoidalH3LutStore(tmp_path / "luts")
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
    )

    x_min, _, x_max, y_max = sinusoidal_tile_bounds_m(13, 9)
    px = (x_max - x_min) / 24
    crs_proj4 = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={R_EARTH_M} +units=m +no_defs"
    ndvi_tif = tmp_path / "ndvi_item.tif"
    with rasterio.open(
        ndvi_tif,
        "w",
        driver="GTiff",
        height=24,
        width=24,
        count=1,
        dtype=np.int16,
        crs=crs_proj4,
        transform=from_origin(x_min, y_max, px, px),
    ) as dst:
        dst.write(np.full((1, 24, 24), 6000, dtype=np.int16))
    ndvi_bytes = ndvi_tif.read_bytes()
    fail_second = True

    def _second_item_resp(_req: httpx.Request) -> httpx.Response:
        if fail_second:
            return httpx.Response(500, text="stac item outage")
        return httpx.Response(200, content=ndvi_bytes)

    def _fake_stac(_q: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": "MOD13Q1.A2026001.h13v09.061",
                "properties": {"datetime": "2026-01-01T00:00:00Z"},
                "assets": {"_250m_16_days_NDVI": {"href": "https://mpc-land.test/ndvi_1.tif"}},
            },
            {
                "id": "MOD13Q1.A2026017.h13v09.061",
                "properties": {"datetime": "2026-01-17T00:00:00Z"},
                "assets": {"_250m_16_days_NDVI": {"href": "https://mpc-land.test/ndvi_2.tif"}},
            },
        ]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://mpc-land.test/ndvi_1.tif").mock(
            return_value=httpx.Response(200, content=ndvi_bytes)
        )
        router.get("https://mpc-land.test/ndvi_2.tif").mock(side_effect=_second_item_resp)

        async with (
            httpx.AsyncClient() as raw_http,
            ResilientHttpClient(
                raw_http,
                rate_limiter=limiter,
                max_attempts=1,
                min_wait_seconds=0.01,
                sleep_fn=_instant_sleep,
            ) as http_client,
        ):
            ext = GlobalLandStacExtractor(
                http_client=http_client,
                raw_blob_store=blob_store,
                tile_ledger=checkpoints,
                lut_store=lut_store,
                grid_resolution=6,
                stac_search_fn=_fake_stac,
            )
            unit = GlobalWorkUnit(
                unit_id="land-defer-vi",
                source_api=SourceAPI.APPEEARS,
                product="MOD13Q1.061",
                tier=ProcessingTier.SP,
                window=DateWindow(date(2026, 1, 1), date(2026, 2, 1)),
                tile_id="h13v09",
                target_shards=(),
            )
            with pytest.raises(PyroSyncError, match="HTTP 500"):
                await ext.extract_global_batch(unit, run_id="run-land-defer-1")

            assert not checkpoints.has_tile_granule("h13v09", "MOD13Q1.061", date(2026, 1, 1))
            assert not checkpoints.has_tile_granule("h13v09", "MOD13Q1.061", date(2026, 1, 17))
            with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
                statuses = dict(
                    conn.execute(
                        "SELECT obs_date, status FROM tile_granules WHERE product = 'MOD13Q1.061'"
                    ).fetchall()
                )
            assert statuses == {"2026-01-01": "FAILED", "2026-01-17": "FAILED"}

            fail_second = False
            lf, _ = await ext.extract_global_batch(unit, run_id="run-land-defer-2")
            df = lf.collect()
            assert {date(2026, 1, 1), date(2026, 1, 17)} == set(df["obs_date"].to_list())
            assert checkpoints.has_tile_granule("h13v09", "MOD13Q1.061", date(2026, 1, 1))
            assert checkpoints.has_tile_granule("h13v09", "MOD13Q1.061", date(2026, 1, 17))
