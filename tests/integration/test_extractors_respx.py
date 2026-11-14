"""Integration tests using respx across all 5 NASA API extractors and ExtractorFactory."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import RegionSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import BoundingBox, DateWindow
from pyrosync.infrastructure.auth.appeears_auth import AppeearsAuthProvider
from pyrosync.infrastructure.auth.earthdata_auth import EarthdataRedirectAuth
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import GeoTiffAppeearsDecoder
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.ornl_grid_decoder import OrnlGridDecoder
from pyrosync.infrastructure.extractors.appeears_extractor import AppeearsExtractor
from pyrosync.infrastructure.extractors.cmr_lpdaac_extractor import CmrLpDaacExtractor
from pyrosync.infrastructure.extractors.factory import ExtractorFactory
from pyrosync.infrastructure.extractors.firms_extractor import FirmsExtractor
from pyrosync.infrastructure.extractors.ornl_modis_extractor import (
    OrnlModisExtractor,
    plan_ornl_geodesic_tiles,
)
from pyrosync.infrastructure.extractors.power_extractor import PowerExtractor, plan_power_tiles
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.persistence.sqlite_checkpoint_store import SqliteCheckpointStore

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


async def _instant_sleep(_: float) -> None:
    return None


@respx.mock
async def test_firms_extractor_availability_and_14_vs_15_col_normalization(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
) -> None:
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    limiter = TokenBucketRateLimiter(
        capacity=5000.0, refill_rate_per_sec=7.5, sleep_fn=_instant_sleep
    )

    respx.get("https://firms.test/api/data_availability/csv/secret-key/all").mock(
        return_value=httpx.Response(
            200, content=(FIXTURES_DIR / "firms_availability.csv").read_bytes()
        )
    )
    respx.get(
        "https://firms.test/api/area/csv/secret-key/VIIRS_SNPP_NRT/-48.5,-12.0,-42.5,-5.5/3/2025-09-12"
    ).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0.1"}),
            httpx.Response(200, content=(FIXTURES_DIR / "firms_14col_nrt.csv").read_bytes()),
        ]
    )
    respx.get(
        "https://firms.test/api/area/csv/secret-key/MODIS_SP/-48.5,-12.0,-42.5,-5.5/2/2025-09-08"
    ).mock(
        return_value=httpx.Response(200, content=(FIXTURES_DIR / "firms_15col_sp.csv").read_bytes())
    )
    respx.get(
        "https://firms.test/api/area/csv/secret-key/MODIS_SP/-48.5,-12.0,-42.5,-5.5/1/2025-09-01"
    ).mock(
        return_value=httpx.Response(
            200,
            text="latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight,type\n",
        )
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(
            raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
        ) as http_client,
    ):
        extractor = FirmsExtractor(
            http_client, blob_store, "secret-key", base_url="https://firms.test"
        )
        avail = await extractor.fetch_sp_max_dates()
        assert avail["MODIS_SP"] == date(2025, 9, 10)
        assert avail["VIIRS_SNPP_SP"] == date(2025, 9, 10)

        nrt_lf, nrt_audit = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 12), date(2025, 9, 14)),
            None,
            "VIIRS_SNPP_NRT",
            ProcessingTier.NRT,
            "run-firms-1",
        )
        nrt_df = nrt_lf.collect()
        assert nrt_df.schema == arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        assert nrt_df["type_raw"].null_count() == 2
        assert nrt_df["acq_time"][0] == "0430"
        assert "secret-key" not in nrt_audit.source_endpoint
        assert nrt_audit.raw_blob_uri is not None
        assert blob_store.verify_checksum(nrt_audit.raw_blob_uri, nrt_audit.payload_checksum_sha256)

        sp_lf, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 8), date(2025, 9, 9)),
            None,
            "MODIS_SP",
            ProcessingTier.SP,
            "run-firms-2",
        )
        sp_df = sp_lf.collect()
        assert sp_df.schema == arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)
        assert sp_df["type_raw"].to_list() == [0, 0]
        assert sp_df["acq_time"][0] == "0430"

        empty_lf, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 1), date(2025, 9, 1)),
            None,
            "MODIS_SP",
            ProcessingTier.SP,
            "run-firms-empty",
        )
        assert empty_lf.collect().is_empty()

        with pytest.raises(ConfigurationError, match="at most 5 days"):
            await extractor.extract_partition(
                cerrado_region,
                DateWindow(date(2025, 9, 1), date(2025, 9, 6)),
                None,
                "MODIS_SP",
                ProcessingTier.SP,
                "run-firms-too-long",
            )


@respx.mock
async def test_power_extractor_tiling_clamping_point_fallback_and_lag(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
) -> None:
    # Verify tiling guarantees 2.0 <= span <= 4.5 deg everywhere & supports /point fallback
    tiles = plan_power_tiles(cerrado_region.region_id, cerrado_region.bbox)
    assert len(tiles) == 4
    for tile in tiles:
        assert 2.0 <= tile.bbox.width_deg <= 4.5
        assert 2.0 <= tile.bbox.height_deg <= 4.5

    tiny_bbox = BoundingBox(west=-46.0, south=-9.2, east=-45.2, north=-8.6)
    expanded = plan_power_tiles("tiny", tiny_bbox)
    assert len(expanded) == 1
    assert expanded[0].bbox.width_deg >= 2.0 and expanded[0].bbox.height_deg >= 2.0

    point_tiles = plan_power_tiles("tiny", tiny_bbox, point_fallback=True)
    assert len(point_tiles) >= 1 and "_point_" in point_tiles[0].tile_id

    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    limiter = TokenBucketRateLimiter(
        capacity=20.0, refill_rate_per_sec=3.0, sleep_fn=_instant_sleep
    )

    regional_route = respx.get("https://power.test/api/temporal/daily/regional").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, content=(FIXTURES_DIR / "power_regional.geojson").read_bytes()),
        ]
    )
    point_payload = json.loads((FIXTURES_DIR / "power_regional.geojson").read_text())["features"][0]
    respx.get("https://power.test/api/temporal/daily/point").mock(
        return_value=httpx.Response(200, json=point_payload)
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(
            raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
        ) as http_client,
    ):
        extractor = PowerExtractor(
            http_client,
            blob_store,
            base_url="https://power.test",
            merra2_lag_days=3,
            today_fn=lambda: date(2025, 9, 10),
        )
        lf, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 1), date(2025, 9, 9)),
            tiles[0],
            "MERRA2_AG",
            ProcessingTier.REANALYSIS,
            "run-pwr-1",
        )
        df = lf.collect()
        assert df.schema == arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
        assert regional_route.call_count == 2
        assert regional_route.calls[0].request.url.params["end"] == "20250907"
        assert limiter.current_refill_rate == pytest.approx(1.5)

        pt_lf, pt_audit = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 1), date(2025, 9, 7)),
            point_tiles[0],
            "MERRA2_AG",
            ProcessingTier.REANALYSIS,
            "run-pwr-pt",
        )
        assert pt_audit.source_endpoint == "/api/temporal/daily/point"
        assert pt_lf.collect().height == 2


@respx.mock
async def test_ornl_modis_extractor_geodesic_tiling_and_10_date_batching(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
) -> None:
    tiles = plan_ornl_geodesic_tiles(cerrado_region.region_id, cerrado_region.bbox)
    assert len(tiles) >= 16

    # Build 12 composite dates in window -> must trigger exactly 2 /subset batch calls (10 + 2)
    dates_payload = {
        "dates": [
            {
                "modis_date": f"A2025{241 + i * 2:03d}",
                "calendar_date": date.fromordinal(
                    date(2025, 8, 29).toordinal() + i * 2
                ).isoformat(),
            }
            for i in range(12)
        ]
    }
    respx.get("https://ornl.test/rst/api/v1/MOD14A1/dates").mock(
        return_value=httpx.Response(200, json=dates_payload)
    )
    subset_route = respx.get("https://ornl.test/rst/api/v1/MOD14A1/subset").mock(
        return_value=httpx.Response(200, content=(FIXTURES_DIR / "ornl_subset.json").read_bytes())
    )

    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(raw_client, sleep_fn=_instant_sleep) as http_client,
    ):
        extractor = OrnlModisExtractor(
            http_client,
            blob_store,
            OrnlGridDecoder(),
            base_url="https://ornl.test/rst/api/v1",
        )
        lf, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 8, 29), date(2025, 9, 25)),
            tiles[0],
            "MOD14A1",
            ProcessingTier.SP,
            "run-ornl-1",
        )
        df = lf.collect()

    assert df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    assert subset_route.call_count == 2
    assert subset_route.calls[0].request.url.params["kmAboveBelow"] == "90"
    assert subset_route.calls[0].request.url.params["startDate"] == "A2025241"
    assert subset_route.calls[0].request.url.params["endDate"] == "A2025259"
    assert subset_route.calls[1].request.url.params["startDate"] == "A2025261"
    assert subset_route.calls[1].request.url.params["endDate"] == "A2025263"


@respx.mock
async def test_cmr_lpdaac_extractor_search_after_s3_redirect_and_swath_pairing(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
    synthetic_vnp14a1_hdf5: Path,
    synthetic_vnp_swath_pair: tuple[Path, Path],
) -> None:
    cmr_pages = json.loads((FIXTURES_DIR / "cmr_granules.json").read_text())
    l3_bytes = synthetic_vnp14a1_hdf5.read_bytes()

    def _cmr_search_handler(request: httpx.Request) -> httpx.Response:
        short_name = request.url.params.get("short_name", "")
        if short_name == "VNP14A1":
            cursor = request.headers.get("CMR-Search-After")
            if cursor is None:
                return httpx.Response(
                    200, json=cmr_pages["page_1"], headers={"CMR-Search-After": "cursor-page-2"}
                )
            return httpx.Response(200, json=cmr_pages["page_2"])
        if short_name == "VNP14IMG":
            return httpx.Response(
                200,
                json={
                    "feed": {
                        "entry": [
                            {
                                "id": "G-FIRE-1",
                                "producer_granule_id": "VNP14IMG.A2025245.1630.002.nc",
                                "time_start": "2025-09-02T16:30:00Z",
                                "time_end": "2025-09-02T16:36:00Z",
                                "links": [
                                    {
                                        "href": "https://data.lpdaac.earthdatacloud.nasa.gov/swath_fire.nc"
                                    }
                                ],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "feed": {
                    "entry": [
                        {
                            "id": "G-GEO-1",
                            "producer_granule_id": "VNP03IMG.A2025245.1630.002.nc",
                            "time_start": "2025-09-02T16:30:00Z",
                            "time_end": "2025-09-02T16:36:00Z",
                            "links": [
                                {"href": "https://data.lpdaac.earthdatacloud.nasa.gov/swath_geo.nc"}
                            ],
                        }
                    ]
                }
            },
        )

    respx.get("https://cmr.test/search/granules.json").mock(side_effect=_cmr_search_handler)

    # EDL redirect flow -> S3 without Authorization header
    s3_auth_headers: list[str | None] = []

    def _s3_l3_handler(req: httpx.Request) -> httpx.Response:
        s3_auth_headers.append(req.headers.get("Authorization"))
        return httpx.Response(200, content=l3_bytes)

    for suffix in ("VNP14A1.A2025245.h13v09.002.h5", "VNP14A1.A2025246.h13v09.002.h5"):
        respx.get(
            f"https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/VNP14A1.002/{suffix}"
        ).mock(
            return_value=httpx.Response(
                302, headers={"Location": f"https://s3.us-west-2.amazonaws.com/data/{suffix}"}
            )
        )
        respx.get(f"https://s3.us-west-2.amazonaws.com/data/{suffix}").mock(
            side_effect=_s3_l3_handler
        )

    fire_nc, geo_nc = synthetic_vnp_swath_pair
    respx.get("https://data.lpdaac.earthdatacloud.nasa.gov/swath_fire.nc").mock(
        return_value=httpx.Response(200, content=fire_nc.read_bytes())
    )
    respx.get("https://data.lpdaac.earthdatacloud.nasa.gov/swath_geo.nc").mock(
        return_value=httpx.Response(200, content=geo_nc.read_bytes())
    )

    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    edl_auth = EarthdataRedirectAuth(token="edl-bearer-token")
    async with (
        httpx.AsyncClient() as search_raw,
        httpx.AsyncClient(auth=edl_auth, follow_redirects=False) as dl_raw,
        ResilientHttpClient(search_raw, sleep_fn=_instant_sleep) as search_client,
        ResilientHttpClient(dl_raw, sleep_fn=_instant_sleep) as dl_client,
    ):
        l3_extractor = CmrLpDaacExtractor(
            search_client,
            dl_client,
            blob_store,
            Hdf5ViirsDecoder(),
            mask_mode="gridded_1km",
            cmr_base_url="https://cmr.test",
        )
        l3_lf, l3_audit = await l3_extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 2), date(2025, 9, 3)),
            None,
            "VNP14A1.002",
            ProcessingTier.SP,
            "run-cmr-l3",
        )
        l3_df = l3_lf.collect()
        assert l3_df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
        assert l3_df.height > 0
        assert s3_auth_headers == [None, None]
        assert l3_audit.raw_blob_uri is not None
        assert blob_store.verify_checksum(l3_audit.raw_blob_uri, l3_audit.payload_checksum_sha256)

        l2_extractor = CmrLpDaacExtractor(
            search_client,
            dl_client,
            blob_store,
            Hdf5ViirsDecoder(),
            mask_mode="swath_375m",
            cmr_base_url="https://cmr.test",
        )
        l2_lf, _ = await l2_extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 9, 2), date(2025, 9, 2)),
            None,
            "VNP14IMG.002",
            ProcessingTier.SP,
            "run-cmr-l2",
        )
        assert l2_lf.collect().height == 24


@respx.mock
async def test_appeears_extractor_submit_persist_resume_and_factory(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
    synthetic_appeears_geotiffs: dict[str, Path],
) -> None:
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state.db")
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    submitted_payloads: list[dict[str, object]] = []

    respx.post("https://appeears.test/api/login").mock(
        return_value=httpx.Response(200, json={"token": "appeears-tok-1"})
    )

    def _submit_task(request: httpx.Request) -> httpx.Response:
        submitted_payloads.append(json.loads(request.content))
        return httpx.Response(202, json={"task_id": "task-abc-123"})

    submit_route = respx.post("https://appeears.test/api/task").mock(side_effect=_submit_task)
    respx.get("https://appeears.test/api/task/task-abc-123").mock(
        side_effect=[
            httpx.Response(200, json={"status": "processing"}),
            httpx.Response(200, json={"status": "done"}),
            httpx.Response(200, json={"status": "done"}),
        ]
    )
    respx.get("https://appeears.test/api/bundle/task-abc-123").mock(
        return_value=httpx.Response(
            200,
            json={
                "files": [
                    {
                        "file_id": "f-dem",
                        "file_name": "NASADEM_HGT.001_NASADEM_HGT_doy2000042_aid0001.tif",
                    }
                ]
            },
        )
    )
    respx.get("https://appeears.test/api/bundle/task-abc-123/f-dem").mock(
        return_value=httpx.Response(
            200, content=synthetic_appeears_geotiffs["nasadem"].read_bytes()
        )
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(raw_client, sleep_fn=_instant_sleep) as http_client,
    ):
        auth_provider = AppeearsAuthProvider(
            "user", "pass", base_url="https://appeears.test/api", http_client=raw_client
        )
        extractor = AppeearsExtractor(
            http_client,
            auth_provider,
            checkpoints,
            blob_store,
            GeoTiffAppeearsDecoder(),
            base_url="https://appeears.test/api",
            initial_poll_seconds=0.01,
            max_poll_seconds=0.02,
            sleep_fn=_instant_sleep,
        )

        # Validate unclosed GeoJSON rejection before hitting HTTP
        unclosed = RegionSpec(
            region_id="bad_poly",
            display_name="Bad",
            bbox=cerrado_region.bbox,
            h3_resolution=7,
            sub_h3_resolution=8,
            timezone_iana="UTC",
            fire_season_months=(9,),
            geojson_polygon={
                "type": "Polygon",
                "coordinates": [[[-48.0, -10.0], [-45.0, -10.0], [-45.0, -8.0], [-48.0, -8.0]]],
            },
        )
        with pytest.raises(ConfigurationError, match="closed"):
            await extractor.extract_partition(
                unclosed,
                DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
                None,
                "NASADEM_HGT.001",
                ProcessingTier.STATIC,
                "run-bad-poly",
            )

        # First run: submits task, persists task_id in SQLite, polls, downloads & decodes
        lf, audit = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
            None,
            "NASADEM_HGT.001",
            ProcessingTier.STATIC,
            "run-app-1",
        )
        df = lf.collect()
        assert df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
        assert df.height > 0
        assert submit_route.call_count == 1
        assert submitted_payloads[0]["params"]["dates"] == [  # type: ignore[index]
            {"startDate": "01-01-2025", "endDate": "12-31-2025"}
        ]
        task_name = "cerrado_matopiba__NASADEM_HGT.001__20250101_20251231"
        assert checkpoints.get_appeears_task(task_name) == ("task-abc-123", "done")
        assert audit.raw_blob_uri is not None
        assert blob_store.verify_checksum(audit.raw_blob_uri, audit.payload_checksum_sha256)

        # Second run with same window skips POST /task cleanly via SQLite WAL checkpoint
        lf2, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
            None,
            "NASADEM_HGT.001",
            ProcessingTier.STATIC,
            "run-app-2",
        )
        assert submit_route.call_count == 1
        assert lf2.collect().height == df.height

        # Factory registration and lookup
        firms_ex = FirmsExtractor(http_client, blob_store, "k")
        power_ex = PowerExtractor(http_client, blob_store)
        ornl_ex = OrnlModisExtractor(http_client, blob_store, OrnlGridDecoder())
        cmr_ex = CmrLpDaacExtractor(http_client, http_client, blob_store, Hdf5ViirsDecoder())
        factory = ExtractorFactory([firms_ex, power_ex, ornl_ex, cmr_ex, extractor])
        assert len(factory.supported_apis()) == 5
        assert factory.create(SourceAPI.APPEEARS) is extractor

        empty_factory = ExtractorFactory()
        with pytest.raises(ConfigurationError, match="No extractor registered"):
            empty_factory.create(SourceAPI.FIRMS)


@respx.mock
async def test_appeears_extractor_resubmits_terminal_tasks_and_retries_on_401(
    lakehouse_dirs: dict[str, Path],
    cerrado_region: RegionSpec,
    synthetic_appeears_geotiffs: dict[str, Path],
) -> None:
    checkpoints = SqliteCheckpointStore(lakehouse_dirs["checkpoints"] / "state_recovery.db")
    blob_store = RawBlobStore(lakehouse_dirs["raw_blobs"])
    task_name = "cerrado_matopiba__NASADEM_HGT.001__20250101_20251231"
    checkpoints.save_appeears_task(
        task_name,
        "expired-task-001",
        cerrado_region.region_id,
        "NASADEM_HGT.001",
        "2025-01-01..2025-12-31",
        "expired",
    )

    login_route = respx.post("https://appeears.test/api/login").mock(
        side_effect=[
            httpx.Response(200, json={"token": "appeears-tok-1"}),
            httpx.Response(200, json={"token": "appeears-tok-2"}),
        ]
    )
    submit_route = respx.post("https://appeears.test/api/task").mock(
        return_value=httpx.Response(202, json={"task_id": "fresh-task-999"})
    )

    seen_poll_auth: list[str | None] = []

    def _poll_handler(request: httpx.Request) -> httpx.Response:
        auth_hdr = request.headers.get("Authorization")
        seen_poll_auth.append(auth_hdr)
        if auth_hdr == "Bearer appeears-tok-1":
            return httpx.Response(401)
        return httpx.Response(200, json={"status": "done"})

    respx.get("https://appeears.test/api/task/fresh-task-999").mock(side_effect=_poll_handler)
    respx.get("https://appeears.test/api/bundle/fresh-task-999").mock(
        return_value=httpx.Response(
            200,
            json={
                "files": [
                    {
                        "file_id": "f-dem",
                        "file_name": "NASADEM_HGT.001_NASADEM_HGT_doy2000042_aid0001.tif",
                    }
                ]
            },
        )
    )
    respx.get("https://appeears.test/api/bundle/fresh-task-999/f-dem").mock(
        return_value=httpx.Response(
            200, content=synthetic_appeears_geotiffs["nasadem"].read_bytes()
        )
    )

    async with (
        httpx.AsyncClient() as raw_client,
        ResilientHttpClient(raw_client, sleep_fn=_instant_sleep) as http_client,
    ):
        auth_provider = AppeearsAuthProvider(
            "user", "pass", base_url="https://appeears.test/api", http_client=raw_client
        )
        extractor = AppeearsExtractor(
            http_client,
            auth_provider,
            checkpoints,
            blob_store,
            GeoTiffAppeearsDecoder(),
            base_url="https://appeears.test/api",
            initial_poll_seconds=0.01,
            max_poll_seconds=0.02,
            sleep_fn=_instant_sleep,
        )
        lf, _ = await extractor.extract_partition(
            cerrado_region,
            DateWindow(date(2025, 1, 1), date(2025, 12, 31)),
            None,
            "NASADEM_HGT.001",
            ProcessingTier.STATIC,
            "run-app-recover",
        )
        df = lf.collect()

    assert df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    assert df.height > 0
    assert submit_route.call_count == 1
    assert login_route.call_count == 2
    assert seen_poll_auth == ["Bearer appeears-tok-1", "Bearer appeears-tok-2"]
    assert checkpoints.get_appeears_task(task_name) == ("fresh-task-999", "done")
