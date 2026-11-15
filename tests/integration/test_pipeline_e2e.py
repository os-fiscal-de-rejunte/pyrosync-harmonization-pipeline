"""End-to-end 5-API Medallion pipeline, DI container, and Typer CLI integration tests."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import h5py
import httpx
import numpy as np
import polars as pl
import pytest
import rasterio
import respx
from rasterio.transform import from_origin
from typer.testing import CliRunner

import pyrosync.cli.main as cli_main
import pyrosync.infrastructure.config.container as container_mod
from pyrosync.application.dto.requests import RunPipelineRequest
from pyrosync.cli.main import app
from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    GOLD_DIM_DATE_ARROW_SCHEMA,
    GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    GOLD_DIM_H3_CELL_ARROW_SCHEMA,
    GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
    GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
    GOLD_DIM_WEATHER_ARROW_SCHEMA,
    GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
    GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.contracts.gold_contracts import (
    GOLD_DIMENSION_PKS,
    SENTINEL_STR_KEY,
    find_orphaned_foreign_keys,
    has_unique_primary_key,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.enums import SourceAPI
from pyrosync.infrastructure.config.container import build_container
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)

_RUNNER = CliRunner()


def _install_virtual_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[float], Awaitable[None]]:
    t_now = [0.0]

    async def _fast_sleep(seconds: float) -> None:
        t_now[0] += max(0.0, seconds)

    orig_limiter = TokenBucketRateLimiter

    def _make_limiter(
        capacity: float,
        refill_rate_per_sec: float,
        **kwargs: Any,
    ) -> TokenBucketRateLimiter:
        return orig_limiter(
            capacity,
            refill_rate_per_sec,
            **{**kwargs, "now_fn": lambda: t_now[0], "sleep_fn": _fast_sleep},
        )

    monkeypatch.setattr(container_mod, "TokenBucketRateLimiter", _make_limiter)
    return _fast_sleep


def _write_e2e_configs(cfg_dir: Path, *, repo_root: Path) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "settings.yaml").write_text(
        (repo_root / "configs" / "settings.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (cfg_dir / "harmonization.yaml").write_text(
        (repo_root / "configs" / "harmonization.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (cfg_dir / "shards.yaml").write_text(
        "\n".join(
            [
                "shard_resolution: 1",
                "grid_resolution: 6",
                "detection_h3_resolution: 7",
                "sub_h3_resolution: 8",
                "aoi_presets:",
                "  cerrado_mini:",
                "    display_name: Cerrado Mini E2E",
                "    bbox:",
                "      west: -46.25",
                "      south: -9.40",
                "      east: -45.10",
                "      north: -8.65",
                "    geojson_polygon:",
                "      type: Polygon",
                "      coordinates:",
                "        - - [-46.25, -9.40]",
                "          - [-45.10, -9.40]",
                "          - [-45.10, -8.65]",
                "          - [-46.25, -8.65]",
                "          - [-46.25, -9.40]",
                "    timezone_iana: America/Sao_Paulo",
                "    fire_season_months: [8, 9, 10]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (cfg_dir / "sensors.yaml").write_text(
        "\n".join(
            [
                "sensors:",
                "  - sensor_code: MODIS_TERRA",
                "    sensor_family: MODIS",
                "    instrument: MODIS",
                "    satellite: Terra",
                "    firms_sp_source: MODIS_SP",
                "    firms_nrt_source: MODIS_NRT",
                "    ornl_product: MOD14A1",
                "    cmr_gridded_short_name: null",
                "    cmr_swath_short_name: null",
                "    cmr_geo_short_name: null",
                "    nadir_res_m: 1000",
                "    nadir_area_km2: 1.0",
                "    orbital_altitude_km: 705.0",
                "    mir_band_name: Band_21_22",
                "    tir_band_name: Band_31",
                "    epochs:",
                '      - nominal_overpass_lst: "10:30"',
                "        orbital_drift_flag: false",
                '        valid_from_date: "2000-02-24"',
                "        valid_to_date: null",
                "  - sensor_code: VIIRS_SNPP",
                "    sensor_family: VIIRS",
                "    instrument: VIIRS",
                "    satellite: Suomi-NPP",
                "    firms_sp_source: VIIRS_SNPP_SP",
                "    firms_nrt_source: VIIRS_SNPP_NRT",
                "    ornl_product: null",
                "    cmr_gridded_short_name: VNP14A1",
                "    cmr_swath_short_name: VNP14IMG",
                "    cmr_geo_short_name: VNP03IMG",
                "    nadir_res_m: 375",
                "    nadir_area_km2: 0.140625",
                "    orbital_altitude_km: 824.0",
                "    mir_band_name: I4",
                "    tir_band_name: I5",
                "    epochs:",
                '      - nominal_overpass_lst: "13:30"',
                "        orbital_drift_flag: false",
                '        valid_from_date: "2012-01-20"',
                "        valid_to_date: null",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _build_synthetic_vnp14a1_bytes(tmp_path: Path, obs_date_str: str, filename: str) -> bytes:
    path = tmp_path / filename
    fire_mask = np.full((24, 24), 5, dtype=np.uint8)
    fire_mask[21, 10] = 8
    fire_mask[21, 11] = 5

    max_frp = np.full((24, 24), -999.0, dtype=np.float32)
    max_frp[21, 10] = 32.0

    qa = np.full((24, 24), 0b10, dtype=np.uint32)
    with h5py.File(path, "w") as h5f:
        h5f.attrs["HorizontalTileNumber"] = 13
        h5f.attrs["VerticalTileNumber"] = 9
        h5f.attrs["RangeBeginningDate"] = obs_date_str.encode("utf-8")
        grp = h5f.create_group("HDFEOS/GRIDS/VNP_Grid_1km_Fire/Data Fields")
        grp.create_dataset("FireMask", data=fire_mask)
        frp_ds = grp.create_dataset("MaxFRP", data=max_frp)
        frp_ds.attrs["_FillValue"] = np.float32(-999.0)
        grp.create_dataset("QA", data=qa)
    return path.read_bytes()


def _build_mod44b_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "MOD44B.061_Percent_Tree_Cover_doy2025065_aid0001.tif"
    data = np.full((20, 20), 42, dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(-45.60, -8.75, 0.01, 0.01),
        nodata=255,
    ) as dst:
        dst.write(data, 1)
    return path.read_bytes()


def _install_five_api_mocks(
    *,
    tmp_path: Path,
    synthetic_appeears_geotiffs: dict[str, Path],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Installs respx HTTP routes for all 5 NASA APIs with mutable SP availability state."""
    vnp_bytes_sep08 = _build_synthetic_vnp14a1_bytes(
        tmp_path, "2025-09-08", "VNP14A1.A2025251.h13v09.002.h5"
    )
    vnp_bytes_sep12 = _build_synthetic_vnp14a1_bytes(
        tmp_path, "2025-09-12", "VNP14A1.A2025255.h13v09.002.h5"
    )
    mod44b_bytes = _build_mod44b_bytes(tmp_path)
    appeears_files = {
        "NASADEM_HGT.001": (
            "NASADEM_HGT.001_NASADEM_HGT_doy2000042_aid0001.tif",
            synthetic_appeears_geotiffs["nasadem"].read_bytes(),
        ),
        "MCD12Q1.061": (
            "MCD12Q1.061_LC_Type1_doy2025001_aid0001.tif",
            synthetic_appeears_geotiffs["mcd12q1"].read_bytes(),
        ),
        "MOD13Q1.061": (
            "MOD13Q1.061__250m_16_days_NDVI_doy2025241_aid0001.tif",
            synthetic_appeears_geotiffs["mod13q1"].read_bytes(),
        ),
        "MOD44B.061": (
            "MOD44B.061_Percent_Tree_Cover_doy2025065_aid0001.tif",
            mod44b_bytes,
        ),
    }

    # 1. FIRMS availability + area CSV
    def _firms_avail(_: httpx.Request) -> httpx.Response:
        sp_max = str(state["sp_max_date"])
        csv_body = "\n".join(
            [
                "data_id,min_date,max_date",
                f"MODIS_SP,2000-11-01,{sp_max}",
                "MODIS_NRT,2025-07-01,2025-09-15",
                f"VIIRS_SNPP_SP,2012-01-20,{sp_max}",
            ]
        )
        return httpx.Response(200, text=csv_body)

    firms_area_re = re.compile(
        r"^https://firms\.modaps\.eosdis\.nasa\.gov/api/area/csv/[^/]+/"
        r"(?P<product>[^/]+)/[^/]+/(?P<days>\d+)/(?P<start>\d{4}-\d{2}-\d{2})$"
    )

    def _firms_area(request: httpx.Request, **_: Any) -> httpx.Response:
        match = firms_area_re.match(str(request.url))
        assert match is not None
        product = match.group("product")
        days = int(match.group("days"))
        win_start = date.fromisoformat(match.group("start"))
        win_end = win_start + timedelta(days=days - 1)
        is_sp = product.endswith("_SP")
        header = (
            "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,"
            "instrument,confidence,version,bright_t31,frp,daynight" + (",type" if is_sp else "")
        )
        rows: list[str] = [header]

        def _in_win(d_str: str) -> bool:
            d_val = date.fromisoformat(d_str)
            return win_start <= d_val <= win_end

        if product == "MODIS_SP" and _in_win("2025-09-08"):
            rows.append(
                "-8.7508,-45.5015,328.4,1.10,1.05,2025-09-08,0430,T,MODIS,88,6.1,294.0,22.5,N,0"
            )
        elif product == "VIIRS_SNPP_SP" and _in_win("2025-09-08"):
            rows.append(
                "-8.7510,-45.5018,340.0,0.40,0.40,2025-09-08,1630,N,VIIRS,h,2.0,295.0,19.0,D,0"
            )
        elif product == "MODIS_NRT" and _in_win("2025-09-12"):
            # Two nearby NRT detections on 2025-09-12 (NRT-only cluster) plus 1 invalid row
            rows.append(
                "-8.9100,-45.4100,320.0,1.05,1.02,2025-09-12,0500,T,MODIS,75,6.1NRT,292.0,14.0,N"
            )
            rows.append(
                "-8.9103,-45.4102,321.0,1.05,1.02,2025-09-12,0515,A,MODIS,78,6.1NRT,293.0,15.5,N"
            )
            rows.append(
                "95.0,-45.4102,321.0,1.05,1.02,2025-09-12,0520,A,MODIS,78,6.1NRT,293.0,15.5,N"
            )
        elif product == "VIIRS_SNPP_SP" and _in_win("2025-09-12") and state["sp_reconciled"]:
            # After SP backfill, VIIRS SP confirms a different location on 2025-09-12
            rows.append(
                "-9.1040,-45.2105,342.0,0.41,0.39,2025-09-12,1635,N,VIIRS,h,2.0,296.0,21.0,D,0"
            )
        elif product == "VIIRS_SNPP_NRT" and _in_win("2025-09-13"):
            rows.append(
                "-9.1045,-45.2110,335.0,0.41,0.39,2025-09-13,1635,N,VIIRS,h,2.0NRT,298.0,18.4,D"
            )
        return httpx.Response(200, text="\n".join(rows) + "\n")

    respx.get(
        re.compile(
            r"^https://firms\.modaps\.eosdis\.nasa\.gov/api/data_availability/csv/[^/]+/all$"
        )
    ).mock(side_effect=_firms_avail)
    respx.get(firms_area_re).mock(side_effect=_firms_area)

    # 2. NASA POWER daily GeoJSON across MERRA-2 cells covering target shard
    def _power_regional(_: httpx.Request) -> httpx.Response:
        dates = [f"202509{day:02d}" for day in range(8, 14)]
        parameter_block = {
            "T2M": {d: 28.5 + idx * 0.2 for idx, d in enumerate(dates)},
            "RH2M": {d: 40.0 + idx for idx, d in enumerate(dates)},
            "WS10M": {d: 3.5 for d in dates},
            "WD10M": {d: 115.0 for d in dates},
            "PRECTOTCORR": {d: 0.0 for d in dates},
            "GWETTOP": {d: 0.30 for d in dates},
            "GWETROOT": {d: 0.44 for d in dates},
        }
        payload = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lon, lat, 420.5]},
                    "properties": {"parameter": parameter_block},
                }
                for lat in (-9.5, -9.0, -8.5)
                for lon in (-46.25, -45.625, -45.0)
            ],
        }
        return httpx.Response(200, json=payload)

    respx.get(re.compile(r"^https://power\.larc\.nasa\.gov/api/temporal/daily/regional.*$")).mock(
        side_effect=_power_regional
    )

    # 3. ORNL DAAC MODIS REST v1
    respx.get("https://modis.ornl.gov/rst/api/v1/MOD14A1/dates").mock(
        return_value=httpx.Response(
            200,
            json={
                "dates": [
                    {"modis_date": "A2025251", "calendar_date": "2025-09-08"},
                    {"modis_date": "A2025255", "calendar_date": "2025-09-12"},
                ]
            },
        )
    )
    respx.get("https://modis.ornl.gov/rst/api/v1/MOD14A1/subset").mock(
        return_value=httpx.Response(
            200,
            json={
                "xllcorner": "-5002344.63",
                "yllcorner": "-974809.95",
                "cellsize": 926.625433055833,
                "nrows": 4,
                "ncols": 4,
                "latitude": -8.75,
                "longitude": -45.5,
                "subset": [
                    {
                        "modis_date": "A2025251",
                        "calendar_date": "2025-09-08",
                        "band": "FireMask",
                        "tile": "h13v09",
                        "data": [5, 5, 5, 5, 5, 8, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
                    },
                    {
                        "modis_date": "A2025251",
                        "calendar_date": "2025-09-08",
                        "band": "QA",
                        "tile": "h13v09",
                        "data": [2] * 16,
                    },
                    {
                        "modis_date": "A2025255",
                        "calendar_date": "2025-09-12",
                        "band": "FireMask",
                        "tile": "h13v09",
                        "data": [5] * 16,
                    },
                    {
                        "modis_date": "A2025255",
                        "calendar_date": "2025-09-12",
                        "band": "QA",
                        "tile": "h13v09",
                        "data": [2] * 16,
                    },
                ],
            },
        )
    )

    # 4. CMR + LP DAAC redirect -> S3
    respx.get("https://cmr.earthdata.nasa.gov/search/granules.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "feed": {
                    "entry": [
                        {
                            "id": "G-E2E-08",
                            "producer_granule_id": "VNP14A1.A2025251.h13v09.002.h5",
                            "time_start": "2025-09-08T00:00:00Z",
                            "time_end": "2025-09-08T23:59:59Z",
                            "links": [
                                {
                                    "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                    "href": "https://data.lpdaac.earthdatacloud.nasa.gov/protected/vnp08.h5",
                                }
                            ],
                        },
                        {
                            "id": "G-E2E-12",
                            "producer_granule_id": "VNP14A1.A2025255.h13v09.002.h5",
                            "time_start": "2025-09-12T00:00:00Z",
                            "time_end": "2025-09-12T23:59:59Z",
                            "links": [
                                {
                                    "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                    "href": "https://data.lpdaac.earthdatacloud.nasa.gov/protected/vnp12.h5",
                                }
                            ],
                        },
                    ]
                }
            },
        )
    )
    for tag, payload_bytes in (("vnp08.h5", vnp_bytes_sep08), ("vnp12.h5", vnp_bytes_sep12)):
        respx.get(f"https://data.lpdaac.earthdatacloud.nasa.gov/protected/{tag}").mock(
            return_value=httpx.Response(
                302, headers={"Location": f"https://s3.us-west-2.amazonaws.com/bucket/{tag}"}
            )
        )

        def _s3_handler(req: httpx.Request, raw_bytes: bytes = payload_bytes) -> httpx.Response:
            state["s3_auth_headers"].append(req.headers.get("Authorization"))
            return httpx.Response(200, content=raw_bytes)

        respx.get(f"https://s3.us-west-2.amazonaws.com/bucket/{tag}").mock(side_effect=_s3_handler)

    # 5. AppEEARS async submit / poll / bundle / geotiff
    respx.post("https://appeears.earthdatacloud.nasa.gov/api/login").mock(
        return_value=httpx.Response(200, json={"token": "appeears-e2e-tok"})
    )

    def _appeears_submit(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        product = str(body["params"]["layers"][0]["product"])
        return httpx.Response(202, json={"task_id": f"task-{product}"})

    respx.post("https://appeears.earthdatacloud.nasa.gov/api/task").mock(
        side_effect=_appeears_submit
    )
    respx.get(
        re.compile(r"^https://appeears\.earthdatacloud\.nasa\.gov/api/task/task-(?P<prod>.+)$")
    ).mock(return_value=httpx.Response(200, json={"status": "done"}))

    bundle_re = re.compile(
        r"^https://appeears\.earthdatacloud\.nasa\.gov/api/bundle/task-(?P<prod>[^/]+)$"
    )
    bundle_file_re = re.compile(
        r"^https://appeears\.earthdatacloud\.nasa\.gov/api/bundle/task-(?P<prod>[^/]+)/f-1$"
    )

    def _bundle_list(request: httpx.Request, **_: Any) -> httpx.Response:
        match = bundle_re.match(str(request.url))
        assert match is not None
        prod = match.group("prod")
        fname = appeears_files[prod][0]
        return httpx.Response(200, json={"files": [{"file_id": "f-1", "file_name": fname}]})

    def _bundle_download(request: httpx.Request, **_: Any) -> httpx.Response:
        match = bundle_file_re.match(str(request.url))
        assert match is not None
        prod = match.group("prod")
        raw_tif = appeears_files[prod][1]
        return httpx.Response(200, content=raw_tif)

    respx.get(bundle_re).mock(side_effect=_bundle_list)
    respx.get(bundle_file_re).mock(side_effect=_bundle_download)
    return state


def _assert_all_gold_contracts(gold_dir: Path) -> None:
    expected_gold = {
        "fact_fire_detections": GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        "fact_grid_daily_fire_state": GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        "dim_date": GOLD_DIM_DATE_ARROW_SCHEMA,
        "dim_h3_cell": GOLD_DIM_H3_CELL_ARROW_SCHEMA,
        "dim_merra2_grid": GOLD_DIM_MERRA2_GRID_ARROW_SCHEMA,
        "dim_sensor": GOLD_DIM_SENSOR_ARROW_SCHEMA,
        "dim_observation_mask": GOLD_DIM_OBSERVATION_MASK_ARROW_SCHEMA,
        "dim_weather": GOLD_DIM_WEATHER_ARROW_SCHEMA,
        "dim_vegetation_land": GOLD_DIM_VEGETATION_LAND_ARROW_SCHEMA,
        "dim_fire_event": GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA,
    }
    gold_repo = AtomicPartitionedParquetRepository(gold_dir)
    frames: dict[str, pl.DataFrame] = {}
    for name, schema in expected_gold.items():
        files = list((gold_dir / name).rglob("*.parquet"))
        assert files, f"Missing Gold Parquet files for {name}"
        df = gold_repo.scan(name, expected_arrow_schema=schema).collect()
        assert df.schema == arrow_schema_to_polars(schema), f"Schema mismatch for {name}"
        frames[name] = df

    for dim_name, pk_col in GOLD_DIMENSION_PKS.items():
        assert has_unique_primary_key(frames[dim_name], pk_col), f"Duplicate PK in {dim_name}"

    fact_det = frames["fact_fire_detections"].lazy()
    fact_grid = frames["fact_grid_daily_fire_state"].lazy()
    fk_pairs = [
        (fact_det, "dim_date", "date_key", "date_key"),
        (fact_det, "dim_h3_cell", "h3_cell_sk", "h3_cell_sk"),
        (fact_det, "dim_sensor", "sensor_key", "sensor_key"),
        (fact_det, "dim_observation_mask", "obs_mask_key", "obs_mask_key"),
        (fact_det, "dim_weather", "weather_key", "weather_key"),
        (fact_det, "dim_vegetation_land", "veg_land_key", "veg_land_key"),
        (fact_det, "dim_fire_event", "fire_event_key", "fire_event_key"),
        (fact_grid, "dim_date", "date_key", "date_key"),
        (fact_grid, "dim_h3_cell", "h3_cell_sk", "h3_cell_sk"),
        (fact_grid, "dim_observation_mask", "dominant_obs_mask_key", "obs_mask_key"),
        (fact_grid, "dim_weather", "weather_key", "weather_key"),
        (fact_grid, "dim_vegetation_land", "veg_land_key", "veg_land_key"),
        (frames["dim_h3_cell"].lazy(), "dim_merra2_grid", "merra2_cell_key", "merra2_cell_key"),
        (frames["dim_weather"].lazy(), "dim_merra2_grid", "merra2_cell_key", "merra2_cell_key"),
        (frames["dim_weather"].lazy(), "dim_date", "date_key", "date_key"),
        (frames["dim_vegetation_land"].lazy(), "dim_h3_cell", "h3_cell_sk", "h3_cell_sk"),
    ]
    for src_lf, dim_name, fk_col, pk_col in fk_pairs:
        orphans = find_orphaned_foreign_keys(src_lf, frames[dim_name].lazy(), fk_col, pk_col)
        assert orphans.is_empty(), f"Orphan FK {fk_col} -> {dim_name}.{pk_col}: {orphans}"


@respx.mock
async def test_e2e_five_api_medallion_pipeline_via_container_and_gold_contracts(
    tmp_path: Path,
    repo_root: Path,
    synthetic_appeears_geotiffs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _write_e2e_configs(cfg_dir, repo_root=repo_root)
    data_dir = tmp_path / "lakehouse"
    monkeypatch.setenv("FIRMS_MAP_KEY", "test-firms-e2e-key")
    monkeypatch.setenv("EARTHDATA_TOKEN", "test-edl-token")
    monkeypatch.setenv("EARTHDATA_USERNAME", "edl-user")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "edl-pass")

    state: dict[str, Any] = {
        "sp_max_date": "2025-09-12",  # cutoff = 2025-09-10 (lag=2d)
        "sp_reconciled": False,
        "s3_auth_headers": [],
    }
    _install_five_api_mocks(
        tmp_path=tmp_path,
        synthetic_appeears_geotiffs=synthetic_appeears_geotiffs,
        state=state,
    )

    fast_sleep = _install_virtual_clock(monkeypatch)
    container = build_container(
        data_dir=data_dir,
        config_dir=cfg_dir,
        appeears_initial_poll_seconds=0.0,
        appeears_max_poll_seconds=0.0,
        sleep_fn=fast_sleep,
    )
    try:
        assert set(container.extractor_factory.supported_apis()) == set(SourceAPI)
        assert [s.shard_id for s in container.shards] == ["81817ffffffffff"]
        shard_id = container.shards[0].shard_id
        report = await container.pipeline_runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 8),
                end_date=date(2025, 9, 13),
                shard_ids=(shard_id,),
                run_id="e2e-run-1",
            ),
            today=date(2025, 9, 17),
        )
        assert report.succeeded
        assert report.bronze.total_rows_written > 0
        assert report.silver.total_rows_written > 0
        assert report.silver.total_quarantined_rows == 1
        assert report.gold.total_rows_written > 0
        assert all(hdr is None for hdr in state["s3_auth_headers"])

        # Verify all 5 Bronze and 4 Silver Parquet tables exist with exact Arrow contracts
        for ds_name, schema in (
            ("bronze_firms_hotspots", BRONZE_FIRMS_ARROW_SCHEMA),
            ("bronze_power_daily", BRONZE_POWER_ARROW_SCHEMA),
            ("bronze_ornl_modis_subsets", BRONZE_MASK_PIXELS_ARROW_SCHEMA),
            ("bronze_cmr_viirs_granules", BRONZE_MASK_PIXELS_ARROW_SCHEMA),
            ("bronze_appeears_rasters", BRONZE_APPEEARS_ARROW_SCHEMA),
        ):
            files = list((data_dir / "bronze" / ds_name).rglob("*.parquet"))
            assert files, f"Missing Bronze dataset {ds_name}"
            assert container.bronze_repo.scan(
                ds_name, expected_arrow_schema=schema
            ).collect().schema == arrow_schema_to_polars(schema)

        for ds_name, schema in (
            ("silver_firms_detections", SILVER_FIRMS_ARROW_SCHEMA),
            ("silver_observation_masks", SILVER_MASKS_ARROW_SCHEMA),
            ("silver_meteorology_daily", SILVER_WEATHER_ARROW_SCHEMA),
            ("silver_land_context", SILVER_LAND_ARROW_SCHEMA),
        ):
            files = list((data_dir / "silver" / ds_name).rglob("*.parquet"))
            assert files, f"Missing Silver dataset {ds_name}"
            assert container.silver_repo.scan(
                ds_name, expected_arrow_schema=schema
            ).collect().schema == arrow_schema_to_polars(schema)

        assert list((data_dir / "quarantine").rglob("*.parquet"))
        _assert_all_gold_contracts(data_dir / "gold")

        fact_det = container.gold_repo.scan(
            "fact_fire_detections",
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        ).collect()
        assert fact_det.height == 5
        assert fact_det.filter(pl.col("h3_index_res7").str.len_chars() == 15).height == 5
        assert fact_det.filter(pl.col("h3_index_res8").str.len_chars() == 15).height == 5
        assert fact_det.filter(pl.col("weather_key") != -1).height == 5
        assert fact_det.filter(pl.col("veg_land_key") != -1).height >= 2

        dim_event = container.gold_repo.scan(
            "dim_fire_event", expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
        ).collect()
        non_sentinel_events = dim_event.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)
        assert (
            non_sentinel_events.filter(
                pl.col("observed_by_modis") & pl.col("observed_by_viirs")
            ).height
            == 1
        )

        fact_grid = container.gold_repo.scan(
            "fact_grid_daily_fire_state",
            expected_arrow_schema=GOLD_FACT_GRID_DAILY_ARROW_SCHEMA,
        ).collect()
        statuses = set(fact_grid.get_column("observation_status_code").to_list())
        assert "OBSERVED_FIRE" in statuses
        assert "OBSERVED_NO_FIRE" in statuses

        # Re-run skips finalized SP/static units while idempotently refreshing NRT/REANALYSIS
        report2 = await container.pipeline_runner.run(
            RunPipelineRequest(
                start_date=date(2025, 9, 8),
                end_date=date(2025, 9, 13),
                shard_ids=(shard_id,),
                run_id="e2e-run-2",
            ),
            today=date(2025, 9, 17),
        )
        assert report2.succeeded
        assert report2.bronze.units_skipped == 4
        assert report2.bronze.units_succeeded == report.bronze.units_succeeded - 4
        assert report2.silver.total_rows_written == report.silver.total_rows_written
        assert report2.gold.total_rows_written == report.gold.total_rows_written
        fact_det_rerun = container.gold_repo.scan(
            "fact_fire_detections",
            expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA,
        ).collect()
        assert fact_det_rerun.height == 5
    finally:
        await container.aclose()


@respx.mock
def test_e2e_cli_lifecycle_ingest_clean_harmonize_reconcile_sp_and_inspect_watermarks(
    tmp_path: Path,
    repo_root: Path,
    synthetic_appeears_geotiffs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _write_e2e_configs(cfg_dir, repo_root=repo_root)
    data_dir = tmp_path / "cli_lake"

    state: dict[str, Any] = {
        "sp_max_date": "2025-09-12",  # cutoff = 2025-09-10
        "sp_reconciled": False,
        "s3_auth_headers": [],
    }
    _install_five_api_mocks(
        tmp_path=tmp_path,
        synthetic_appeears_geotiffs=synthetic_appeears_geotiffs,
        state=state,
    )

    # 1. Offline inspect-watermarks + missing credentials rejection on ingest
    fast_sleep = _install_virtual_clock(monkeypatch)
    monkeypatch.setattr(
        cli_main,
        "build_container",
        lambda **kwargs: build_container(
            **kwargs,
            sleep_fn=fast_sleep,
            appeears_initial_poll_seconds=0.0,
            appeears_max_poll_seconds=0.0,
        ),
    )
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    res_inspect_empty = _RUNNER.invoke(
        app,
        [
            "inspect-watermarks",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_inspect_empty.exit_code == 0, res_inspect_empty.output

    res_no_creds = _RUNNER.invoke(
        app,
        [
            "ingest",
            "--start-date",
            "2025-09-08",
            "--end-date",
            "2025-09-13",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_no_creds.exit_code == 1

    # 2. Online ingest with credentials
    monkeypatch.setenv("FIRMS_MAP_KEY", "test-cli-key")
    monkeypatch.setenv("EARTHDATA_TOKEN", "test-edl-tok")
    monkeypatch.setenv("EARTHDATA_USERNAME", "edl-user")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "edl-pass")
    res_ingest = _RUNNER.invoke(
        app,
        [
            "ingest",
            "--start-date",
            "2025-09-08",
            "--end-date",
            "2025-09-13",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_ingest.exit_code == 0, res_ingest.output

    # 3. Offline clean & harmonize WITHOUT FIRMS_MAP_KEY in env
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    res_clean = _RUNNER.invoke(
        app,
        [
            "clean",
            "--start-date",
            "2025-09-08",
            "--end-date",
            "2025-09-13",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_clean.exit_code == 0, res_clean.output

    res_harm = _RUNNER.invoke(
        app,
        [
            "harmonize",
            "--start-date",
            "2025-09-08",
            "--end-date",
            "2025-09-13",
            "--shard",
            "81817ffffffffff",
            "--spatial-strategy",
            "st_dbscan",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_harm.exit_code == 0, res_harm.output
    _assert_all_gold_contracts(data_dir / "gold")

    res_wm = _RUNNER.invoke(
        app,
        [
            "inspect-watermarks",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_wm.exit_code == 0
    assert "2025-09-10" in res_wm.output
    assert "2025-09-13" in res_wm.output

    cli_gold_repo = AtomicPartitionedParquetRepository(data_dir / "gold")
    # Verify NRT-only cluster on 2025-09-12 before SP backfill
    events_before = cli_gold_repo.scan(
        "dim_fire_event", expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
    ).collect()
    non_sentinel_before = events_before.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)
    assert non_sentinel_before.height == 2
    nrt_ghost_keys = (
        non_sentinel_before.filter(pl.col("observed_by_modis") & ~pl.col("observed_by_viirs"))
        .get_column("fire_event_key")
        .to_list()
    )
    assert len(nrt_ghost_keys) == 1

    # 4. SP availability advances 2025-09-12 -> 2025-09-14 (cutoff -> 2025-09-12)
    state["sp_max_date"] = "2025-09-14"
    state["sp_reconciled"] = True
    monkeypatch.setenv("FIRMS_MAP_KEY", "test-cli-key")
    res_reconcile = _RUNNER.invoke(
        app,
        [
            "reconcile-sp",
            "--shard",
            "81817ffffffffff",
            "--lookback-days",
            "10",
            "--as-of-date",
            "2025-09-17",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_reconcile.exit_code == 0, res_reconcile.output
    _assert_all_gold_contracts(data_dir / "gold")

    fact_after = cli_gold_repo.scan(
        "fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA
    ).collect()
    # 2025-09-08 (2 SP), 2025-09-12 NRT dropped (1 VIIRS SP added), 2025-09-13 (1 NRT)
    assert fact_after.height == 4
    sep12 = fact_after.filter(pl.col("date_key") == 20250912)
    assert sep12.height == 1
    assert sep12.get_column("is_provisional").to_list() == [False]
    # NRT-only MODIS ghost event on 2025-09-12 was retired; VIIRS SP+NRT event formed
    events_after = cli_gold_repo.scan(
        "dim_fire_event", expected_arrow_schema=GOLD_DIM_FIRE_EVENT_ARROW_SCHEMA
    ).collect()
    non_sentinel_after = events_after.filter(pl.col("fire_event_key") != SENTINEL_STR_KEY)
    assert non_sentinel_after.height == 2
    assert not non_sentinel_after.filter(pl.col("fire_event_key").is_in(nrt_ghost_keys)).height
    assert (
        non_sentinel_after.filter(~pl.col("observed_by_modis") & pl.col("observed_by_viirs")).height
        == 1
    )

    res_wm_after = _RUNNER.invoke(
        app,
        [
            "inspect-watermarks",
            "--shard",
            "81817ffffffffff",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_wm_after.exit_code == 0
    assert "2025-09-12" in res_wm_after.output

    # 5. run-all with h3_grid unclustered strategy in isolated directory + invalid date exit code
    run_all_dir = tmp_path / "run_all_lake"
    res_run_all = _RUNNER.invoke(
        app,
        [
            "run-all",
            "--start-date",
            "2025-09-08",
            "--end-date",
            "2025-09-10",
            "--shard",
            "81817ffffffffff",
            "--spatial-strategy",
            "h3_grid",
            "--data-dir",
            str(run_all_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_run_all.exit_code == 0, res_run_all.output
    _assert_all_gold_contracts(run_all_dir / "gold")
    fact_unclustered = (
        AtomicPartitionedParquetRepository(run_all_dir / "gold")
        .scan("fact_fire_detections", expected_arrow_schema=GOLD_FACT_FIRE_DETECTIONS_ARROW_SCHEMA)
        .collect()
    )
    assert set(fact_unclustered.get_column("fire_event_key").to_list()) == {SENTINEL_STR_KEY}

    res_bad_dates = _RUNNER.invoke(
        app,
        [
            "clean",
            "--start-date",
            "2025-09-15",
            "--end-date",
            "2025-09-10",
            "--data-dir",
            str(run_all_dir),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_bad_dates.exit_code != 0


async def test_container_loads_real_repo_configs_and_closes_cleanly(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    container = build_container(
        data_dir=tmp_path / "real_cfg_lake",
        config_dir=repo_root / "configs",
        require_credentials=False,
    )
    try:
        assert len(container.shards) == 9
        assert all(s.shard_resolution == 1 for s in container.shards)
        assert len(container.sensors) == 5
        assert container.has_firms_credentials is False
        assert SourceAPI.POWER in container.extractor_factory.supported_apis()
        assert SourceAPI.FIRMS not in container.extractor_factory.supported_apis()
        power_ext = container.extractor_factory.create(SourceAPI.POWER)
        assert getattr(power_ext, "_merra2_lag_days", None) == (
            container.harmonization.merra2_reanalysis_lag_days
        )
    finally:
        await container.aclose()


def test_cli_wraps_invalid_env_configuration_cleanly(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _write_e2e_configs(cfg_dir, repo_root=repo_root)
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    monkeypatch.setenv("PYROSYNC_MAX_HTTP_CONCURRENCY", "999")
    res_bad_env = _RUNNER.invoke(
        app,
        [
            "inspect-watermarks",
            "--data-dir",
            str(tmp_path / "bad_env_lake"),
            "--config-dir",
            str(cfg_dir),
        ],
    )
    assert res_bad_env.exit_code == 1
    assert "Invalid PyroSync runtime settings" in res_bad_env.output


async def test_container_configuration_validation_and_isolated_aclose(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    _write_e2e_configs(cfg_dir, repo_root=repo_root)

    # 1. Invalid runtime env alongside missing FIRMS_MAP_KEY wraps into ConfigurationError cleanly
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    monkeypatch.setenv("PYROSYNC_MAX_HTTP_CONCURRENCY", "999")
    with pytest.raises(ConfigurationError, match="Invalid PyroSync runtime settings"):
        build_container(
            data_dir=tmp_path / "bad_env_lake",
            config_dir=cfg_dir,
            require_credentials=False,
        )
    monkeypatch.delenv("PYROSYNC_MAX_HTTP_CONCURRENCY", raising=False)

    # 2. Invalid strategy fails pre-HTTP-client allocation
    client_inits = 0
    orig_async_client = httpx.AsyncClient

    def _counting_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        nonlocal client_inits
        client_inits += 1
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _counting_client)
    with pytest.raises(ConfigurationError, match="Unsupported spatial_strategy"):
        build_container(
            data_dir=tmp_path / "bad_strat_lake",
            config_dir=cfg_dir,
            spatial_strategy="invalid_mode",  # type: ignore[arg-type]
            require_credentials=False,
        )
    assert client_inits == 0
    monkeypatch.setattr(httpx, "AsyncClient", orig_async_client)

    # 3. AsyncExitStack isolates resource cleanup in PyroSyncContainer.aclose()
    container = build_container(
        data_dir=tmp_path / "exit_stack_lake",
        config_dir=cfg_dir,
        require_credentials=False,
    )
    closed_calls: list[str] = []
    orig_c0_close = container._owned_http_clients[0].aclose
    orig_c1_close = container._owned_http_clients[1].aclose
    orig_disp_close = container.dispatcher.close

    async def _c0_close() -> None:
        closed_calls.append("c0")
        await orig_c0_close()

    async def _c1_close_fail() -> None:
        closed_calls.append("c1")
        await orig_c1_close()
        raise RuntimeError("boom-c1")

    def _disp_close() -> None:
        closed_calls.append("dispatcher")
        orig_disp_close()

    monkeypatch.setattr(container._owned_http_clients[0], "aclose", _c0_close)
    monkeypatch.setattr(container._owned_http_clients[1], "aclose", _c1_close_fail)
    monkeypatch.setattr(container.dispatcher, "close", _disp_close)

    with pytest.raises(RuntimeError, match="boom-c1"):
        await container.aclose()
    assert set(closed_calls) == {"c0", "c1", "dispatcher"}
