"""TDD unit tests for Commit 10: NASA POWER S3 Zarr & GES DISC MERRA-2 weather extractors."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h3
import httpx
import netCDF4
import numpy as np
import polars as pl
import pytest
import respx

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_POWER_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import GlobalWorkUnit
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import DateWindow, IngestionAudit
from pyrosync.infrastructure.extractors.gesdisc_merra2_extractor import GesdiscMerra2Extractor
from pyrosync.infrastructure.extractors.power_s3_zarr_extractor import (
    DEFAULT_POWER_ZARR_LST_URL,
    DEFAULT_POWER_ZARR_UTC_URL,
    PowerS3ZarrExtractor,
    _open_power_zarr_store,
)
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter
from pyrosync.infrastructure.persistence.blob_raw_store import RawBlobStore
from pyrosync.infrastructure.transformers.silver_weather_transformer import (
    SilverWeatherTransformer,
    merra2_cell_key_expr,
)


async def _instant_sleep(_: float) -> None:
    return None


class _MockDataArray:
    """Minimal NumPy-backed DataArray stub supporting sel/transpose/values/attrs."""

    def __init__(
        self,
        data: np.ndarray[Any, Any],
        dims: tuple[str, ...],
        coords: dict[str, np.ndarray[Any, Any]],
        attrs: dict[str, Any] | None = None,
    ) -> None:
        self._data = data
        self.dims = dims
        self._coords = coords
        self.attrs = attrs or {}

    @property
    def values(self) -> np.ndarray[Any, Any]:
        return self._data

    def transpose(self, *target_dims: str) -> _MockDataArray:
        order = [self.dims.index(d) for d in target_dims]
        return _MockDataArray(
            np.transpose(self._data, axes=order),
            target_dims,
            {d: self._coords[d] for d in target_dims if d in self._coords},
            self.attrs,
        )


class _MockZarrDataset:
    """Minimal xarray-like Dataset stub without importing xarray/pandas."""

    def __init__(
        self,
        times: np.ndarray[Any, Any],
        lats: np.ndarray[Any, Any],
        lons: np.ndarray[Any, Any],
        arrays: Mapping[str, np.ndarray[Any, Any]],
    ) -> None:
        self.coords: dict[str, np.ndarray[Any, Any]] = {
            "time": times,
            "lat": lats,
            "lon": lons,
        }
        self._vars: dict[str, _MockDataArray] = {
            name: _MockDataArray(arr, ("time", "lat", "lon"), self.coords)
            for name, arr in arrays.items()
        }
        self.data_vars = self._vars

    def __getitem__(self, key: str) -> _MockDataArray | np.ndarray[Any, Any]:
        if key in self._vars:
            return self._vars[key]
        return self.coords[key]

    def __contains__(self, key: object) -> bool:
        return key in self._vars or key in self.coords

    def sel(self, time: slice | None = None) -> _MockZarrDataset:
        if time is None:
            return self
        dates = np.asarray(self.coords["time"]).astype("datetime64[D]")
        start_d = np.datetime64(str(time.start)[:10], "D")
        stop_d = np.datetime64(str(time.stop)[:10], "D")
        mask = (dates >= start_d) & (dates <= stop_d)
        sliced_vars = {k: v.values[mask] for k, v in self._vars.items()}
        return _MockZarrDataset(
            self.coords["time"][mask],
            self.coords["lat"],
            self.coords["lon"],
            sliced_vars,
        )

    def close(self) -> None:
        return None


def _write_merra2_slv_nc4(path: Path, obs_date: date, lats: list[float], lons: list[float]) -> Path:
    n_h, n_lat, n_lon = 24, len(lats), len(lons)
    with netCDF4.Dataset(str(path), "w") as nc:
        nc.createDimension("time", n_h)
        nc.createDimension("lat", n_lat)
        nc.createDimension("lon", n_lon)
        t_var = nc.createVariable("time", "i4", ("time",))
        t_var.units = f"minutes since {obs_date.isoformat()} 00:30:00"
        t_var[:] = np.arange(n_h) * 60
        lat_var = nc.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.asarray(lats, dtype=np.float64)
        lon_var = nc.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.asarray(lons, dtype=np.float64)

        t2m = nc.createVariable("T2M", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        t2m.units = "K"
        t2m[:] = np.full((n_h, n_lat, n_lon), 298.15, dtype=np.float32)  # 25.0 C

        qv2m = nc.createVariable("QV2M", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        qv2m.units = "kg kg-1"
        qv2m[:] = np.full((n_h, n_lat, n_lon), 0.012, dtype=np.float32)

        ps = nc.createVariable("PS", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        ps.units = "Pa"
        ps[:] = np.full((n_h, n_lat, n_lon), 101325.0, dtype=np.float32)

        u10m = nc.createVariable("U10M", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        u10m.units = "m s-1"
        u10m[:] = np.full((n_h, n_lat, n_lon), 3.0, dtype=np.float32)

        v10m = nc.createVariable("V10M", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        v10m.units = "m s-1"
        v10m[:] = np.full((n_h, n_lat, n_lon), 4.0, dtype=np.float32)
    return path


def _write_merra2_lnd_nc4(path: Path, obs_date: date, lats: list[float], lons: list[float]) -> Path:
    n_h, n_lat, n_lon = 24, len(lats), len(lons)
    with netCDF4.Dataset(str(path), "w") as nc:
        nc.createDimension("time", n_h)
        nc.createDimension("lat", n_lat)
        nc.createDimension("lon", n_lon)
        t_var = nc.createVariable("time", "i4", ("time",))
        t_var.units = f"minutes since {obs_date.isoformat()} 00:30:00"
        t_var[:] = np.arange(n_h) * 60
        lat_var = nc.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.asarray(lats, dtype=np.float64)
        lon_var = nc.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.asarray(lons, dtype=np.float64)

        precip = nc.createVariable("PRECTOT", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        precip.units = "kg m-2 s-1"
        precip[:] = np.full((n_h, n_lat, n_lon), 1.0e-4, dtype=np.float32)  # 8.64 mm/day

        gwettop = nc.createVariable("GWETTOP", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        gwettop_arr = np.full((n_h, n_lat, n_lon), 0.45, dtype=np.float32)
        gwettop_arr[:, 0, 0] = 1.0e15  # MERRA-2 ocean/ice fill on first cell
        gwettop[:] = gwettop_arr

        gwetroot = nc.createVariable("GWETROOT", "f4", ("time", "lat", "lon"), fill_value=1.0e15)
        gwetroot[:] = np.full((n_h, n_lat, n_lon), 0.60, dtype=np.float32)
    return path


@pytest.mark.asyncio
async def test_power_s3_zarr_guard_lag_drop_lon_wrap_and_zarr_v3_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing optional xarray/zarr/s3fs raises ConfigurationError cleanly on extract
    monkeypatch.setitem(sys.modules, "xarray", None)
    monkeypatch.setitem(sys.modules, "s3fs", None)
    guard_extractor = PowerS3ZarrExtractor()
    unit = GlobalWorkUnit(
        unit_id="power-global-1",
        source_api=SourceAPI.POWER,
        product="POWER_MERRA2_DAILY",
        tier=ProcessingTier.SP,
        window=DateWindow(date(2025, 9, 1), date(2025, 9, 3)),
        tile_id=None,
        target_shards=(),
    )
    with pytest.raises(ConfigurationError, match="planetary"):
        await guard_extractor.extract_global_batch(unit, run_id="run-guard")

    # 2. Verify Zarr v2 -> v3 consolidated=False fallback with tiny stub modules
    calls: list[bool] = []

    def _fake_open_zarr(target: Any, *, consolidated: bool = True, **_: Any) -> str:
        calls.append(consolidated)
        if consolidated:
            raise ValueError("Missing consolidated .zmetadata in Zarr v3 store")
        return "opened-v3-store"

    fake_s3fs = SimpleNamespace(
        S3FileSystem=lambda anon=True: SimpleNamespace(get_mapper=lambda url: url)
    )
    fake_xr = SimpleNamespace(open_zarr=_fake_open_zarr)
    opened = _open_power_zarr_store(
        DEFAULT_POWER_ZARR_UTC_URL,
        xarray_mod=fake_xr,
        s3fs_mod=fake_s3fs,
    )
    assert opened == "opened-v3-store"
    assert calls == [True, False]

    # 3. Synthetic 3-day Zarr cube: day 3 is all-NaN trailing lag, +180.0 and >180 lons included
    times = np.array(["2025-09-01", "2025-09-02", "2025-09-03"], dtype="datetime64[D]")
    lats = np.array([-10.0, 0.0, 60.0], dtype=np.float64)
    lons = np.array([-180.0, -45.0, 180.0, 359.375], dtype=np.float64)
    shape = (len(times), len(lats), len(lons))

    t2m = np.full(shape, 26.5, dtype=np.float32)
    rh2m = np.full(shape, 55.0, dtype=np.float32)
    ws10m = np.full(shape, 3.2, dtype=np.float32)
    wd10m = np.full(shape, 180.0, dtype=np.float32)
    precip = np.full(shape, 1.5, dtype=np.float32)
    gwettop = np.full(shape, 0.40, dtype=np.float32)
    gwetroot = np.full(shape, 0.55, dtype=np.float32)

    # Inject NASA POWER -999.0 sentinel on day 1 one cell, and make day 3 100% trailing NaN lag
    t2m[0, 0, 1] = -999.0
    for arr in (t2m, rh2m, ws10m, wd10m, precip, gwettop, gwetroot):
        arr[2, :, :] = np.nan

    mock_ds = _MockZarrDataset(
        times,
        lats,
        lons,
        {
            "T2M": t2m,
            "RH2M": rh2m,
            "WS10M": ws10m,
            "WD10M": wd10m,
            "PRECTOTCORR": precip,
            "GWETTOP": gwettop,
            "GWETROOT": gwetroot,
        },
    )
    extractor = PowerS3ZarrExtractor(
        zarr_url=DEFAULT_POWER_ZARR_LST_URL,
        dataset_opener=lambda url: mock_ds,
    )
    bronze_lf, audit = await extractor.extract_global_batch(unit, run_id="run-zarr")
    bronze_df = bronze_lf.collect()

    assert bronze_df.schema == arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
    assert isinstance(audit, IngestionAudit)
    # Trailing all-NaN lag day (20250903) MUST be dropped; only 20250901 and 20250902 kept
    assert sorted(bronze_df["obs_date_yyyymmdd"].unique().to_list()) == ["20250901", "20250902"]
    assert bronze_df.height == 2 * len(lats) * len(lons)

    # +180.0 -> -180.0 and 359.375 -> -0.625 wrap must hold (never >= 180.0)
    unique_lons = sorted(bronze_df["merra2_lon"].unique().to_list())
    assert all(-180.0 <= lon_v < 180.0 for lon_v in unique_lons)
    assert -180.0 in unique_lons
    assert pytest.approx(-0.625, abs=1e-4) in unique_lons

    # Vectorized shard_id must match true Res-1 parent of every snapped centroid
    lat_lons = bronze_df.select(["merra2_lat", "merra2_lon", "shard_id"]).unique()
    for row in lat_lons.iter_rows(named=True):
        expected_shard = str(h3.latlng_to_cell(row["merra2_lat"], row["merra2_lon"], 1))
        assert row["shard_id"] == expected_shard

    # Sentinel -999.0 normalized to null
    sentinel_rows = bronze_df.filter(
        (pl.col("obs_date_yyyymmdd") == "20250901")
        & (pl.col("merra2_lat") == -10.0)
        & (pl.col("merra2_lon") == -45.0)
    )
    assert sentinel_rows["t2m_raw"].to_list() == [None]

    # Target-shards filter works identically
    one_shard = str(h3.latlng_to_cell(-10.0, -45.0, 1))
    filtered_unit = GlobalWorkUnit(
        unit_id="power-global-filtered",
        source_api=SourceAPI.POWER,
        product="POWER_MERRA2_DAILY",
        tier=ProcessingTier.SP,
        window=DateWindow(date(2025, 9, 1), date(2025, 9, 2)),
        tile_id=None,
        target_shards=(one_shard,),
    )
    f_df = (await extractor.extract_global_batch(filtered_unit, run_id="run-f"))[0].collect()
    assert set(f_df["shard_id"].unique().to_list()) == {one_shard}

    # Silver transformation succeeds cleanly with canonical merra2_cell_key_sk
    silver_lf, q_lf = SilverWeatherTransformer().transform(bronze_lf, "run-zarr")
    silver_df = silver_lf.collect()
    assert silver_df.schema == arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
    assert q_lf.collect().is_empty()
    expected_keys = silver_df.select(
        merra2_cell_key_expr("merra2_lat", "merra2_lon").alias("expected_sk")
    )["expected_sk"].to_list()
    assert silver_df["merra2_cell_key"].to_list() == expected_keys


@pytest.mark.asyncio
async def test_gesdisc_merra2_hourly_nc4_fallback_to_daily_bronze_and_silver(
    tmp_path: Path,
) -> None:
    obs_day = date(2025, 9, 2)
    lats = [-10.0, -8.5]
    lons = [-45.0, 180.0]
    slv_nc = _write_merra2_slv_nc4(
        tmp_path / "MERRA2_400.tavg1_2d_slv_Nx.20250902.nc4", obs_day, lats, lons
    )
    lnd_nc = _write_merra2_lnd_nc4(
        tmp_path / "MERRA2_400.tavg1_2d_lnd_Nx.20250902.nc4", obs_day, lats, lons
    )
    slv_bytes = slv_nc.read_bytes()
    lnd_bytes = lnd_nc.read_bytes()

    cmr_base = "https://cmr.test"
    slv_url = "https://gesdisc.test/data/MERRA2/M2T1NXSLV.5.12.4/2025/09/slv.nc4"
    lnd_url = "https://gesdisc.test/data/MERRA2/M2T1NXLND.5.12.4/2025/09/lnd.nc4"

    with ExitStack() as stack:
        router = stack.enter_context(respx.mock(assert_all_called=False))

        def _cmr_dispatch(request: httpx.Request) -> httpx.Response:
            short = request.url.params.get("short_name", "")
            if short == "M2T1NXSLV":
                return httpx.Response(
                    200,
                    json={
                        "feed": {
                            "entry": [
                                {
                                    "id": "G-SLV-20250902",
                                    "time_start": "2025-09-02T00:00:00.000Z",
                                    "time_end": "2025-09-02T23:59:59.000Z",
                                    "links": [
                                        {
                                            "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                            "href": slv_url,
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
                                "id": "G-LND-20250902",
                                "time_start": "2025-09-02T00:00:00.000Z",
                                "time_end": "2025-09-02T23:59:59.000Z",
                                "links": [
                                    {
                                        "rel": "http://esipfed.org/ns/fedsearch/1.1/data#",
                                        "href": lnd_url,
                                    }
                                ],
                            }
                        ]
                    }
                },
            )

        router.get(f"{cmr_base}/search/granules.json").mock(side_effect=_cmr_dispatch)
        router.get(slv_url).mock(return_value=httpx.Response(200, content=slv_bytes))
        router.get(lnd_url).mock(return_value=httpx.Response(200, content=lnd_bytes))

        limiter = TokenBucketRateLimiter(
            capacity=20.0, refill_rate_per_sec=100.0, sleep_fn=_instant_sleep
        )
        blob_store = RawBlobStore(tmp_path / "raw_blobs")
        async with (
            httpx.AsyncClient() as raw_client,
            ResilientHttpClient(
                raw_client, rate_limiter=limiter, min_wait_seconds=0.01, sleep_fn=_instant_sleep
            ) as http_client,
        ):
            extractor = GesdiscMerra2Extractor(
                http_client=http_client,
                raw_blob_store=blob_store,
                cmr_base_url=cmr_base,
            )
            unit = GlobalWorkUnit(
                unit_id="merra2-global-20250902",
                source_api=SourceAPI.POWER,
                product="M2T1NXSLV",
                tier=ProcessingTier.SP,
                window=DateWindow(obs_day, obs_day),
                tile_id=None,
                target_shards=(),
            )
            bronze_lf, audit = await extractor.extract_global_batch(unit, run_id="run-gesdisc")

    bronze_df = bronze_lf.collect()
    assert bronze_df.schema == arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
    assert bronze_df.height == 4
    assert isinstance(audit, IngestionAudit)
    # T2M 298.15 K -> 25.0 C; WS10M hypot(3, 4) -> 5.0; PRECTOT 1e-4 kg/m2/s -> 8.64 mm/day
    assert bronze_df["t2m_raw"].to_list() == pytest.approx([25.0] * 4, abs=1e-2)
    assert bronze_df["ws10m_raw"].to_list() == pytest.approx([5.0] * 4, abs=1e-3)
    assert bronze_df["prectotcorr_raw"].to_list() == pytest.approx([8.64] * 4, abs=1e-2)
    # Ocean/ice 1e15 fill in GWETTOP on first cell becomes None while remaining cells stay 0.45
    assert bronze_df["gwettop_raw"].null_count() == 1
    assert set(bronze_df["merra2_lon"].to_list()) == {-180.0, -45.0}
    # Expected wind dir from u=3, v=4: atan2(-3, -4) deg mod 360 ~= 216.87 deg
    expected_wd = (math.degrees(math.atan2(-3.0, -4.0)) + 360.0) % 360.0
    assert bronze_df["wd10m_raw"].to_list() == pytest.approx([expected_wd] * 4, abs=0.1)

    silver_lf, q_lf = SilverWeatherTransformer().transform(bronze_lf, "run-gesdisc")
    silver_df = silver_lf.collect()
    assert silver_df.schema == arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
    assert q_lf.collect().is_empty()
