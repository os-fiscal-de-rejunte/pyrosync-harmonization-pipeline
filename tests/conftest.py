"""Shared Pytest fixtures for PyroSync domain and lakehouse unit/contract tests."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from pyrosync.domain.models.entities import RegionSpec
from pyrosync.domain.models.value_objects import BoundingBox
from pyrosync.infrastructure.decoders.sinusoidal_proj import R_EARTH_M


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "DATABASE_URL",
        "PYROSYNC_DATABASE_URL",
        "FIRMS_MAP_KEY",
        "EARTHDATA_TOKEN",
        "EARTHDATA_USERNAME",
        "EARTHDATA_PASSWORD",
        "BANCO",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def repo_root() -> Path:
    """Returns the repository root directory."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def lakehouse_dirs(tmp_path: Path) -> dict[str, Path]:
    """Creates an isolated temporary Medallion lakehouse directory layout."""
    dirs = {
        "raw_blobs": tmp_path / "raw_blobs",
        "bronze": tmp_path / "bronze",
        "silver": tmp_path / "silver",
        "gold": tmp_path / "gold",
        "quarantine": tmp_path / "quarantine",
        "checkpoints": tmp_path / "checkpoints",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


@pytest.fixture
def cerrado_region() -> RegionSpec:
    """Returns canonical Cerrado MATOPIBA RegionSpec matching configs/regions.yaml."""
    return RegionSpec(
        region_id="cerrado_matopiba",
        display_name="Cerrado MATOPIBA",
        bbox=BoundingBox(west=-48.5, south=-12.0, east=-42.5, north=-5.5),
        h3_resolution=7,
        sub_h3_resolution=8,
        timezone_iana="America/Sao_Paulo",
        fire_season_months=(7, 8, 9, 10),
        geojson_polygon={
            "type": "Polygon",
            "coordinates": [
                [
                    [-48.5, -12.0],
                    [-42.5, -12.0],
                    [-42.5, -5.5],
                    [-48.5, -5.5],
                    [-48.5, -12.0],
                ]
            ],
        },
    )


@pytest.fixture
def california_region() -> RegionSpec:
    """Returns canonical California Sierra RegionSpec without GeoJSON override."""
    return RegionSpec(
        region_id="california_sierra",
        display_name="California Sierra Nevada",
        bbox=BoundingBox(west=-122.0, south=36.0, east=-118.0, north=40.5),
        h3_resolution=7,
        sub_h3_resolution=8,
        timezone_iana="America/Los_Angeles",
        fire_season_months=(7, 8, 9, 10, 11),
        geojson_polygon=None,
    )


@pytest.fixture
def synthetic_vnp14a1_hdf5(tmp_path: Path) -> Path:
    """Creates a synthetic L3 VIIRS VNP14A1 Sinusoidal h13v09 HDF5 file overlapping Cerrado."""
    path = tmp_path / "VNP14A1.A2025245.h13v09.002.2025246120000.h5"
    fire_mask = np.full((24, 24), 5, dtype=np.uint8)
    fire_mask[16, 10] = 8  # Inside Cerrado (-48.5..-42.5, -12..-5.5)
    fire_mask[17, 11] = 9
    fire_mask[18, 12] = 4  # Cloud

    max_frp = np.full((24, 24), -999.0, dtype=np.float32)
    max_frp[16, 10] = 28.5
    max_frp[17, 11] = 54.0

    qa = np.full((24, 24), 0b10, dtype=np.uint32)
    qa[18, 12] = 0b10 | (1 << 20)

    with h5py.File(path, "w") as h5f:
        h5f.attrs["HorizontalTileNumber"] = 13
        h5f.attrs["VerticalTileNumber"] = 9
        h5f.attrs["RangeBeginningDate"] = b"2025-09-02"
        grp = h5f.create_group("HDFEOS/GRIDS/VNP_Grid_1km_Fire/Data Fields")
        grp.create_dataset("FireMask", data=fire_mask)
        frp_ds = grp.create_dataset("MaxFRP", data=max_frp)
        frp_ds.attrs["_FillValue"] = np.float32(-999.0)
        grp.create_dataset("QA", data=qa)
    return path


@pytest.fixture
def synthetic_vnp_swath_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Creates paired synthetic L2 375m VIIRS VNP14IMG + VNP03IMG swath HDF5/NC files."""
    fire_path = tmp_path / "VNP14IMG.A2025245.1630.002.nc"
    geo_path = tmp_path / "VNP03IMG.A2025245.1630.002.nc"

    lats = np.linspace(-8.9, -8.6, 6, dtype=np.float64)[:, None] * np.ones((6, 6))
    lons = np.linspace(-45.6, -45.3, 6, dtype=np.float64)[None, :] * np.ones((6, 6))
    lats[0, :] = -999.9  # Swath fill row
    lons[0, :] = -999.9
    lats[-1, :] = -28.0  # Outside Cerrado bbox
    lons[-1, :] = -60.0

    fire_mask = np.full((6, 6), 5, dtype=np.uint8)
    fire_mask[2, 2] = 8
    fire_mask[3, 3] = 4  # Cloud
    algo_qa = np.zeros((6, 6), dtype=np.uint32)
    algo_qa[2, 3] = 1 << 22  # Bow-tie flag
    fp_power = np.full((6, 6), -999.0, dtype=np.float32)
    fp_power[2, 2] = 16.25

    with h5py.File(fire_path, "w") as f_h5:
        f_h5.attrs["RangeBeginningDate"] = b"2025-09-02"
        f_h5.create_dataset("fire mask", data=fire_mask)
        f_h5.create_dataset("algorithm QA", data=algo_qa)
        pwr_ds = f_h5.create_dataset("FP_power", data=fp_power)
        pwr_ds.attrs["_FillValue"] = np.float32(-999.0)

    with h5py.File(geo_path, "w") as g_h5:
        geo_grp = g_h5.create_group("geolocation_data")
        lat_ds = geo_grp.create_dataset("latitude", data=lats)
        lat_ds.attrs["_FillValue"] = np.float64(-999.9)
        lon_ds = geo_grp.create_dataset("longitude", data=lons)
        lon_ds.attrs["_FillValue"] = np.float64(-999.9)

    return fire_path, geo_path


@pytest.fixture
def synthetic_appeears_geotiffs(tmp_path: Path) -> dict[str, Path]:
    """Creates synthetic MCD12Q1, MOD13Q1, and planar-sloped NASADEM GeoTIFFs inside Cerrado."""
    nrows, ncols = 20, 20
    res_deg = 0.01
    west, north = -45.60, -8.75
    transform = from_origin(west, north, res_deg, res_deg)

    mcd_path = tmp_path / "MCD12Q1.061_LC_Type1_doy2025001_aid0001.tif"
    lc_data = np.full((nrows, ncols), 9, dtype=np.uint8)
    lc_data[:, : ncols // 2] = 12
    lc_data[0, 0] = 255
    with rasterio.open(
        mcd_path,
        "w",
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
        nodata=255,
    ) as dst:
        dst.write(lc_data, 1)

    ndvi_path = tmp_path / "MOD13Q1.061__250m_16_days_NDVI_doy2025241_aid0001.tif"
    ndvi_data = np.full((nrows, ncols), 5000, dtype=np.int16)
    ndvi_data[0, 0] = -3000
    with rasterio.open(
        ndvi_path,
        "w",
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=-3000,
    ) as dst:
        dst.write(ndvi_data, 1)

    # Analytical South-facing 30 deg slope (higher in North row=0 -> downhill aspect=180 deg)
    nasadem_path = tmp_path / "NASADEM_HGT.001_NASADEM_HGT_doy2000042_aid0001.tif"
    dy_m = res_deg * (math.pi / 180.0) * R_EARTH_M
    row_indices = np.arange(nrows, dtype=np.float64)[:, None]
    dem_data = (10000.0 - row_indices * dy_m * math.tan(math.radians(30.0))).astype(np.float32)
    dem_data = np.broadcast_to(dem_data, (nrows, ncols)).copy()
    with rasterio.open(
        nasadem_path,
        "w",
        driver="GTiff",
        height=nrows,
        width=ncols,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=-32768.0,
    ) as dst:
        dst.write(dem_data, 1)

    return {"mcd12q1": mcd_path, "mod13q1": ndvi_path, "nasadem": nasadem_path}
