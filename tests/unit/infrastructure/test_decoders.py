"""Unit tests for Sinusoidal projection, POWER, ORNL, VIIRS HDF5, and AppEEARS GeoTIFF decoders."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import h3
import netCDF4
import numpy as np
import polars as pl
import pytest

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.enums import ProcessingTier, SourceAPI
from pyrosync.domain.models.value_objects import GeoSpan, IngestionAudit
from pyrosync.domain.policies.qa_bitmask import (
    vnp14a1_qa_has_adjacent_cloud_expr,
    vnp14img_qa_has_bowtie_expr,
)
from pyrosync.infrastructure.decoders.geotiff_appeears_decoder import GeoTiffAppeearsDecoder
from pyrosync.infrastructure.decoders.hdf5_viirs_decoder import Hdf5ViirsDecoder
from pyrosync.infrastructure.decoders.ornl_grid_decoder import OrnlGridDecoder
from pyrosync.infrastructure.decoders.power_json_decoder import decode_power_regional_geojson
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalTileResolver,
    sinusoidal_grid_latlon,
    sinusoidal_xy_to_latlon,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"


def _make_audit(
    source_api: SourceAPI,
    product: str,
    shard_id: str,
    tier: ProcessingTier = ProcessingTier.SP,
) -> IngestionAudit:
    return IngestionAudit(
        ingestion_id=f"test-{source_api.value.lower()}",
        ingested_at_utc=datetime(2025, 9, 15, 12, 0, tzinfo=UTC),
        source_api=source_api,
        source_endpoint="/test",
        source_product=product,
        processing_tier=tier,
        partition_key=f"shard_id={shard_id}/year=2025/month=9",
        payload_checksum_sha256="a" * 64,
        raw_blob_uri="file:///tmp/raw_blob",
    )


def test_sinusoidal_tile_resolver_curved_high_lat_and_roundtrip(
    cerrado_shard: SpatialShardSpec,
    california_shard: SpatialShardSpec,
) -> None:
    resolver = SinusoidalTileResolver(step_deg=0.05)
    assert resolver.resolve_sinusoidal_tiles(cerrado_shard) == ("h13v09", "h13v10")
    cal_tiles = resolver.resolve_sinusoidal_tiles(california_shard)
    assert cal_tiles == ("h08v04", "h08v05", "h09v04")

    # High-latitude rectangular bbox curves outward on northern corners in Sinusoidal projection
    boreal = SpatialShardSpec(
        shard_id="8112fffffffffff",
        shard_resolution=1,
        center_lat=58.5,
        center_lon=-110.0,
        span=GeoSpan(west=-120.0, south=55.0, east=-100.0, north=62.0),
        neighbor_shard_ids=(),
        intersecting_tile_ids=(),
        is_land_bearing=True,
        is_polar_ice=False,
    )
    boreal_tiles = resolver.resolve_sinusoidal_tiles(boreal)
    assert len(boreal_tiles) >= 4
    assert all(t.startswith("h") and "v0" in t for t in boreal_tiles)

    lat_2d, lon_2d, valid_2d = sinusoidal_grid_latlon(13, 9, nrows=12, ncols=12)
    assert np.all(valid_2d)
    assert np.all((lat_2d <= 0.0) & (lat_2d >= -10.5))

    # Corner outside Sinusoidal globe oval must be flagged invalid
    _, _, corner_valid = sinusoidal_xy_to_latlon(np.array([-20_000_000.0]), np.array([9_900_000.0]))
    assert not bool(corner_valid[0])


def test_power_json_decoder_nullifies_sentinels_and_drops_trailing_dates() -> None:
    payload = (FIXTURES_DIR / "power_regional.geojson").read_bytes()
    audit = _make_audit(
        SourceAPI.POWER, "MERRA2_AG", "81817ffffffffff", tier=ProcessingTier.REANALYSIS
    )
    lf = decode_power_regional_geojson(payload, audit)
    df = lf.sort("obs_date_yyyymmdd").collect()

    assert df.schema == arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)
    # 20250903 has all -999 sentinels and must be dropped automatically
    assert df["obs_date_yyyymmdd"].to_list() == ["20250901", "20250902"]
    assert df["rh2m_raw"][0] == pytest.approx(42.0)
    assert df["rh2m_raw"][1] is None  # -99.0 coerced to null
    assert df["source_api"].to_list() == ["POWER", "POWER"]


def test_ornl_grid_decoder_projects_sinusoidal_array_to_wgs84(
    cerrado_shard: SpatialShardSpec,
) -> None:
    decoder = OrnlGridDecoder()
    audit = _make_audit(SourceAPI.ORNL_MODIS, "MOD14A1", cerrado_shard.shard_id)
    lf = decoder.decode_payload(
        (FIXTURES_DIR / "ornl_subset.json").read_bytes(),
        cerrado_shard,
        "MOD14A1",
        audit,
    )
    df = lf.collect()

    assert df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    assert df.height == 32  # 4x4 grid x 2 composite dates inside Cerrado
    assert set(df["obs_date"].to_list()) == {date(2025, 9, 1), date(2025, 9, 9)}
    assert set(df["sensor_code"].to_list()) == {"MODIS_TERRA"}
    fire_rows = df.filter(pl.col("fire_mask_code") >= 7)
    assert fire_rows.height == 3
    assert sorted(fire_rows["max_frp_raw"].drop_nulls().to_list()) == pytest.approx([24.5, 48.2])


def test_hdf5_viirs_decoder_l3_and_l2_swath_pair(
    cerrado_shard: SpatialShardSpec,
    synthetic_vnp14a1_hdf5: Path,
    synthetic_vnp_swath_pair: tuple[Path, Path],
) -> None:
    decoder = Hdf5ViirsDecoder()
    l3_audit = _make_audit(SourceAPI.CMR_LPDAAC, "VNP14A1.002", cerrado_shard.shard_id)
    l3_df = decoder.decode_file(
        synthetic_vnp14a1_hdf5, cerrado_shard, "VNP14A1.002", l3_audit
    ).collect()

    assert l3_df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    assert l3_df.height > 0
    assert set(l3_df["sensor_code"].to_list()) == {"VIIRS_SNPP"}
    assert set(l3_df["obs_date"].to_list()) == {date(2025, 9, 2)}
    fire_l3 = l3_df.filter(pl.col("fire_mask_code") >= 7).sort("max_frp_raw")
    assert fire_l3["max_frp_raw"].to_list() == [pytest.approx(28.5), pytest.approx(54.0)]
    non_fire = l3_df.filter(pl.col("fire_mask_code") < 7)
    assert non_fire["max_frp_raw"].null_count() == non_fire.height
    adj_clouds = l3_df.filter(vnp14a1_qa_has_adjacent_cloud_expr())
    assert adj_clouds.height == 1

    fire_nc, geo_nc = synthetic_vnp_swath_pair
    l2_audit = _make_audit(SourceAPI.CMR_LPDAAC, "VNP14IMG.002", cerrado_shard.shard_id)
    l2_df = decoder.decode_swath_pair(
        fire_nc, geo_nc, cerrado_shard, "VNP14IMG.002", l2_audit
    ).collect()

    assert l2_df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    # 6x6 grid minus 1 fill row (-999.9) minus 1 out-of-Cerrado row (-28.0) -> 4x6 = 24 pixels
    assert l2_df.height == 24
    assert l2_df.filter(pl.col("fire_mask_code") == 8)["max_frp_raw"].to_list() == [
        pytest.approx(16.25)
    ]
    assert l2_df.filter(vnp14img_qa_has_bowtie_expr()).height == 1


def test_geotiff_appeears_decoder_h3_zonal_and_horn_slope_aspect(
    cerrado_shard: SpatialShardSpec,
    synthetic_appeears_geotiffs: dict[str, Path],
) -> None:
    decoder = GeoTiffAppeearsDecoder()

    # 1. Categorical MCD12Q1 LC_Type1
    mcd_audit = _make_audit(
        SourceAPI.APPEEARS, "MCD12Q1.061", cerrado_shard.shard_id, tier=ProcessingTier.STATIC
    )
    mcd_df = decoder.decode_file(
        synthetic_appeears_geotiffs["mcd12q1"], cerrado_shard, "MCD12Q1.061", mcd_audit
    ).collect()
    assert mcd_df.schema == arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    assert mcd_df.height > 0
    assert mcd_df["obs_date"][0] == date(2025, 1, 1)
    assert mcd_df["lc_source_year"][0] == 2025
    assert set(mcd_df["value_raw"].to_list()).issubset({9.0, 12.0})
    assert all(h3.get_resolution(idx) == 6 for idx in mcd_df["h3_index"].to_list())
    assert mcd_df["slope_deg_raw"].null_count() == mcd_df.height

    # 2. Int16 MOD13Q1 NDVI scaled by 0.0001
    ndvi_audit = _make_audit(SourceAPI.APPEEARS, "MOD13Q1.061", cerrado_shard.shard_id)
    ndvi_df = decoder.decode_file(
        synthetic_appeears_geotiffs["mod13q1"], cerrado_shard, "MOD13Q1.061", ndvi_audit
    ).collect()
    assert ndvi_df["layer_name"][0] == "NDVI"
    assert ndvi_df["obs_date"][0] == date(2025, 8, 29)
    assert ndvi_df["value_raw"].to_list() == pytest.approx([0.5] * ndvi_df.height, abs=1e-4)

    # 3. Analytical 30-deg South-facing NASADEM Horn 3x3 slope & aspect
    dem_audit = _make_audit(
        SourceAPI.APPEEARS, "NASADEM_HGT.001", cerrado_shard.shard_id, tier=ProcessingTier.STATIC
    )
    dem_df = decoder.decode_file(
        synthetic_appeears_geotiffs["nasadem"], cerrado_shard, "NASADEM_HGT.001", dem_audit
    ).collect()
    assert dem_df["layer_name"][0] == "NASADEM_HGT"
    slopes = dem_df["slope_deg_raw"].drop_nulls().to_list()
    aspects = dem_df["aspect_deg_raw"].drop_nulls().to_list()
    assert len(slopes) > 0 and len(aspects) > 0
    assert slopes == pytest.approx([30.0] * len(slopes), abs=0.05)
    assert aspects == pytest.approx([180.0] * len(aspects), abs=0.1)


def test_hdf5_viirs_decoder_netcdf4_masked_uint_and_float_swath(
    tmp_path: Path,
    cerrado_shard: SpatialShardSpec,
) -> None:
    fire_nc = tmp_path / "VNP14IMG.A2025246.1630.002.nc"
    geo_nc = tmp_path / "VNP03IMG.A2025246.1630.002.nc"

    lats = np.broadcast_to(np.linspace(-8.9, -8.6, 4, dtype=np.float32)[:, None], (4, 5)).copy()
    lons = np.broadcast_to(np.linspace(-45.6, -45.3, 5, dtype=np.float32)[None, :], (4, 5)).copy()
    lats[0, :] = -999.9
    lons[0, :] = -999.9

    fire_mask = np.full((4, 5), 5, dtype=np.uint8)
    fire_mask[1, 1] = 255  # Masked uint8 _FillValue
    fire_mask[2, 2] = 8

    algo_qa = np.zeros((4, 5), dtype=np.uint32)
    algo_qa[1, 2] = 0xFFFFFFFF  # Masked uint32 _FillValue
    algo_qa[2, 3] = 1 << 22  # Bow-tie flag

    fp_power = np.full((4, 5), -999.0, dtype=np.float32)
    fp_power[2, 2] = 31.5

    with netCDF4.Dataset(str(fire_nc), "w", format="NETCDF4") as f_nc:
        f_nc.RangeBeginningDate = "2025-09-03"
        f_nc.createDimension("y", 4)
        f_nc.createDimension("x", 5)
        fm_var = f_nc.createVariable("fire mask", "u1", ("y", "x"), fill_value=np.uint8(255))
        fm_var[:] = fire_mask
        qa_var = f_nc.createVariable(
            "algorithm QA", "u4", ("y", "x"), fill_value=np.uint32(0xFFFFFFFF)
        )
        qa_var[:] = algo_qa
        frp_var = f_nc.createVariable("FP_power", "f4", ("y", "x"), fill_value=np.float32(-999.0))
        frp_var[:] = fp_power

    with netCDF4.Dataset(str(geo_nc), "w", format="NETCDF4") as g_nc:
        g_nc.createDimension("y", 4)
        g_nc.createDimension("x", 5)
        geo_grp = g_nc.createGroup("geolocation_data")
        lat_var = geo_grp.createVariable(
            "latitude", "f4", ("y", "x"), fill_value=np.float32(-999.9)
        )
        lat_var[:] = lats
        lon_var = geo_grp.createVariable(
            "longitude", "f4", ("y", "x"), fill_value=np.float32(-999.9)
        )
        lon_var[:] = lons

    audit = _make_audit(SourceAPI.CMR_LPDAAC, "VNP14IMG.002", cerrado_shard.shard_id)
    df = (
        Hdf5ViirsDecoder()
        .decode_swath_pair(fire_nc, geo_nc, cerrado_shard, "VNP14IMG.002", audit)
        .collect()
    )

    assert df.schema == arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    # Row 0 (-999.9 masked float32) excluded -> 3x5 = 15 valid coordinates
    assert df.height == 15
    assert df["obs_date"][0] == date(2025, 9, 3)
    assert df["max_frp_raw"].drop_nulls().to_list() == [pytest.approx(31.5)]
    assert df.filter(pl.col("fire_mask_code") == 255).height == 1
    assert df.filter(pl.col("qa_raw") == 0xFFFFFFFF).height == 1
    assert df.filter((pl.col("qa_raw") != 0xFFFFFFFF) & vnp14img_qa_has_bowtie_expr()).height == 1
