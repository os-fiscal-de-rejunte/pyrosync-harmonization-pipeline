"""Unit tests for all 4 Silver LazyFrame transformers and quarantine routing."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import h3
import polars as pl
import pytest

from pyrosync.domain.contracts.arrow_schemas import (
    BRONZE_APPEEARS_ARROW_SCHEMA,
    BRONZE_FIRMS_ARROW_SCHEMA,
    BRONZE_MASK_PIXELS_ARROW_SCHEMA,
    BRONZE_POWER_ARROW_SCHEMA,
    SILVER_FIRMS_ARROW_SCHEMA,
    SILVER_LAND_ARROW_SCHEMA,
    SILVER_MASKS_ARROW_SCHEMA,
    SILVER_WEATHER_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import SchemaDriftError
from pyrosync.infrastructure.transformers import (
    SilverFirmsTransformer,
    SilverLandTransformer,
    SilverMasksTransformer,
    SilverWeatherTransformer,
    merra2_cell_key_expr,
)

_TS1 = datetime(2025, 9, 12, 10, 0, tzinfo=UTC)
_TS2 = datetime(2025, 9, 12, 12, 0, tzinfo=UTC)
_SHA = "a" * 64


def _forbid_collect(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("Silver transformer must stay lazy during transform()")


def test_silver_firms_transformer_14_vs_15_col_h3_and_lazy_quarantine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pl.LazyFrame, "collect", _forbid_collect)

    rows = [
        # 14-col NRT VIIRS Suomi-NPP valid
        {
            "shard_id": "81817ffffffffff",
            "year": 2025,
            "month": 9,
            "latitude": -8.7512,
            "longitude": -45.5021,
            "bright_mir_raw_k": 341.2,
            "bright_tir_raw_k": 295.4,
            "scan": 0.41,
            "track": 0.39,
            "acq_date": "2025-09-12",
            "acq_time": "430",
            "satellite": "N",
            "instrument": "VIIRS",
            "confidence_raw": "h",
            "version": "2.0NRT",
            "frp": 19.8,
            "daynight": "N",
            "type_raw": None,
            "ingestion_id": "ing-nrt-1",
            "ingested_at_utc": _TS1,
            "source_api": "FIRMS",
            "source_endpoint": "/api/area",
            "source_product": "VIIRS_SNPP_NRT",
            "processing_tier": "NRT",
            "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
            "payload_checksum_sha256": _SHA,
            "raw_blob_uri": None,
        },
        # Duplicate NRT same coord/time but newer ingestion -> must win intra-tier dedup
        {
            "shard_id": "81817ffffffffff",
            "year": 2025,
            "month": 9,
            "latitude": -8.7512,
            "longitude": -45.5021,
            "bright_mir_raw_k": 342.0,
            "bright_tir_raw_k": 295.4,
            "scan": 0.41,
            "track": 0.39,
            "acq_date": "2025-09-12",
            "acq_time": "0430",
            "satellite": "N",
            "instrument": "VIIRS",
            "confidence_raw": "h",
            "version": "2.0NRT",
            "frp": 21.0,
            "daynight": "N",
            "type_raw": None,
            "ingestion_id": "ing-nrt-2",
            "ingested_at_utc": _TS2,
            "source_api": "FIRMS",
            "source_endpoint": "/api/area",
            "source_product": "VIIRS_SNPP_NRT",
            "processing_tier": "NRT",
            "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
            "payload_checksum_sha256": _SHA,
            "raw_blob_uri": None,
        },
        # 15-col SP MODIS Terra valid
        {
            "shard_id": "81817ffffffffff",
            "year": 2025,
            "month": 9,
            "latitude": -8.7508,
            "longitude": -45.5015,
            "bright_mir_raw_k": 328.4,
            "bright_tir_raw_k": 294.0,
            "scan": 1.10,
            "track": 1.05,
            "acq_date": "2025-09-08",
            "acq_time": "0430",
            "satellite": "T",
            "instrument": "MODIS",
            "confidence_raw": "88",
            "version": "6.1",
            "frp": 22.5,
            "daynight": "N",
            "type_raw": 0,
            "ingestion_id": "ing-sp-1",
            "ingested_at_utc": _TS1,
            "source_api": "FIRMS",
            "source_endpoint": "/api/area",
            "source_product": "MODIS_SP",
            "processing_tier": "SP",
            "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
            "payload_checksum_sha256": _SHA,
            "raw_blob_uri": None,
        },
        # Invalid row: lat=99.0 + negative FRP -> must stay safe in polars_h3 & quarantine cleanly
        {
            "shard_id": "81817ffffffffff",
            "year": 2025,
            "month": 9,
            "latitude": 99.0,
            "longitude": -45.5,
            "bright_mir_raw_k": 320.0,
            "bright_tir_raw_k": 290.0,
            "scan": 0.4,
            "track": 0.4,
            "acq_date": "2025-09-12",
            "acq_time": "0430",
            "satellite": "1",
            "instrument": "VIIRS",
            "confidence_raw": "bad",
            "version": "2.0NRT",
            "frp": -5.0,
            "daynight": "N",
            "type_raw": None,
            "ingestion_id": "ing-bad",
            "ingested_at_utc": _TS1,
            "source_api": "FIRMS",
            "source_endpoint": "/api/area",
            "source_product": "VIIRS_NOAA20_NRT",
            "processing_tier": "NRT",
            "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
            "payload_checksum_sha256": _SHA,
            "raw_blob_uri": None,
        },
    ]

    bronze_lf = pl.DataFrame(rows, schema=arrow_schema_to_polars(BRONZE_FIRMS_ARROW_SCHEMA)).lazy()
    transformer = SilverFirmsTransformer()
    valid_lf, quarantine_lf = transformer.transform(bronze_lf, "run-firms-1")

    monkeypatch.undo()
    valid_df = valid_lf.collect()
    q_df = quarantine_lf.collect()

    assert valid_df.schema == arrow_schema_to_polars(SILVER_FIRMS_ARROW_SCHEMA)
    assert valid_df.height == 2
    assert q_df.height == 1
    assert "invalid_lat" in q_df["quarantine_reason"][0]
    assert "negative_frp" in q_df["quarantine_reason"][0]
    assert "null_confidence" in q_df["quarantine_reason"][0]

    assert valid_df["acq_datetime_utc"].null_count() == 0
    assert valid_df["ingested_at_utc"].null_count() == 0

    viirs_row = (
        valid_df.filter(pl.col("sensor_code") == "VIIRS_SNPP")
        .drop(["ingested_at_utc", "acq_datetime_utc"])
        .to_dicts()[0]
    )
    assert viirs_row["ingestion_id"] == "ing-nrt-2"
    assert viirs_row["confidence_pct"] == 90
    assert viirs_row["confidence_tier"] == "HIGH"
    assert viirs_row["is_provisional"] is True
    assert viirs_row["thermal_anomaly_type"] == -1
    assert viirs_row["h3_cell_sk"] == h3.str_to_int(h3.latlng_to_cell(-8.7512, -45.5021, 6))
    assert viirs_row["h3_index_res7"] == h3.latlng_to_cell(-8.7512, -45.5021, 7)
    assert viirs_row["h3_index_res8"] == h3.latlng_to_cell(-8.7512, -45.5021, 8)
    assert 0.0 <= viirs_row["local_solar_hour"] < 24.0

    modis_row = (
        valid_df.filter(pl.col("sensor_code") == "MODIS_TERRA")
        .drop(["ingested_at_utc", "acq_datetime_utc"])
        .to_dicts()[0]
    )
    assert modis_row["confidence_pct"] == 88
    assert modis_row["is_provisional"] is False

    # Missing column raises SchemaDriftError lazily without collecting
    with pytest.raises(SchemaDriftError, match="Missing required column"):
        transformer.transform(bronze_lf.drop("frp"), "run-bad")


def test_silver_masks_transformer_modis_and_viirs_l3_l2_bitmasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pl.LazyFrame, "collect", _forbid_collect)
    lat0, lon0 = -8.75, -45.50
    base_row = {
        "shard_id": "81817ffffffffff",
        "year": 2025,
        "month": 9,
        "obs_date": date(2025, 9, 2),
        "latitude": lat0,
        "longitude": lon0,
        "max_frp_raw": None,
        "ingestion_id": "ing-m1",
        "ingested_at_utc": _TS1,
        "source_api": "CMR_LPDAAC",
        "source_endpoint": "/granules",
        "processing_tier": "SP",
        "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
        "payload_checksum_sha256": _SHA,
        "raw_blob_uri": None,
    }
    rows = [
        # MODIS MOD14A1: clear land (5, qa=2), fire (8, qa=2), water via qa=0
        {
            **base_row,
            "sensor_code": "MODIS_TERRA",
            "source_product": "MOD14A1",
            "fire_mask_code": 5,
            "qa_raw": 0b10,
        },
        {
            **base_row,
            "sensor_code": "MODIS_TERRA",
            "source_product": "MOD14A1",
            "fire_mask_code": 8,
            "qa_raw": 0b10,
            "max_frp_raw": 24.0,
        },
        {
            **base_row,
            "sensor_code": "MODIS_TERRA",
            "source_product": "MOD14A1",
            "fire_mask_code": 5,
            "qa_raw": 0b00,
        },
        # VIIRS L3 VNP14A1: clear land, adjacent cloud (bit 20), glint (bit 22), unprocessed (0)
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14A1.002",
            "fire_mask_code": 5,
            "qa_raw": 0b10,
        },
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14A1.002",
            "fire_mask_code": 5,
            "qa_raw": 0b10 | (1 << 20),
        },
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14A1.002",
            "fire_mask_code": 5,
            "qa_raw": 0b10 | (1 << 22),
        },
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14A1.002",
            "fire_mask_code": 0,
            "qa_raw": 0b11,
        },
        # VIIRS L2 VNP14IMG: clear nominal (qa=0), bowtie (bit 22), degraded channel (qa=1)
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14IMG.002",
            "fire_mask_code": 5,
            "qa_raw": 0,
            "ingestion_id": "ing-img-1",
        },
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14IMG.002",
            "fire_mask_code": 5,
            "qa_raw": 1 << 22,
            "ingestion_id": "ing-img-2",
        },
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14IMG.002",
            "fire_mask_code": 5,
            "qa_raw": 1,
            "ingestion_id": "ing-img-3",
        },
        # Bad pixel: fire_mask_code=255 fill + out-of-range lat -> quarantined cleanly
        {
            **base_row,
            "sensor_code": "VIIRS_SNPP",
            "source_product": "VNP14IMG.002",
            "latitude": 95.0,
            "fire_mask_code": 255,
            "qa_raw": 0,
        },
    ]

    bronze_lf = pl.DataFrame(
        rows, schema=arrow_schema_to_polars(BRONZE_MASK_PIXELS_ARROW_SCHEMA)
    ).lazy()
    transformer = SilverMasksTransformer()
    valid_lf, quarantine_lf = transformer.transform(bronze_lf, "run-masks-1")
    monkeypatch.undo()
    valid_df = valid_lf.collect()
    q_df = quarantine_lf.collect()

    assert valid_df.schema == arrow_schema_to_polars(SILVER_MASKS_ARROW_SCHEMA)
    assert q_df.height == 1
    assert "invalid_lat" in q_df["quarantine_reason"][0]
    assert "invalid_fire_mask_range" in q_df["quarantine_reason"][0]

    assert valid_df["ingested_at_utc"].null_count() == 0
    modis_cell = (
        valid_df.filter(pl.col("sensor_code") == "MODIS_TERRA")
        .drop("ingested_at_utc")
        .to_dicts()[0]
    )
    assert modis_cell["total_px"] == 3
    assert modis_cell["clear_land_px"] == 1
    assert modis_cell["fire_px"] == 1
    assert modis_cell["water_px"] == 1
    assert modis_cell["max_fire_mask_code"] == 8

    # Both VNP14A1 (4 px) and VNP14IMG (3 px) share sensor_code=VIIRS_SNPP -> aggregated cleanly
    viirs_cell = (
        valid_df.filter(pl.col("sensor_code") == "VIIRS_SNPP").drop("ingested_at_utc").to_dicts()[0]
    )
    assert viirs_cell["total_px"] == 7
    assert (
        viirs_cell["clear_land_px"]
        + viirs_cell["fire_px"]
        + viirs_cell["cloud_px"]
        + viirs_cell["bowtie_px"]
        + viirs_cell["glint_px"]
        + viirs_cell["water_px"]
        + viirs_cell["unprocessed_px"]
    ) == viirs_cell["total_px"]
    assert viirs_cell["clear_land_px"] == 2
    assert viirs_cell["cloud_px"] == 1
    assert viirs_cell["glint_px"] == 1
    assert viirs_cell["bowtie_px"] == 1
    assert viirs_cell["unprocessed_px"] == 2
    assert viirs_cell["qa_valid_fraction"] == pytest.approx(5.0 / 7.0)

    with pytest.raises(SchemaDriftError, match="Missing required column"):
        transformer.transform(bronze_lf.drop("ingested_at_utc"), "run-bad")


def test_silver_weather_transformer_snapping_magnus_tetens_and_quarantine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pl.LazyFrame, "collect", _forbid_collect)
    base = {
        "shard_id": "81817ffffffffff",
        "year": 2025,
        "month": 9,
        "obs_date_yyyymmdd": "20250912",
        "t2m_raw": 30.0,
        "rh2m_raw": 40.0,
        "ws10m_raw": 4.2,
        "wd10m_raw": 135.0,
        "prectotcorr_raw": -999.0,
        "gwettop_raw": 0.25,
        "gwetroot_raw": -99.0,
        "ingestion_id": "ing-pwr-1",
        "ingested_at_utc": _TS1,
        "source_api": "POWER",
        "source_endpoint": "/regional",
        "source_product": "POWER_MERRA2",
        "processing_tier": "REANALYSIS",
        "partition_key": "shard_id=81817ffffffffff/year=2025/month=9",
        "payload_checksum_sha256": _SHA,
        "raw_blob_uri": None,
    }
    rows = [
        # (-0.01, -0.02) and (+0.01, +0.02) snap to (0.0, 0.0) without -0.0 / +0.0 hash mismatch
        {**base, "merra2_lat": -0.01, "merra2_lon": -0.02},
        {
            **base,
            "merra2_lat": 0.01,
            "merra2_lon": 0.02,
            "ingestion_id": "ing-pwr-2",
            "ingested_at_utc": _TS2,
        },
        # Invalid lat=95.0 & negative wind -> quarantined
        {**base, "merra2_lat": 95.0, "ws10m_raw": -1.5},
    ]

    bronze_lf = pl.DataFrame(rows, schema=arrow_schema_to_polars(BRONZE_POWER_ARROW_SCHEMA)).lazy()
    transformer = SilverWeatherTransformer()
    valid_lf, quarantine_lf = transformer.transform(bronze_lf, "run-pwr-1")
    monkeypatch.undo()
    valid_df = valid_lf.collect()
    q_df = quarantine_lf.collect()

    assert valid_df.schema == arrow_schema_to_polars(SILVER_WEATHER_ARROW_SCHEMA)
    assert valid_df.height == 1
    assert q_df.height == 1
    assert "invalid_lat" in q_df["quarantine_reason"][0]
    assert "negative_wind" in q_df["quarantine_reason"][0]

    assert valid_df["ingested_at_utc"].null_count() == 0
    row = valid_df.drop("ingested_at_utc").to_dicts()[0]
    assert row["ingestion_id"] == "ing-pwr-2"
    assert row["merra2_lat"] == 0.0
    assert row["merra2_lon"] == 0.0
    assert row["prectotcorr_mm_day"] is None
    assert row["gwetroot_frac"] is None

    expected_es = 0.6108 * math.exp((17.27 * 30.0) / (30.0 + 237.3))
    expected_vpd = expected_es * (1.0 - 40.0 / 100.0)
    assert row["vpd_kpa"] == pytest.approx(expected_vpd, rel=1e-4)
    assert row["dryness_index_composite"] > 0.0

    # Shared helper produces the exact same merra2_cell_key as Gold dimensions
    gold_key = pl.DataFrame({"merra2_lat": [-0.02], "merra2_lon": [-0.04]}).select(
        merra2_cell_key_expr().alias("k")
    )["k"][0]
    assert row["merra2_cell_key"] == gold_key


def test_silver_land_transformer_broadcast_and_scd2_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pl.LazyFrame, "collect", _forbid_collect)
    cell_land = h3.str_to_int(h3.latlng_to_cell(-8.75, -45.50, 6))
    cell_water = h3.str_to_int(h3.latlng_to_cell(-8.85, -45.40, 6))
    cell_bad_255 = h3.str_to_int(h3.latlng_to_cell(-8.95, -45.30, 6))
    cell_bad_99 = h3.str_to_int(h3.latlng_to_cell(-9.05, -45.20, 6))
    h3_land = h3.int_to_str(cell_land)
    h3_water = h3.int_to_str(cell_water)
    h3_bad_255 = h3.int_to_str(cell_bad_255)
    h3_bad_99 = h3.int_to_str(cell_bad_99)

    base = {
        "shard_id": "81817ffffffffff",
        "slope_deg_raw": None,
        "aspect_deg_raw": None,
        "ingestion_id": "ing-app-1",
        "ingested_at_utc": _TS1,
        "source_api": "APPEEARS",
        "source_endpoint": "/bundle",
        "processing_tier": "STATIC",
        "partition_key": "shard_id=81817ffffffffff/year=2025",
        "payload_checksum_sha256": _SHA,
        "raw_blob_uri": None,
    }
    rows = [
        # Static NASADEM (year 2000) for cell_land
        {
            **base,
            "year": 2000,
            "lc_source_year": 2000,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2000, 2, 11),
            "product_id": "NASADEM_HGT.001",
            "layer_name": "NASADEM_HGT",
            "value_raw": 420.0,
            "slope_deg_raw": 12.5,
            "aspect_deg_raw": 180.0,
        },
        # Annual MCD12Q1 LC_Type1 & MOD44B Tree Cover
        {
            **base,
            "year": 2025,
            "lc_source_year": 2024,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2025, 1, 1),
            "product_id": "MCD12Q1.061",
            "layer_name": "LC_Type1",
            "value_raw": 9.0,
        },
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2025, 1, 1),
            "product_id": "MOD44B.061",
            "layer_name": "Percent_Tree_Cover",
            "value_raw": 30.0,
        },
        # Three 16-day MOD13Q1 dates (middle date has bad NDVI -> must bridge across gap)
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2025, 8, 29),
            "product_id": "MOD13Q1.061",
            "layer_name": "NDVI",
            "value_raw": 0.48,
        },
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2025, 9, 6),
            "product_id": "MOD13Q1.061",
            "layer_name": "NDVI",
            "value_raw": 5.0,
        },
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_land,
            "h3_index": h3_land,
            "obs_date": date(2025, 9, 14),
            "product_id": "MOD13Q1.061",
            "layer_name": "NDVI",
            "value_raw": 0.42,
        },
        # Water cell (IGBP 17)
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_water,
            "h3_index": h3_water,
            "obs_date": date(2025, 1, 1),
            "product_id": "MCD12Q1.061",
            "layer_name": "LC_Type1",
            "value_raw": 17.0,
        },
        # Out-of-range NDVI -> quarantined cleanly without poisoning water cell valid_to_date
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_water,
            "h3_index": h3_water,
            "obs_date": date(2025, 8, 29),
            "product_id": "MOD13Q1.061",
            "layer_name": "NDVI",
            "value_raw": 5.0,
        },
        # Out-of-range LC_Type1 codes (255.0 & 99.0) -> must quarantine, never coerce to 16
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_bad_255,
            "h3_index": h3_bad_255,
            "obs_date": date(2025, 1, 1),
            "product_id": "MCD12Q1.061",
            "layer_name": "LC_Type1",
            "value_raw": 255.0,
        },
        {
            **base,
            "year": 2025,
            "lc_source_year": 2025,
            "h3_cell_sk": cell_bad_99,
            "h3_index": h3_bad_99,
            "obs_date": date(2025, 1, 1),
            "product_id": "MCD12Q1.061",
            "layer_name": "LC_Type1",
            "value_raw": 99.0,
        },
    ]

    bronze_lf = pl.DataFrame(
        rows, schema=arrow_schema_to_polars(BRONZE_APPEEARS_ARROW_SCHEMA)
    ).lazy()
    transformer = SilverLandTransformer()
    valid_lf, quarantine_lf = transformer.transform(bronze_lf, "run-land-1")
    monkeypatch.undo()
    valid_df = valid_lf.collect()
    q_df = quarantine_lf.collect()

    assert valid_df.schema == arrow_schema_to_polars(SILVER_LAND_ARROW_SCHEMA)
    assert q_df.height == 4
    ndvi_q = q_df.filter(pl.col("h3_cell_sk").is_in([cell_land, cell_water]))
    assert ndvi_q.height == 2
    assert all("invalid_ndvi" in r for r in ndvi_q["quarantine_reason"].to_list())
    igbp_q = q_df.filter(pl.col("h3_cell_sk").is_in([cell_bad_255, cell_bad_99]))
    assert igbp_q.height == 2
    assert all("invalid_igbp" in r for r in igbp_q["quarantine_reason"].to_list())
    assert valid_df.filter(pl.col("h3_cell_sk").is_in([cell_bad_255, cell_bad_99])).height == 0

    assert valid_df["ingested_at_utc"].null_count() == 0
    land_rows = (
        valid_df.filter(pl.col("h3_cell_sk") == cell_land)
        .sort("valid_from_date")
        .drop("ingested_at_utc")
        .to_dicts()
    )
    assert len(land_rows) == 3
    assert [(r["valid_from_date"], r["valid_to_date"]) for r in land_rows] == [
        (date(2025, 1, 1), date(2025, 8, 29)),
        (date(2025, 8, 29), date(2025, 9, 14)),
        (date(2025, 9, 14), date(9999, 12, 31)),
    ]
    for r in land_rows:
        assert r["lc_type1_igbp_code"] == 9
        assert r["lc_source_year"] == 2024
        assert r["percent_tree_cover"] == pytest.approx(30.0)
        assert r["percent_non_tree_veg"] == pytest.approx(70.0)
        assert r["elevation_m"] == pytest.approx(420.0)
        assert r["slope_deg"] == pytest.approx(12.5)
        assert r["aspect_deg"] == pytest.approx(180.0)
        assert r["static_water_mask"] is False

    water_rows = (
        valid_df.filter(pl.col("h3_cell_sk") == cell_water).drop("ingested_at_utc").to_dicts()
    )
    assert len(water_rows) == 1
    assert water_rows[0]["valid_from_date"] == date(2025, 1, 1)
    assert water_rows[0]["valid_to_date"] == date(9999, 12, 31)
    assert water_rows[0]["static_water_mask"] is True

    with pytest.raises(SchemaDriftError, match="Missing required column"):
        transformer.transform(bronze_lf.drop("layer_name"), "run-bad")
