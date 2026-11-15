"""Unit tests for LandShardRegistry and multi-shape SinusoidalH3LutStore."""

from __future__ import annotations

from pathlib import Path

import h3
import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.domain.models.entities import AoiPresetSpec
from pyrosync.domain.models.value_objects import BoundingBox, GeoSpan
from pyrosync.domain.ports.sharding import ShardRegistryPort
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    parse_tile_id,
)
from pyrosync.infrastructure.sharding.land_shard_registry import LandShardRegistry


def test_land_shard_registry_persists_caches_and_excludes_open_ocean(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sharding_cache"
    registry = LandShardRegistry(cache_dir=cache_dir)
    assert isinstance(registry, ShardRegistryPort)

    shards_file = cache_dir / "land_shards_res1.parquet"
    tile_map_file = cache_dir / "sinusoidal_tile_shard_map.parquet"
    assert shards_file.exists()
    assert tile_map_file.exists()

    all_shards = registry.all_land_shards()
    shard_ids = {s.shard_id for s in all_shards}
    assert 200 <= len(all_shards) <= 600

    cerrado_id = str(h3.latlng_to_cell(-8.75, -45.5, 1))
    california_id = str(h3.latlng_to_cell(38.25, -120.0, 1))
    assert cerrado_id in shard_ids
    assert california_id in shard_ids
    assert registry.get_shard(cerrado_id).is_land_bearing is True

    # Open oceans and Antarctica must be excluded from retained execution shards
    for lat, lon in ((0.0, -140.0), (-30.0, -20.0), (-25.0, 80.0), (-78.0, 0.0)):
        ocean_id = str(h3.latlng_to_cell(lat, lon, 1))
        assert ocean_id not in shard_ids
        with pytest.raises(ConfigurationError, match="Unknown shard_id"):
            registry.get_shard(ocean_id)

    # Second instance reloads directly from Parquet without invoking land_mask_fn
    def _must_not_run(lats: NDArray[np.float64], lons: NDArray[np.float64]) -> NDArray[np.bool_]:
        raise AssertionError("Expected Parquet cache hit instead of recomputing land mask")

    cached_registry = LandShardRegistry(cache_dir=cache_dir, land_mask_fn=_must_not_run)
    assert [s.shard_id for s in cached_registry.all_land_shards()] == [
        s.shard_id for s in all_shards
    ]

    # Tile <-> shard mapping consistency
    cerrado_tiles = registry.tiles_for_shards([cerrado_id])
    assert "h13v09" in cerrado_tiles
    assert cerrado_id in registry.shards_for_tile("h13v09")

    tile_df = pl.read_parquet(tile_map_file)
    assert set(tile_df.columns) == {"tile_id", "shard_id"}
    assert tile_df.filter(pl.col("tile_id") == "h13v09").height >= 1


def test_land_shard_registry_coastal_ring_buffer_and_spatial_queries(tmp_path: Path) -> None:
    target_id = str(h3.latlng_to_cell(-8.75, -45.5, 1))
    t_lat, t_lon = h3.cell_to_latlng(target_id)

    def _single_island_mask(
        lats: NDArray[np.float64],
        lons: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        return np.asarray(
            (np.abs(lats - t_lat) < 1.0) & (np.abs(lons - t_lon) < 1.0), dtype=np.bool_
        )

    reg_k1 = LandShardRegistry(
        cache_dir=tmp_path / "k1",
        coastal_ring_buffer=1,
        land_mask_fn=_single_island_mask,
    )
    expected_ring = {str(c) for c in h3.grid_disk(target_id, 1)}
    got_ids = {s.shard_id for s in reg_k1.all_land_shards()}
    assert got_ids == expected_ring
    assert reg_k1.get_shard(target_id).is_land_bearing is True
    for coast_id in expected_ring - {target_id}:
        assert reg_k1.get_shard(coast_id).is_land_bearing is False

    # Halo respects retained shards and excludes anything outside the registry
    halo = reg_k1.shards_with_halo([target_id], k=2)
    assert set(halo) == expected_ring


def test_land_shard_registry_presets_and_antimeridian_bbox(tmp_path: Path) -> None:
    registry = LandShardRegistry(cache_dir=tmp_path / "queries")
    preset = AoiPresetSpec(
        preset_id="cerrado_matopiba",
        display_name="Cerrado MATOPIBA",
        bbox=BoundingBox(west=-48.5, south=-12.0, east=-42.5, north=-5.5),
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
    preset_shards = registry.shards_for_preset(preset)
    assert str(h3.latlng_to_cell(-8.75, -45.5, 1)) in {s.shard_id for s in preset_shards}

    fiji_span = GeoSpan(west=176.0, south=-20.0, east=-176.0, north=-14.0)
    fiji_shards = registry.shards_for_bbox(fiji_span)
    assert fiji_shards
    assert str(h3.latlng_to_cell(-17.8, 178.0, 1)) in {s.shard_id for s in fiji_shards}

    polar_span = GeoSpan(west=-180.0, south=65.0, east=180.0, north=80.0)
    polar_shards = registry.shards_for_bbox(polar_span)
    polar_ids = {s.shard_id for s in polar_shards}
    assert polar_ids
    assert str(h3.latlng_to_cell(72.0, -40.0, 1)) in polar_ids
    assert str(h3.latlng_to_cell(70.0, 100.0, 1)) in polar_ids
    assert str(h3.latlng_to_cell(68.0, -150.0, 1)) in polar_ids
    assert str(h3.latlng_to_cell(0.0, -140.0, 1)) not in polar_ids


def test_sinusoidal_h3_lut_store_shape_keyed_isolation_and_accuracy(tmp_path: Path) -> None:
    assert parse_tile_id("h12v10") == (12, 10)
    with pytest.raises(ValueError, match="Sinusoidal tile_id"):
        parse_tile_id("bad_tile")

    lut_root = tmp_path / "sinusoidal_h3_lut"
    store = SinusoidalH3LutStore(lut_root=lut_root, shard_resolution=1)

    path_60 = store.lut_path(12, 10, nrows=60, ncols=60, grid_res=6)
    path_120 = store.lut_path(12, 10, nrows=120, ncols=120, grid_res=6)
    path_res5 = store.lut_path(12, 10, nrows=60, ncols=60, grid_res=5)

    assert path_60 == lut_root / "res6" / "60x60" / "h12v10.parquet"
    assert path_120 == lut_root / "res6" / "120x120" / "h12v10.parquet"
    assert path_res5 == lut_root / "res5" / "60x60" / "h12v10.parquet"

    df_60 = store.get_or_build(12, 10, nrows=60, ncols=60, grid_res=6)
    df_120 = store.get_or_build(12, 10, nrows=120, ncols=120, grid_res=6)
    df_res5 = store.get_or_build(12, 10, nrows=60, ncols=60, grid_res=5)

    assert path_60.exists()
    assert path_120.exists()
    assert path_res5.exists()
    assert df_60.height == 3600
    assert df_120.height == 14400
    assert df_res5.height == 3600

    # Different resolution -> distinct H3 cell resolutions
    sample_hex_res6 = h3.int_to_str(int(df_60["h3_cell_sk"][0]))
    sample_hex_res5 = h3.int_to_str(int(df_res5["h3_cell_sk"][0]))
    assert h3.get_resolution(sample_hex_res6) == 6
    assert h3.get_resolution(sample_hex_res5) == 5

    # Verify shard_id matches canonical Res-1 parent of h3_cell_sk
    sample_shard = str(df_60["shard_id"][0])
    assert sample_shard == str(h3.cell_to_parent(sample_hex_res6, 1))

    # Reload via fresh store hits persisted Parquet lazily without mismatch
    fresh_store = SinusoidalH3LutStore(lut_root=lut_root, shard_resolution=1)
    scanned = fresh_store.scan_or_build(12, 10, nrows=60, ncols=60, grid_res=6).collect()
    assert scanned.height == 3600
    assert fresh_store.get_or_build(12, 10, nrows=120, ncols=120, grid_res=6).height == 14400
