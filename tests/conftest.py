"""Shared Pytest fixtures for PyroSync domain and lakehouse unit/contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrosync.domain.models.entities import RegionSpec
from pyrosync.domain.models.value_objects import BoundingBox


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
