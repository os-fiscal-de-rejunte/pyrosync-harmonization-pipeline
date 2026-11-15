"""8-band MODIS COG & lazy HDF4 mask decoder emitting compact Bronze H3 cells."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import rasterio
from numpy.typing import NDArray

from pyrosync.domain.contracts.arrow_schemas import BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
from pyrosync.domain.models.value_objects import IngestionAudit
from pyrosync.domain.policies.qa_bitmask import classify_mask_pixels
from pyrosync.infrastructure.decoders._common import (
    attach_audit_and_align,
    empty_bronze_lazyframe,
    infer_sensor_code,
)
from pyrosync.infrastructure.decoders.sinusoidal_proj import (
    SinusoidalH3LutStore,
    parse_tile_id,
)


def normalize_mask_cube(arr: NDArray[Any]) -> NDArray[Any]:
    """Normalizes 2D (H, W) or 3D (T, H, W)/(H, W, T) raster arrays to (T, H, W)."""
    if arr.ndim == 2:
        return arr[np.newaxis, :, :]
    if arr.ndim == 3:
        if arr.shape[2] <= 32 and arr.shape[2] < arr.shape[0]:
            return np.moveaxis(arr, 2, 0)
        return arr
    raise PyroSyncError(f"Expected 2D or 3D mask raster, got shape {arr.shape}")


def aggregate_arrays_to_compact_cells(
    *,
    fire_arr: NDArray[Any],
    qa_arr: NDArray[Any] | None,
    frp_arr: NDArray[Any] | None,
    frp_fill_value: float | None,
    tile_id: str,
    product: str,
    start_obs_date: date,
    audit: IngestionAudit,
    lut_store: SinusoidalH3LutStore,
    grid_resolution: int = 6,
    target_shards: Sequence[str] = (),
) -> pl.LazyFrame:
    """Aggregates 2D/3D FireMask+QA+MaxFRP Sinusoidal arrays into compact H3 Bronze cells."""
    fire_cube = normalize_mask_cube(np.asarray(fire_arr))
    n_bands, nrows, ncols = (
        int(fire_cube.shape[0]),
        int(fire_cube.shape[1]),
        int(fire_cube.shape[2]),
    )
    h_tile, v_tile = parse_tile_id(tile_id)

    lut_lf = lut_store.scan_or_build(h_tile, v_tile, nrows, ncols, grid_res=grid_resolution)
    if target_shards:
        lut_lf = lut_lf.filter(pl.col("shard_id").is_in(list(target_shards)))
    lut_df = lut_lf.select(["pixel_idx", "h3_cell_sk", "shard_id"]).collect()
    if lut_df.is_empty():
        return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)

    px_idx = lut_df["pixel_idx"].to_numpy()
    cell_sk_series = lut_df["h3_cell_sk"]
    shard_series = lut_df["shard_id"]

    qa_cube = normalize_mask_cube(np.asarray(qa_arr)) if qa_arr is not None else None
    frp_cube = normalize_mask_cube(np.asarray(frp_arr)) if frp_arr is not None else None
    sensor_code = infer_sensor_code(product)

    band_frames: list[pl.LazyFrame] = []
    for b in range(n_bands):
        band_date = start_obs_date + timedelta(days=b)
        fire_vals = fire_cube[b].ravel()[px_idx].astype(np.uint8, copy=False)
        if qa_cube is not None:
            qa_slice = qa_cube[b] if b < qa_cube.shape[0] else qa_cube[0]
            qa_vals = qa_slice.ravel()[px_idx].astype(np.uint32, copy=False)
        else:
            qa_vals = np.zeros(px_idx.size, dtype=np.uint32)

        if frp_cube is not None:
            frp_slice = frp_cube[b] if b < frp_cube.shape[0] else frp_cube[0]
            frp_raw = frp_slice.ravel()[px_idx].astype(np.float32, copy=False)
            invalid_frp = ~np.isfinite(frp_raw) | (frp_raw < 0.0)
            if frp_fill_value is not None and np.isfinite(frp_fill_value):
                invalid_frp |= frp_raw == np.float32(frp_fill_value)
            frp_clean = np.where(invalid_frp, np.nan, frp_raw).astype(np.float32)
            frp_series = pl.Series("max_frp_raw", frp_clean, dtype=pl.Float32).fill_nan(None)
        else:
            frp_series = pl.Series("max_frp_raw", [None] * int(px_idx.size), dtype=pl.Float32)

        band_df = pl.DataFrame(
            {
                "shard_id": shard_series,
                "h3_cell_sk": cell_sk_series,
                "fire_mask_code": pl.Series(fire_vals, dtype=pl.UInt8),
                "qa_raw": pl.Series(qa_vals, dtype=pl.UInt32),
                "max_frp_raw": frp_series,
            }
        ).lazy()
        classified = (
            band_df.filter(pl.col("fire_mask_code").is_between(0, 9))
            .with_columns(
                pl.lit(sensor_code).alias("sensor_code"),
                pl.lit(audit.source_product).alias("source_product"),
            )
            .pipe(classify_mask_pixels)
        )
        grouped = classified.group_by(["shard_id", "h3_cell_sk"]).agg(
            [
                pl.col("_is_clear_land").sum().cast(pl.UInt32).alias("clear_land_px"),
                pl.col("_is_fire").sum().cast(pl.UInt32).alias("fire_px"),
                pl.col("_is_cloud").sum().cast(pl.UInt32).alias("cloud_px"),
                pl.col("_is_bowtie").sum().cast(pl.UInt32).alias("bowtie_px"),
                pl.col("_is_glint").sum().cast(pl.UInt32).alias("glint_px"),
                pl.col("_is_water").sum().cast(pl.UInt32).alias("water_px"),
                pl.col("_is_unprocessed").sum().cast(pl.UInt32).alias("unprocessed_px"),
                pl.len().cast(pl.UInt32).alias("total_px"),
                pl.col("_is_qa_valid").sum().cast(pl.UInt32).alias("qa_valid_px"),
                pl.col("fire_mask_code").max().cast(pl.Int8).alias("max_fire_mask_code"),
                pl.col("max_frp_raw").max().cast(pl.Float32).alias("max_frp_raw"),
            ]
        )
        band_frames.append(
            grouped.with_columns(
                pl.lit(band_date.year, dtype=pl.Int16).alias("year"),
                pl.lit(band_date.month, dtype=pl.Int8).alias("month"),
                pl.lit(band_date, dtype=pl.Date).alias("obs_date"),
                pl.lit(tile_id.lower(), dtype=pl.Utf8).alias("tile_id"),
                pl.lit(sensor_code, dtype=pl.Utf8).alias("sensor_code"),
            )
        )

    if not band_frames:
        return empty_bronze_lazyframe(BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)
    combined = (
        pl.concat(band_frames, how="vertical_relaxed") if len(band_frames) > 1 else band_frames[0]
    )
    return attach_audit_and_align(combined, audit, BRONZE_COMPACT_MASK_CELLS_ARROW_SCHEMA)


class ModisMaskDecoder:
    """Decodes 8-band MODIS COG GeoTIFFs or optional CMR HDF4 files into compact Bronze cells."""

    def __init__(
        self,
        lut_store: SinusoidalH3LutStore,
        *,
        grid_resolution: int = 6,
    ) -> None:
        self._lut_store = lut_store
        self._grid_res = grid_resolution

    def decode_cog_files(
        self,
        *,
        fire_mask_path: Path,
        qa_path: Path | None,
        max_frp_path: Path | None,
        tile_id: str,
        product: str,
        start_obs_date: date,
        audit: IngestionAudit,
        target_shards: Sequence[str] = (),
    ) -> pl.LazyFrame:
        """Decodes 8-band modis-14A1-061 COG FireMask/QA/MaxFRP TIFFs without pyhdf."""
        with rasterio.open(fire_mask_path) as fire_src:
            fire_arr = fire_src.read()
        qa_arr: NDArray[Any] | None = None
        if qa_path is not None and qa_path.exists():
            with rasterio.open(qa_path) as qa_src:
                qa_arr = qa_src.read()
        frp_arr: NDArray[Any] | None = None
        frp_nodata: float | None = None
        if max_frp_path is not None and max_frp_path.exists():
            with rasterio.open(max_frp_path) as frp_src:
                frp_arr = frp_src.read()
                frp_nodata = float(frp_src.nodata) if frp_src.nodata is not None else None

        return aggregate_arrays_to_compact_cells(
            fire_arr=fire_arr,
            qa_arr=qa_arr,
            frp_arr=frp_arr,
            frp_fill_value=frp_nodata,
            tile_id=tile_id,
            product=product,
            start_obs_date=start_obs_date,
            audit=audit,
            lut_store=self._lut_store,
            grid_resolution=self._grid_res,
            target_shards=target_shards,
        )

    def decode_hdf4_file(
        self,
        *,
        blob_path: Path,
        tile_id: str,
        product: str,
        audit: IngestionAudit,
        obs_date: date | None = None,
        target_shards: Sequence[str] = (),
    ) -> pl.LazyFrame:
        """Lazily decodes CMR MODIS HDF4 MOD14A1/MYD14A1 granules via optional pyhdf."""
        try:
            from pyhdf.SD import SD, SDC
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'pyhdf' is required to decode CMR MODIS HDF4 files; "
                "install via 'pip install .[hdf4]'"
            ) from exc

        sd = SD(str(blob_path), SDC.READ)
        try:
            datasets = {name.lower(): name for name in sd.datasets()}
            fire_key = datasets.get("firemask") or datasets.get("fire mask")
            if fire_key is None:
                raise PyroSyncError(f"Missing FireMask SDS in MODIS HDF4 file {blob_path}")
            fire_arr = np.asarray(sd.select(fire_key).get())
            qa_key = datasets.get("qa")
            qa_arr = np.asarray(sd.select(qa_key).get()) if qa_key is not None else None
            frp_key = datasets.get("maxfrp")
            frp_arr: NDArray[Any] | None = None
            frp_fill: float | None = None
            if frp_key is not None:
                sds = sd.select(frp_key)
                frp_arr = np.asarray(sds.get())
                fill = sds.attributes().get("_FillValue")
                frp_fill = float(fill) if fill is not None else None
            attrs = sd.attributes()
        finally:
            sd.end()

        resolved_date = obs_date or _parse_hdf4_date(attrs) or datetime.now(UTC).date()
        return aggregate_arrays_to_compact_cells(
            fire_arr=fire_arr,
            qa_arr=qa_arr,
            frp_arr=frp_arr,
            frp_fill_value=frp_fill,
            tile_id=tile_id,
            product=product,
            start_obs_date=resolved_date,
            audit=audit,
            lut_store=self._lut_store,
            grid_resolution=self._grid_res,
            target_shards=target_shards,
        )


def _parse_hdf4_date(attrs: dict[str, Any]) -> date | None:
    for key in ("RangeBeginningDate", "RANGEBEGINNINGDATE"):
        raw = attrs.get(key)
        if raw:
            return date.fromisoformat(str(raw).strip()[:10])
    return None
