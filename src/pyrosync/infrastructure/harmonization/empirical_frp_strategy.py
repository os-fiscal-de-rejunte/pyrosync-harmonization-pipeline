"""Empirical power-law cross-sensor FRP calibration strategy."""

from __future__ import annotations

import polars as pl

from pyrosync.domain.policies.frp_calibration import (
    DEFAULT_MODIS_EQUIV_MDL_MW,
    above_modis_equiv_mdl_expr,
    calibrated_frp_expr,
)
from pyrosync.domain.ports.harmonization import FrpCalibrationStrategy


class EmpiricalPowerLawFrpStrategy(FrpCalibrationStrategy):
    """Calibrates VIIRS/MODIS FRP onto a common MODIS-equivalent scale and flags MDL."""

    def __init__(
        self,
        *,
        alpha_viirs: float = 1.12,
        beta_viirs: float = 0.96,
        gamma_viirs: float = 0.0,
        alpha_modis: float = 1.0,
        beta_modis: float = 1.0,
        gamma_modis: float = 0.0,
        mdl_mw: float = DEFAULT_MODIS_EQUIV_MDL_MW,
    ) -> None:
        self._alpha_viirs = alpha_viirs
        self._beta_viirs = beta_viirs
        self._gamma_viirs = gamma_viirs
        self._alpha_modis = alpha_modis
        self._beta_modis = beta_modis
        self._gamma_modis = gamma_modis
        self._mdl_mw = mdl_mw

    def calibrate_frp(self, detections_lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = detections_lf.collect_schema()
        raw_frp_col = "frp_mw" if "frp_mw" in schema else "frp_raw_mw"
        return detections_lf.with_columns(
            pl.col(raw_frp_col).cast(pl.Float32).alias("frp_raw_mw"),
            calibrated_frp_expr(
                frp_col=raw_frp_col,
                sensor_family_col="sensor_family",
                alpha_viirs=self._alpha_viirs,
                beta_viirs=self._beta_viirs,
                gamma_viirs=self._gamma_viirs,
                alpha_modis=self._alpha_modis,
                beta_modis=self._beta_modis,
                gamma_modis=self._gamma_modis,
            ).alias("frp_harmonized_mw"),
        ).with_columns(
            above_modis_equiv_mdl_expr("frp_harmonized_mw", self._mdl_mw).alias(
                "above_modis_equiv_mdl"
            )
        )
