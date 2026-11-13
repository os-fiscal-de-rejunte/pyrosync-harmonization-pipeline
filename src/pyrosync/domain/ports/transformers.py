"""Silver layer transformation port."""

from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl


class SilverTransformerPort(ABC):
    """Port for validating and standardizing Bronze LazyFrames into Silver + Quarantine."""

    @abstractmethod
    def transform(self, bronze_lf: pl.LazyFrame, run_id: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """Standardizes Bronze LazyFrame into (valid_silver_lf, quarantine_lf) lazily."""
