"""Domain policies preventing SP/NRT future leakage and calibrating downsampled priors."""

from __future__ import annotations

import math
from typing import overload

import polars as pl


def build_train_eligibility_expr(
    *,
    is_censored_col: str = "is_censored_unobserved",
    is_sp_finalized_col: str = "is_sp_finalized",
    static_water_col: str = "static_water_mask",
    sp_train_only: bool = True,
) -> pl.Expr:
    """Returns a boolean expression marking rows safe and un-censored for ML training."""
    expr = ~pl.col(is_censored_col) & ~pl.col(static_water_col).fill_null(False)
    if sp_train_only:
        expr = expr & pl.col(is_sp_finalized_col)
    return expr


def assign_sample_weight_expr(
    *,
    is_censored_col: str = "is_censored_unobserved",
    is_sp_finalized_col: str = "is_sp_finalized",
    static_water_col: str = "static_water_mask",
    clear_land_col: str = "clear_land_fraction",
    sp_train_only: bool = True,
    min_weight: float = 0.05,
) -> pl.Expr:
    """Assigns clear-land inverse-probability weights for eligible rows and 0.0 otherwise."""
    eligible = build_train_eligibility_expr(
        is_censored_col=is_censored_col,
        is_sp_finalized_col=is_sp_finalized_col,
        static_water_col=static_water_col,
        sp_train_only=sp_train_only,
    )
    return (
        pl.when(eligible)
        .then(pl.col(clear_land_col).fill_null(1.0).cast(pl.Float32).clip(min_weight, 1.0))
        .otherwise(pl.lit(0.0, dtype=pl.Float32))
    )


@overload
def calibrate_prior_logit(
    pred_prob: float, sample_rate_neg: float, pop_base_rate: float
) -> float: ...


@overload
def calibrate_prior_logit(
    pred_prob: pl.Expr, sample_rate_neg: float, pop_base_rate: float
) -> pl.Expr: ...


def calibrate_prior_logit(
    pred_prob: float | pl.Expr, sample_rate_neg: float, pop_base_rate: float
) -> float | pl.Expr:
    """Applies Saerens/King-Zeng Bayes logit offset to reverse negative downsampling bias."""
    if not 0.0 < sample_rate_neg <= 1.0:
        raise ValueError(f"sample_rate_neg must be in (0, 1], got {sample_rate_neg}")
    if not 0.0 <= pop_base_rate <= 1.0:
        raise ValueError(f"pop_base_rate must be in [0, 1], got {pop_base_rate}")

    if 0.0 < pop_base_rate < 1.0:
        sample_rate_base = pop_base_rate / (pop_base_rate + (1.0 - pop_base_rate) * sample_rate_neg)
        log_odds_offset = math.log(
            (pop_base_rate / (1.0 - pop_base_rate)) / (sample_rate_base / (1.0 - sample_rate_base))
        )
    else:
        log_odds_offset = math.log(sample_rate_neg)

    eps = 1e-6
    if isinstance(pred_prob, pl.Expr):
        clipped = pred_prob.cast(pl.Float64).clip(eps, 1.0 - eps)
        calibrated_logit = (clipped / (1.0 - clipped)).log() + pl.lit(log_odds_offset)
        return 1.0 / (1.0 + (-calibrated_logit).exp())

    clipped_f = min(max(float(pred_prob), eps), 1.0 - eps)
    calibrated_logit_f = math.log(clipped_f / (1.0 - clipped_f)) + log_odds_offset
    return 1.0 / (1.0 + math.exp(-calibrated_logit_f))
