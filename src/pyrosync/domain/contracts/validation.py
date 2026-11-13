"""Zero-collection LazyFrame column/dtype validation and quarantine splitter."""

from __future__ import annotations

from collections.abc import Mapping

import pandera.polars as pa_pl
import polars as pl

from pyrosync.domain.exceptions import SchemaDriftError

_NUMERIC_FAMILY: set[pl.DataType] = {
    pl.Int8(),
    pl.Int16(),
    pl.Int32(),
    pl.Int64(),
    pl.UInt8(),
    pl.UInt16(),
    pl.UInt32(),
    pl.UInt64(),
    pl.Float32(),
    pl.Float64(),
}


def _extract_polars_dtype(dtype_obj: object) -> pl.DataType:
    raw_type = getattr(dtype_obj, "type", dtype_obj)
    if isinstance(raw_type, type) and issubclass(raw_type, pl.DataType):
        return raw_type()
    if isinstance(raw_type, pl.DataType):
        return raw_type
    raise SchemaDriftError(f"Unsupported Pandera Polars dtype object: {dtype_obj!r}")


def _is_coercible(actual: pl.DataType, expected: pl.DataType, *, is_nullable: bool = False) -> bool:
    if actual == expected:
        return True
    if actual == pl.Null() and is_nullable:
        return True
    if actual in _NUMERIC_FAMILY and expected in _NUMERIC_FAMILY:
        return True
    return actual == pl.Utf8() and (
        expected in _NUMERIC_FAMILY or expected in {pl.Date(), pl.Boolean()}
    )


def split_valid_and_quarantine(
    lf: pl.LazyFrame,
    rules: Mapping[str, pl.Expr],
    schema_model: type[pa_pl.DataFrameModel] | None = None,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Enforces column presence + dtype compatibility lazily and routes bad rows to quarantine."""
    augmented_rules = dict(rules)
    if schema_model is not None:
        schema_obj = schema_model.to_schema()
        actual_schema = lf.collect_schema()
        cast_exprs: list[pl.Expr] = []
        for col_name, dtype_obj in schema_obj.dtypes.items():
            if col_name not in actual_schema:
                raise SchemaDriftError(
                    f"Missing required column '{col_name}' for {schema_model.__name__}"
                )
            expected_dt = _extract_polars_dtype(dtype_obj)
            actual_dt = actual_schema[col_name]
            is_nullable = bool(schema_obj.columns[col_name].nullable)
            if actual_dt != expected_dt:
                if not _is_coercible(actual_dt, expected_dt, is_nullable=is_nullable):
                    raise SchemaDriftError(
                        f"Incompatible dtype for '{col_name}': got {actual_dt}, "
                        f"expected {expected_dt}"
                    )
                raw_alias = f"__raw_{col_name}"
                lf = lf.with_columns(pl.col(col_name).alias(raw_alias))
                cast_exprs.append(pl.col(col_name).cast(expected_dt, strict=False).alias(col_name))
                augmented_rules[f"dtype_coercion_failed:{col_name}"] = (
                    pl.col(raw_alias).is_null() | pl.col(col_name).is_not_null()
                )
        if cast_exprs:
            lf = lf.with_columns(cast_exprs)

    if augmented_rules:
        reason_exprs = [
            pl.when(expr.fill_null(False)).then(pl.lit(None)).otherwise(pl.lit(name))
            for name, expr in augmented_rules.items()
        ]
        annotated = lf.with_columns(
            pl.concat_str(reason_exprs, separator=";", ignore_nulls=True)
            .fill_null("")
            .alias("_q_reasons")
        )
    else:
        annotated = lf.with_columns(pl.lit("").alias("_q_reasons"))

    raw_temp_cols = [c for c in annotated.collect_schema().names() if c.startswith("__raw_")]
    valid_lf = annotated.filter(pl.col("_q_reasons") == "").drop(["_q_reasons", *raw_temp_cols])
    quarantine_lf = (
        annotated.filter(pl.col("_q_reasons") != "")
        .drop(raw_temp_cols)
        .rename({"_q_reasons": "quarantine_reason"})
    )
    return valid_lf, quarantine_lf
