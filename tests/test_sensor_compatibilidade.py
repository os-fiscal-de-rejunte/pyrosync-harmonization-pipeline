from datetime import date

import polars as pl
import pytest

from pyrosync.application.use_cases.gold_dimensions import GoldDimensionBuilderUseCase
from pyrosync.domain.contracts.arrow_schemas import (
    GOLD_DIM_SENSOR_ARROW_SCHEMA,
    arrow_schema_to_polars,
)
from pyrosync.domain.exceptions import ConfigurationError
from pyrosync.infrastructure.config.yaml_loader import load_sensors
from pyrosync.infrastructure.persistence.parquet_repository import (
    AtomicPartitionedParquetRepository,
)


def sensor(chave, codigo, instrumento, satelite, inicio):
    return {
        "sensor_key": chave,
        "sensor_code": codigo,
        "instrument": instrumento,
        "satellite": satelite,
        "firms_sp_source": "SP",
        "firms_nrt_source": "NRT",
        "nominal_nadir_res_m": 375,
        "nadir_pixel_area_km2": 0.14,
        "mir_band_name": "MIR",
        "tir_band_name": "TIR",
        "nominal_overpass_lst": "desconhecido",
        "orbital_drift_flag": False,
        "valid_from_date": inicio,
        "valid_to_date": date(9999, 12, 31),
        "is_current": True,
    }


def preparar(tmp_path, registros):
    gold = AtomicPartitionedParquetRepository(tmp_path / "gold")
    silver = AtomicPartitionedParquetRepository(tmp_path / "silver")
    schema = arrow_schema_to_polars(GOLD_DIM_SENSOR_ARROW_SCHEMA)
    gold.write_partitioned_atomic(
        pl.DataFrame(registros, schema=schema).lazy(),
        "dim_sensor",
        [],
        GOLD_DIM_SENSOR_ARROW_SCHEMA,
        "original",
    )
    return GoldDimensionBuilderUseCase(silver, gold), gold


def test_preserva_chaves_existentes_e_acrescenta_sensores(tmp_path, repo_root):
    registros = [
        sensor(1, "MODIS_TERRA", "MODIS", "Terra", date(2000, 2, 24)),
        sensor(2, "VIIRS_SNPP", "VIIRS", "Suomi-NPP", date(2012, 1, 20)),
    ]
    builder, gold = preparar(tmp_path, registros)
    sensores = load_sensors(repo_root / "configs")
    builder._seed_dim_sensor(sensores, "primeira")
    resultado = gold.scan(
        "dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA
    ).collect()
    chaves = {row["sensor_code"]: row["sensor_key"] for row in resultado.to_dicts()}
    assert chaves["MODIS_TERRA"] == 1
    assert chaves["VIIRS_SNPP"] == 2
    assert {"VIIRS_NOAA20", "VIIRS_NOAA21", "MODIS_AQUA"}.issubset(chaves)
    assert resultado["sensor_key"].n_unique() == resultado.height
    builder._seed_dim_sensor(sensores, "segunda")
    repetido = gold.scan("dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA).collect()
    assert resultado.sort("sensor_key").equals(repetido.sort("sensor_key"))


def test_recusa_vigencia_de_sensor_incompativel(tmp_path, repo_root):
    registros = [sensor(1, "MODIS_TERRA", "MODIS", "Terra", date(2015, 1, 1))]
    builder, gold = preparar(tmp_path, registros)
    with pytest.raises(ConfigurationError, match="sensor validity conflicts"):
        builder._seed_dim_sensor(load_sensors(repo_root / "configs"), "tentativa")
    resultado = gold.scan(
        "dim_sensor", expected_arrow_schema=GOLD_DIM_SENSOR_ARROW_SCHEMA
    ).collect()
    assert resultado.height == 1
    assert resultado["sensor_key"].to_list() == [1]
