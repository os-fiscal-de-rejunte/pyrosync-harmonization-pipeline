from datetime import date, timedelta

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from avaliacao.analisar_global import ajustar, aplicar, validacao_cruzada, verificar_criterios
from avaliacao.coletar_global import UNIDADES
from avaliacao.mascaras_globais import LARGURA, RAIO, coordenadas_tile, ler_granulo, mapa_tile
from avaliacao.preparar_global import caracteristicas_clima


def test_janela_climatica_usa_somente_d_menos_10_ate_d_menos_3():
    inicio = date(2026, 1, 1)
    dados = {(inicio + timedelta(days=i)).strftime("%Y%m%d"): i for i in range(20)}
    corpo = {
        "header": {
            "time_standard": "UTC",
            "start": "20260101",
            "end": "20260120",
            "fill_value": -999,
        },
        "parameters": {nome: {"units": unidade} for nome, unidade in UNIDADES.items()},
        "properties": {"parameter": {nome: dados.copy() for nome in UNIDADES}},
    }
    resultado = caracteristicas_clima(corpo, date(2026, 1, 11))
    assert resultado["clima_T2M"] == 3.5
    assert resultado["clima_PRECTOTCORR"] == 28
    corpo["properties"]["parameter"]["T2M"]["20260102"] = -999
    assert caracteristicas_clima(corpo, date(2026, 1, 11)) is None


def test_mascara_preserva_fogo_e_nuvem_como_desconhecida(tmp_path):
    area = [-122, 37, -121.5, 37.5]
    celulas = [{"linha": i, "coluna": j} for i in range(2) for j in range(2)]
    tile = "h08v05"
    mapa = mapa_tile(tile, area, celulas)
    linhas, colunas, ids = mapa
    assert all((ids == i).any() for i in range(4))
    arquivo = tmp_path / "mascara.h5"
    xs, ys = coordenadas_tile(tile)
    with Dataset(arquivo, "w", format="NETCDF4") as raiz:
        raiz.ShortName = "VJ114A1"
        raiz.VersionID = "002"
        raiz.PlatformShortName = "JPSS-1"
        raiz.RangeBeginningDate = "2026-08-15"
        grupo = raiz.createGroup("HDFEOS").createGroup("GRIDS").createGroup("VIIRS_Grid_Daily_Fire")
        grupo.createDimension("XDim", 1200)
        grupo.createDimension("YDim", 1200)
        grupo.createVariable("XDim", "f8", ("XDim",))[:] = xs - LARGURA / 2400
        grupo.createVariable("YDim", "f8", ("YDim",))[:] = ys + LARGURA / 2400
        campos = grupo.createGroup("Data Fields")
        projecao = campos.createVariable("Projection", "i4")
        projecao.grid_mapping_name = "sinusoidal"
        projecao.earth_radius = RAIO
        mascara = campos.createVariable("FireMask", "i1", ("YDim", "XDim"), zlib=True)
        mascara[:] = np.full((1200, 1200), 5, dtype=np.int8)
        pixel_fogo = np.flatnonzero(ids == 0)[0]
        pixel_nuvem = np.flatnonzero(ids == 1)[0]
        mascara[linhas[pixel_fogo], colunas[pixel_fogo]] = 8
        mascara[linhas[pixel_nuvem], colunas[pixel_nuvem]] = 4
    validos, focos, cobertos = ler_granulo(arquivo, tile, "2026-08-15", mapa, 4)
    esperados = np.bincount(ids, minlength=4)
    assert np.array_equal(cobertos, esperados)
    assert focos.tolist() == [1, 0, 0, 0]
    assert validos[0] == esperados[0]
    assert validos[1] == esperados[1] - 1


def test_calibradores_nao_invertem_a_ordem_dos_escores():
    dados = pd.DataFrame(
        {
            "codigo": ["A"] * 4 + ["B"] * 4,
            "probabilidade_bruta": [0.1, 0.2, 0.8, 0.9] * 2,
            "alvo_condicional": [1, 1, 0, 0] * 2,
        }
    )
    for tipo in ["sigmoide", "isotonica"]:
        saida = aplicar(ajustar(tipo, dados), [0.1, 0.2, 0.8, 0.9])
        assert np.all(np.diff(saida) >= -1e-12)


def test_validacao_cruzada_reserva_cada_pais_inteiro():
    dados = pd.DataFrame(
        {
            "codigo": [p for p in "ABC" for _ in range(4)],
            "probabilidade_bruta": [0.1, 0.2, 0.4, 0.8] * 3,
            "alvo_condicional": [0, 0, 1, 1] * 3,
        }
    )
    resultado = validacao_cruzada(dados)
    assert {x["pais_excluido"] for x in resultado["dobras"]} == {"A", "B", "C"}
    assert resultado["candidato"] in {"sigmoide", "isotonica"}


def test_calibracao_nao_passa_se_discriminacao_e_referencia_falham():
    config = {
        "criterios_publicacao": {
            "minimo_rotulos_por_conjunto": 500,
            "minimo_positivos_por_conjunto": 30,
            "minimo_negativos_por_conjunto": 30,
            "minimo_paises_com_duas_classes_por_conjunto": 3,
            "auc_minima_teste": 0.55,
        }
    }
    cv = {"candidato": "sigmoide", "brier_medio_entre_paises": {"sigmoide": 0.06, "bruto": 0.07}}
    amostra = {"n": 1000, "positivos": 100, "negativos": 900, "paises_com_duas_classes": 3}
    teste = {
        **amostra,
        "macro_por_pais": {
            "bruto": {"roc_auc": 0.49, "brier": 0.07},
            "calibrado": {"brier": 0.06},
            "referencia": {"brier": 0.05},
        },
    }
    criterios = verificar_criterios(config, cv, amostra, teste)
    assert criterios["brier_teste_melhor_que_bruto"]
    assert not criterios["auc_media_teste"]
    assert not criterios["brier_teste_melhor_que_referencia"]
