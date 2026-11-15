from datetime import date, timedelta

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from shapely.geometry import box

import backend.api as api
import backend.previsao_global as global_api


def corpo_power(inicio, fim):
    datas = [(inicio + timedelta(days=i)).strftime("%Y%m%d") for i in range(8)]
    return {
        "header": {
            "time_standard": "UTC",
            "start": inicio.strftime("%Y%m%d"),
            "end": fim.strftime("%Y%m%d"),
            "fill_value": -999,
        },
        "parameters": {nome: {"units": unidade} for nome, unidade in global_api.UNIDADES.items()},
        "properties": {
            "parameter": {
                nome: {dia: i + 1 for i, dia in enumerate(datas)} for nome in global_api.UNIDADES
            }
        },
    }


def test_clima_usa_oito_dias_e_acumula_chuva():
    inicio, fim = date(2025, 1, 1), date(2025, 1, 8)
    resposta = corpo_power(inicio, fim)
    clima = global_api.medias_climaticas(resposta, inicio, fim)
    assert clima["clima_T2M"] == 4.5
    assert clima["clima_PRECTOTCORR"] == 36
    resposta["properties"]["parameter"]["T2M"]["20250103"] = -999
    assert global_api.medias_climaticas(resposta, inicio, fim) is None


def test_paginacao_nao_repete_nem_perde_celulas():
    geometria = box(-62, 12, -61.5, 12.5)
    limites = [geometria.bounds]
    todas, proximo = global_api.listar_celulas(limites, geometria, 20, 0)
    primeira, cursor = global_api.listar_celulas(limites, geometria, 2, 0)
    segunda, fim = global_api.listar_celulas(limites, geometria, 2, cursor)
    assert proximo is None and fim is None
    assert [c["id"] for c in primeira + segunda] == [c["id"] for c in todas]
    assert len(todas) == 4


def test_previsao_granada_usa_modelo_existente_e_avisa_limitacoes(monkeypatch):
    chamadas = []
    clima = {"clima_" + nome: 1.0 for nome in global_api.UNIDADES}
    monkeypatch.setattr(global_api, "consultar_power", lambda *_: clima)

    def inferir(entradas):
        chamadas.extend(entradas)
        return {
            "valores": [0.2] * len(entradas),
            "calibrado": False,
            "avaliacao_espacial_no_piloto": {"roc_auc": 0.49},
            "avaliacao_global_independente": {"status_calibrador": "nao_aprovado"},
            "sha256_modelo": "modelo-existente",
        }

    monkeypatch.setattr(global_api, "executar_modelo", inferir)
    resposta = TestClient(api.app).get(
        "/api/previsao", params={"pais": "Grenada", "regiao": "Saint George"}
    )
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["pais"] == "Grenada"
    assert dados["regiao"] == "Saint George"
    assert dados["status"] == "experimental_nao_operacional"
    assert not dados["calibrado"]
    assert dados["avaliacao_global_independente"]["status_calibrador"] == "nao_aprovado"
    assert "não há validação" in dados["aviso"]
    assert dados["features"] and len(chamadas) == len(dados["features"])
    assert all(c["properties"]["probabilidade_condicional"] == 0.2 for c in dados["features"])


def test_clima_ausente_nao_gera_probabilidade(monkeypatch):
    monkeypatch.setattr(global_api, "consultar_power", lambda *_: None)
    monkeypatch.setattr(global_api, "executar_modelo", lambda *_: pytest.fail("clima ausente"))
    resposta = TestClient(api.app).get("/api/previsao", params={"area": "-62,12,-61.75,12.25"})
    assert resposta.status_code == 200
    celula = resposta.json()["features"][0]["properties"]
    assert celula["status"] == "dados_insuficientes"
    assert celula["probabilidade_condicional"] is None


def test_atualizacao_do_modelo_impede_inferencia_concorrente():
    assert global_api.TRAVA_MODELO.acquire(blocking=False)
    try:
        with pytest.raises(HTTPException) as erro:
            global_api.executar_modelo([{}])
        assert erro.value.status_code == 503
    finally:
        global_api.TRAVA_MODELO.release()
