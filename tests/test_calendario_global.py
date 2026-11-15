from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from shapely import intersects_xy
from shapely.geometry import box

import backend.api as api
import backend.calendario as calendario


def test_fonte_historica_tem_preferencia_sem_sobrepor_dados_recentes():
    disponibilidade = {
        "MODIS_SP": (date(2000, 11, 1), date(2025, 9, 2)),
        "MODIS_NRT": (date(2025, 9, 2), date(2025, 9, 30)),
    }
    consultas, periodos = calendario.planejar(
        date(2025, 9, 1), date(2025, 9, 5), "MODIS", None, disponibilidade
    )
    assert consultas == [
        ("MODIS_SP", "MODIS", date(2025, 9, 1), date(2025, 9, 2)),
        ("MODIS_NRT", "MODIS", date(2025, 9, 3), date(2025, 9, 5)),
    ]
    assert all(periodo["disponivel"] for periodo in periodos)


def test_pais_e_estado_filtram_pela_forma_real():
    caixas, geometria, pais, regiao = calendario.selecionar_area(
        None, "Brasil", "São Paulo", api.REGIOES_DETALHADAS
    )
    assert pais == "Brazil"
    assert regiao == "São Paulo"
    assert len(caixas) == 1
    assert intersects_xy(geometria, -46.63, -23.55)
    assert not intersects_xy(geometria, -43.17, -22.91)


def test_area_pode_cruzar_antimeridiano():
    caixas, geometria, _, _ = calendario.selecionar_area(
        "170,-20,-170,20", None, None, api.REGIOES_DETALHADAS
    )
    assert len(caixas) == 2
    assert intersects_xy(geometria, 175, 0)
    assert intersects_xy(geometria, -175, 0)
    assert not intersects_xy(geometria, 0, 0)


def test_ilhas_de_granada_permanecem_no_pais_e_na_regiao():
    caixas, geometria, pais, regiao = calendario.selecionar_area(
        None, "Grenada", "Carriacou and Petite Martinique", api.REGIOES_DETALHADAS
    )
    assert pais == "Grenada"
    assert regiao == "Carriacou and Petite Martinique"
    assert len(caixas) == 1
    assert intersects_xy(geometria, -61.457, 12.482)
    assert not intersects_xy(geometria, -61.75, 12.05)


def test_leitura_do_firms_respeita_geometria_e_dia():
    csv = (
        "latitude,longitude,acq_date\n"
        "-23.55,-46.63,2025-09-01\n"
        "-22.91,-43.17,2025-09-01\n"
        "-23.55,-46.63,2025-09-02\n"
    )
    transporte = httpx.MockTransport(lambda request: httpx.Response(200, text=csv))
    with httpx.Client(transport=transporte) as cliente:
        resultado = calendario.consultar_bloco(
            cliente,
            "chave",
            "MODIS_SP",
            "MODIS",
            date(2025, 9, 1),
            date(2025, 9, 1),
            (-50, -25, -40, -20),
            box(-47, -24, -46, -23),
        )
    assert resultado == {("2025-09-01", "MODIS"): 1}


def test_resposta_invalida_da_nasa_nao_vira_zero_nem_expoe_chave():
    transporte = httpx.MockTransport(lambda request: httpx.Response(200, text="Invalid API call"))
    with httpx.Client(transport=transporte) as cliente, pytest.raises(HTTPException) as erro:
        calendario.consultar_bloco(
            cliente,
            "segredo",
            "MODIS_SP",
            "MODIS",
            date(2025, 9, 1),
            date(2025, 9, 1),
            (-50, -25, -40, -20),
            None,
        )
    assert erro.value.status_code == 503
    assert "segredo" not in erro.value.detail


def test_calendario_pagina_agrega_por_dia_e_mes(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    disponibilidade = {
        "MODIS_SP": (date(2000, 11, 1), date(2025, 9, 2)),
        "MODIS_NRT": (date(2025, 9, 3), date(2025, 9, 30)),
    }
    monkeypatch.setattr(calendario, "obter_disponibilidade", lambda *_: disponibilidade)

    def dados_ficticios(cliente, chave, fonte, familia, inicio, fim, limites, geometria):
        return {
            ((inicio + timedelta(days=i)).isoformat(), familia): 2
            for i in range((fim - inicio).days + 1)
        }

    monkeypatch.setattr(calendario, "consultar_bloco", dados_ficticios)
    resposta = TestClient(api.app).get(
        "/api/calendario",
        params={
            "inicio": "2025-09-01",
            "fim": "2025-09-12",
            "pais": "Brasil",
            "regiao": "Bahia",
            "sensor": "MODIS",
        },
    )
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["fim_consultado"] == "2025-09-05"
    assert dados["proximo_inicio"] == "2025-09-06"
    assert not dados["resultado_completo"]
    assert dados["camada"] == "firms_consulta_direta"
    assert dados["registros"] == [{"mes": "2025-09", "sensor_family": "MODIS", "deteccoes": 10}]
    assert len(dados["dias"]) == 5


def test_sensor_antes_do_inicio_mostra_dados_indisponiveis(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    monkeypatch.setattr(
        calendario,
        "obter_disponibilidade",
        lambda *_: {
            "VIIRS_SNPP_SP": (date(2012, 1, 20), date(2025, 12, 31)),
        },
    )
    resposta = TestClient(api.app).get(
        "/api/calendario", params={"inicio": "2010-01-01", "fim": "2010-01-02", "sensor": "VIIRS"}
    )
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["dias"] == []
    assert len(dados["disponibilidade"]) == 3
    assert not any(p["disponivel"] for p in dados["disponibilidade"])


def test_datas_futuras_e_regiao_ambigua_sao_explicadas(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    cliente = TestClient(api.app)
    amanha = (datetime.now(UTC).date() + timedelta(days=1)).isoformat()
    resposta = cliente.get("/api/calendario", params={"inicio": amanha, "fim": amanha})
    assert resposta.status_code == 400
    assert "futuras" in resposta.json()["detail"]
    resposta = cliente.get(
        "/api/calendario",
        params={"inicio": "2025-09-01", "fim": "2025-09-01", "regiao": "Amazonas"},
    )
    assert resposta.status_code == 404
    assert "país" in resposta.json()["detail"]
