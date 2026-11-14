import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import h3
from fastapi.testclient import TestClient

import backend.api as api


def evento(latitude=-8.75, longitude=-45.5):
    return {
        "detection_sk": Decimal("17419780945612232033"),
        "region_id": "cerrado_matopiba",
        "acq_datetime_utc": datetime(2025, 9, 8, 4, 30, tzinfo=UTC),
        "latitude": latitude,
        "longitude": longitude,
        "sensor_familia": "MODIS",
    }


def test_focos_entrega_geojson_e_preserva_identificador(monkeypatch):
    monkeypatch.setattr(api, "percorrer", lambda sql, parametros: iter([evento()]))
    resposta = TestClient(api.app).get(
        "/api/focos", params={"inicio": "2025-09-08", "fim": "2025-09-08", "pais": "Brasil"}
    )
    assert resposta.status_code == 200
    item = resposta.json()["features"][0]
    assert item["geometry"]["coordinates"] == [-45.5, -8.75]
    assert item["properties"]["country"] == "Brazil"
    assert item["properties"]["detection_sk"] == "17419780945612232033"


def test_filtro_pais_nao_usa_apenas_retangulo(monkeypatch):
    monkeypatch.setattr(
        api, "percorrer", lambda sql, parametros: iter([evento(latitude=0, longitude=-60)])
    )
    resposta = TestClient(api.app).get(
        "/api/focos", params={"inicio": "2025-09-08", "fim": "2025-09-08", "pais": "France"}
    )
    assert resposta.status_code == 200
    assert resposta.json()["features"] == []


def test_celula_nao_observada_nao_vira_zero(monkeypatch):
    item = {
        "h3_index_res7": h3.latlng_to_cell(-8.75, -45.5, 7),
        "latitude": -8.75,
        "longitude": -45.5,
        "is_censored_unobserved": True,
        "total_detections_raw": 0,
        "sum_frp_raw_mw": 0.0,
        "sum_frp_harmonized_mw": 0.0,
    }
    monkeypatch.setattr(api, "percorrer", lambda sql, parametros: iter([item]))
    resposta = TestClient(api.app).get(
        "/api/celulas", params={"inicio": "2025-09-08", "fim": "2025-09-08"}
    )
    assert resposta.status_code == 200
    celula = resposta.json()["features"][0]
    assert celula["geometry"]["type"] == "Polygon"
    assert celula["properties"]["total_detections_raw"] is None


def test_focos_ignora_regioes_de_fixture_por_padrao():
    sql, parametros, _, _ = api.query_focos(
        "curated", date(2025, 9, 1), date(2025, 9, 2), None, None, None, None, None
    )
    assert "gold.fact_fire_detections" in sql
    assert "cerrado_mini" not in parametros[0]
    assert "cerrado_matopiba" in parametros[0]


def test_regiao_e_area_invalidas_sao_rejeitadas():
    cliente = TestClient(api.app)
    base = {"inicio": "2025-09-08", "fim": "2025-09-08"}
    assert cliente.get("/api/focos", params={**base, "regiao": "cerrado_mini"}).status_code == 404
    assert cliente.get("/api/focos", params={**base, "area": "inválida"}).status_code == 400


def test_previsao_valida_respeita_modelo_e_expiracao(monkeypatch, tmp_path):
    monkeypatch.delenv("PYRO_MODEL_URL", raising=False)
    monkeypatch.setenv("PYRO_DATA_ROOT", str(tmp_path))
    pasta = tmp_path / "modelo" / "modelo" / "artefatos" / "evolucao_grade"
    pasta.mkdir(parents=True)
    pesos = b"pesos existentes"
    (pasta / "modelo_grade.joblib").write_bytes(pesos)
    agora = datetime.now(UTC)
    resultado = {
        "fim_previsto_utc": (agora + timedelta(days=1)).isoformat(),
        "inicio_previsto_utc": agora.isoformat(),
        "emitido_em_utc": (agora - timedelta(hours=1)).isoformat(),
        "sha256_modelo": hashlib.sha256(pesos).hexdigest(),
        "status": "experimental_nao_operacional",
        "interpretacao": "probabilidade condicional",
        "celulas": [
            {"celula_id": "A", "limites": [-46, -10, -45, -9], "probabilidade_condicional": 0.5}
        ],
    }
    arquivo = pasta / "previsao_atual.json"
    arquivo.write_text(json.dumps(resultado), encoding="utf-8")
    cliente = TestClient(api.app)
    resposta = cliente.get("/api/previsao")
    assert resposta.status_code == 200
    assert resposta.json()["features"][0]["properties"]["celula_id"] == "A"
    resultado["fim_previsto_utc"] = (agora - timedelta(seconds=1)).isoformat()
    arquivo.write_text(json.dumps(resultado), encoding="utf-8")
    assert cliente.get("/api/previsao").status_code == 503
    resultado["fim_previsto_utc"] = (agora + timedelta(days=1)).isoformat()
    resultado["sha256_modelo"] = "incorreto"
    arquivo.write_text(json.dumps(resultado), encoding="utf-8")
    assert cliente.get("/api/previsao").status_code == 503
