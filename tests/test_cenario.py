import pytest
from fastapi import HTTPException

from backend import cenario


def exemplo():
    return {"inicio_previsto_utc": "2026-11-16T00:00:00Z", "features": [{"properties": {
        "celula_id": "global_225_505", "latitude": -33.625, "longitude": -53.625,
        "probabilidade_condicional": 0.04,
        "clima_power": {"clima_T2M": 20.0, "clima_RH2M": 60.0, "clima_PRECTOTCORR": 2.0,
                        "clima_WS10M": 4.0, "clima_GWETROOT": 0.3},
    }}]}


def test_cenario_mantem_base_e_altera_apenas_campos_pedidos(monkeypatch):
    monkeypatch.setattr(cenario, "prever", lambda *args: exemplo())
    capturado = []
    def modelo(entradas):
        capturado.extend(entradas)
        return {"valores": [0.04, 0.07], "calibrado": False}
    monkeypatch.setattr(cenario, "executar_modelo", modelo)
    result = cenario.calcular_cenario("Brasil", None, "global_225_505", 2, -5, 1, {})
    assert result["baseline"] == 0.04 and result["scenario"] == 0.07
    assert capturado[0]["clima_T2M"] == 20 and capturado[1]["clima_T2M"] == 22
    assert capturado[1]["clima_RH2M"] == 55 and capturado[1]["clima_WS10M"] == 5
    assert capturado[0]["clima_PRECTOTCORR"] == capturado[1]["clima_PRECTOTCORR"]


def test_cenario_recusa_celula_fora_do_territorio(monkeypatch):
    monkeypatch.setattr(cenario, "prever", lambda *args: exemplo())
    with pytest.raises(HTTPException) as erro:
        cenario.calcular_cenario("Brasil", None, "global_226_505", 0, 0, 0, {})
    assert erro.value.status_code == 400


def test_cenario_recusa_clima_impossivel(monkeypatch):
    dados = exemplo()
    dados["features"][0]["properties"]["clima_power"]["clima_RH2M"] = 95
    monkeypatch.setattr(cenario, "prever", lambda *args: dados)
    with pytest.raises(HTTPException) as erro:
        cenario.calcular_cenario("Brasil", None, "global_225_505", 0, 10, 0, {})
    assert erro.value.status_code == 400
