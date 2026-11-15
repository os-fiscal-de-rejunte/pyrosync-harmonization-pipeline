from datetime import date

import pytest
from fastapi import HTTPException

from backend import pontos_firms


def test_pontos_diretos_sao_limitados_e_identificados(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    monkeypatch.setattr(
        pontos_firms, "selecionar_area", lambda *a: ([(0, 0, 1, 1)], None, "Pais", None)
    )
    monkeypatch.setattr(pontos_firms, "obter_disponibilidade", lambda *a: {})
    monkeypatch.setattr(
        pontos_firms,
        "planejar",
        lambda *a: ([("VIIRS_NOAA20_SP", "VIIRS", date(2025, 1, 1), date(2025, 1, 1))], []),
    )

    class Resposta:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self):
            return iter(
                [
                    "latitude,longitude,acq_date,acq_time,confidence,frp",
                    "0.1,0.2,2025-01-01,0930,n,5",
                    "0.3,0.4,2025-01-01,0940,n,8",
                    "0.5,0.6,2025-01-01,0950,n,9",
                ]
            )

    class Cliente:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def stream(self, *a):
            return Resposta()

    monkeypatch.setattr(pontos_firms.httpx, "Client", Cliente)
    response = pontos_firms.consultar_pontos(
        date(2025, 1, 1), date(2025, 1, 1), "Pais", None, None, "VIIRS", 2, {}
    )
    assert len(response["features"]) == 2
    assert response["metadata"]["truncado"] is True
    assert response["metadata"]["camada"] == "firms_consulta_direta"
    assert response["features"][0]["properties"]["produto"] == "VIIRS_NOAA20_SP"
    assert "chave-de-teste" not in str(response)


def test_pontos_rejeitam_consulta_global_sem_filtro():
    with pytest.raises(HTTPException) as erro:
        pontos_firms.consultar_pontos(
            date(2025, 1, 1), date(2025, 1, 1), None, None, None, "VIIRS", 2, {}
        )
    assert erro.value.status_code == 400
