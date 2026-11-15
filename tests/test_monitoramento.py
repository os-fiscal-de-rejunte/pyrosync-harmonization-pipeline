import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi import HTTPException

from backend import monitoramento


def test_recentes_priorizam_pontos_mais_novos_e_identificam_amostra(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    monkeypatch.setattr(
        monitoramento, "selecionar_area", lambda *args: ([(-50, -10, -40, 0)], None, "Brazil", None)
    )
    agora = datetime.now(UTC).replace(second=0, microsecond=0)
    antigo = agora - timedelta(hours=1)

    class Resposta:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield "latitude,longitude,acq_date,acq_time,satellite,confidence"
            for instante, latitude in [(antigo, "-7.1"), (agora, "-7.2"), (agora, "-7.2")]:
                yield f"{latitude},-44.1,{instante:%Y-%m-%d},{instante:%H%M},N,high"

    class Cliente:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream(self, *args):
            return Resposta()

    monkeypatch.setattr(monitoramento.httpx, "Client", Cliente)
    monkeypatch.setattr(monitoramento, "obter_disponibilidade", lambda *args: {
        fonte: (agora.date() - timedelta(days=10), agora.date()) for fonte, _ in monitoramento.FONTES
    })
    dados = monitoramento.consultar_recentes("Brazil", None, 3, {}, referencia=set())
    assert len(dados.novos) == 3
    assert dados.dados["total_disponibilizado"] == 8
    assert dados.total_novos == 8
    assert all(p["properties"]["observado_em_utc"].startswith(agora.strftime("%Y-%m-%dT%H:%M"))
               for p in dados.novos)
    assert "chave-de-teste" not in str(dados)
    linha_antiga = {"latitude": "-7.1", "longitude": "-44.1",
                    "acq_date": antigo.strftime("%Y-%m-%d"), "acq_time": antigo.strftime("%H%M"),
                    "satellite": "N", "confidence": "high"}
    observacao = monitoramento._observacao(linha_antiga, "MODIS_NRT", "MODIS", None,
                                           agora - timedelta(days=2), agora)
    referencia = dados.identidades - {observacao["properties"]["id"]}
    atrasado = monitoramento.consultar_recentes("Brazil", None, 3, {}, referencia=referencia)
    assert atrasado.total_novos == 1
    assert atrasado.novos[0]["properties"]["id"] == observacao["properties"]["id"]


def test_recentes_nao_confundem_falha_da_fonte_com_ausencia_de_focos(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    monkeypatch.setattr(
        monitoramento, "selecionar_area", lambda *args: ([(-50, -10, -40, 0)], None, "Brazil", None)
    )

    class Cliente:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream(self, *args):
            raise httpx.ConnectError("fonte indisponível")

    monkeypatch.setattr(monitoramento.httpx, "Client", Cliente)
    hoje = datetime.now(UTC).date()
    monkeypatch.setattr(monitoramento, "obter_disponibilidade", lambda *args: {
        fonte: (hoje - timedelta(days=10), hoje) for fonte, _ in monitoramento.FONTES
    })
    with pytest.raises(HTTPException) as erro:
        monitoramento.consultar_recentes("Brazil", None, 5, {})
    assert erro.value.status_code == 503


def test_mundo_usa_cobertura_global_e_ignora_satelite_sem_dados_atuais(monkeypatch):
    monitoramento._cache.clear()
    monkeypatch.setenv("FIRMS_MAP_KEY", "chave-de-teste")
    hoje = datetime.now(UTC).date()
    monkeypatch.setattr(monitoramento, "obter_disponibilidade", lambda *args: {
        "VIIRS_NOAA20_NRT": (hoje - timedelta(days=30), hoje),
        "VIIRS_SNPP_NRT": (hoje - timedelta(days=30), hoje - timedelta(days=5)),
    })
    urls = []

    class Resposta:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_lines(self):
            yield "latitude,longitude,acq_date,acq_time,satellite,confidence"
            yield f"-7.1,-44.1,{hoje.isoformat()},0000,N,high"

    class Cliente:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def stream(self, method, url):
            urls.append(url)
            return Resposta()

    monkeypatch.setattr(monitoramento.httpx, "Client", Cliente)
    resultado = monitoramento.consultar_recentes(None, None, 100, {}, set())
    assert len(urls) == 1 and "/VIIRS_NOAA20_NRT/world/2" in urls[0]
    assert resultado.dados["pais"] is None
    assert resultado.dados["fontes"] == ["VIIRS_NOAA20_NRT"]


def test_cache_reinicia_referencia_se_fontes_mudarem(monkeypatch):
    monitoramento._cache.clear()
    relogio = [1000.0]
    monkeypatch.setattr(monitoramento.time, "monotonic", lambda: relogio[0])

    def consultar(pais, regiao, limite, configuradas, referencia):
        fontes = ["MODIS"] if referencia is None else ["MODIS", "VIIRS"]
        return monitoramento.Varredura({"limite": limite, "fontes": fontes}, {"id"}, [], 0)

    monkeypatch.setattr(monitoramento, "consultar_recentes", consultar)
    inicial = monitoramento.recentes_em_cache(None, None, 100, {})
    relogio[0] += monitoramento.INTERVALO_CACHE + 1
    atual = monitoramento.recentes_em_cache(None, None, 100, {}, inicial["metadata"]["versao"])
    assert atual["metadata"]["referencia_reiniciada"] is True
    assert atual["features"] == []
    monitoramento._cache.clear()


def test_cache_compartilha_consultas_simultaneas(monkeypatch):
    monitoramento._cache.clear()
    chamadas = []
    barreira = threading.Barrier(2)

    def consultar(*args):
        chamadas.append(1)
        time.sleep(0.1)
        return monitoramento.Varredura({"limite": 500}, set(), [], 0)

    def executar():
        barreira.wait(timeout=2)
        return monitoramento.recentes_em_cache("Brazil", None, 500, {})

    monkeypatch.setattr(monitoramento, "consultar_recentes", consultar)
    with ThreadPoolExecutor(max_workers=2) as pool:
        resultados = list(pool.map(lambda _: executar(), range(2)))
    assert len(chamadas) == 1
    assert resultados[0] == resultados[1]
    monitoramento._cache.clear()


def test_novidades_sao_relativas_a_versao_sem_inventar_alerta_apos_reinicio(monkeypatch):
    monitoramento._cache.clear()
    relogio = [1000.0]
    monkeypatch.setattr(monitoramento.time, "monotonic", lambda: relogio[0])
    ponto = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-44, -7]},
             "properties": {"id": "novo", "observado_em_utc": "2025-01-01T12:00:00Z"}}

    def consultar(pais, regiao, limite, configuradas, referencia):
        if referencia is None:
            return monitoramento.Varredura({"limite": limite}, {"antigo"}, [], 0)
        return monitoramento.Varredura({"limite": limite}, {"antigo", "novo"}, [ponto], 1)

    monkeypatch.setattr(monitoramento, "consultar_recentes", consultar)
    inicial = monitoramento.recentes_em_cache("Brazil", None, 500, {})
    assert inicial["features"] == []
    relogio[0] += monitoramento.INTERVALO_CACHE + 1
    atual = monitoramento.recentes_em_cache("Brazil", None, 500, {}, inicial["metadata"]["versao"])
    assert atual["features"] == [ponto]
    assert atual["metadata"]["total_novos"] == 1
    nova_visita = monitoramento.recentes_em_cache("Brazil", None, 500, {})
    assert nova_visita["features"] == []
    reinicio = monitoramento.recentes_em_cache("Brazil", None, 500, {}, "versao-antiga")
    assert reinicio["features"] == [] and reinicio["metadata"]["referencia_reiniciada"]
    monitoramento._cache.clear()
