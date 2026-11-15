import csv
import hashlib
import heapq
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
from fastapi import HTTPException
from shapely import intersects_xy

from backend.calendario import URL, obter_disponibilidade, selecionar_area

FONTES = (
    ("MODIS_NRT", "MODIS"),
    ("VIIRS_SNPP_NRT", "VIIRS"),
    ("VIIRS_NOAA20_NRT", "VIIRS"),
    ("VIIRS_NOAA21_NRT", "VIIRS"),
)
INTERVALO_CACHE = 300
_cache = OrderedDict()
_em_andamento = {}
_trava = threading.Lock()
_conexoes = threading.BoundedSemaphore(2)


@dataclass
class Varredura:
    dados: dict
    identidades: set[str]
    novos: list[dict]
    total_novos: int


def _observacao(linha, fonte, familia, geometria, inicio, agora):
    try:
        latitude = float(linha["latitude"])
        longitude = float(linha["longitude"])
        hora = str(linha["acq_time"]).strip().zfill(4)
        if len(hora) != 4 or not hora.isdigit():
            return None
        instante = datetime.strptime(linha["acq_date"] + hora, "%Y-%m-%d%H%M").replace(tzinfo=UTC)
    except (ValueError, KeyError, TypeError):
        return None
    if (not math.isfinite(latitude) or not math.isfinite(longitude)
            or not -90 <= latitude <= 90 or not -180 <= longitude <= 180
            or instante < inicio or instante > agora + timedelta(minutes=10)):
        return None
    if geometria is not None and not intersects_xy(geometria, longitude, latitude):
        return None
    satelite = linha.get("satellite", "")
    identidade = f"{fonte}|{satelite}|{instante.isoformat()}|{latitude:.5f}|{longitude:.5f}"
    identificador = hashlib.sha256(identidade.encode("utf-8")).hexdigest()[:24]
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
        "properties": {
            "id": identificador,
            "observado_em_utc": instante.isoformat().replace("+00:00", "Z"),
            "sensor_family": familia,
            "produto": fonte,
            "satelite": satelite,
            "confianca": linha.get("confidence"),
        },
    }


def consultar_recentes(pais, regiao, limite, regioes_configuradas, referencia=None):
    chave = os.environ.get("FIRMS_MAP_KEY")
    if not chave:
        raise HTTPException(503, "A chave da NASA FIRMS não está configurada.")
    if pais or regiao:
        limites, geometria, nome_pais, nome_regiao = selecionar_area(
            None, pais, regiao, regioes_configuradas
        )
        areas = [",".join(format(valor, ".10g") for valor in caixa) for caixa in limites]
    else:
        areas, geometria, nome_pais, nome_regiao = ["world"], None, None, None
    agora = datetime.now(UTC)
    inicio = (agora - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    novos = []
    total_novos = 0
    identidades = set()
    try:
        with httpx.Client(timeout=httpx.Timeout(45, connect=15)) as cliente:
            disponibilidade = obter_disponibilidade(chave, cliente)
            fontes = [(fonte, familia) for fonte, familia in FONTES
                      if fonte in disponibilidade and disponibilidade[fonte][0] <= agora.date()
                      and disponibilidade[fonte][1] >= inicio.date()]
            if not fontes:
                raise ValueError("Nenhuma fonte atual disponível")
            for fonte, familia in fontes:
                for area in areas:
                    url = f"{URL}/area/csv/{chave}/{fonte}/{area}/2"
                    with cliente.stream("GET", url) as resposta:
                        resposta.raise_for_status()
                        leitor = csv.DictReader(resposta.iter_lines())
                        if not {"acq_date", "acq_time", "latitude", "longitude"}.issubset(
                            leitor.fieldnames or []
                        ):
                            raise ValueError("Resposta FIRMS inválida")
                        for linha in leitor:
                            feature = _observacao(linha, fonte, familia, geometria, inicio, agora)
                            if feature is None:
                                continue
                            propriedades = feature["properties"]
                            identidade = propriedades["id"]
                            if identidade in identidades:
                                continue
                            identidades.add(identidade)
                            if referencia is not None and identidade not in referencia:
                                total_novos += 1
                                item = (propriedades["observado_em_utc"], identidade, feature)
                                if len(novos) < limite:
                                    heapq.heappush(novos, item)
                                elif item[:2] > novos[0][:2]:
                                    heapq.heapreplace(novos, item)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(
            503, "Não foi possível atualizar as observações da NASA FIRMS."
        ) from None
    return Varredura(
        dados={
            "pais": nome_pais,
            "regiao": nome_regiao,
            "inicio_janela_utc": inicio.isoformat().replace("+00:00", "Z"),
            "consultado_em_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "total_disponibilizado": len(identidades),
            "limite": limite,
            "fontes": [fonte for fonte, _ in fontes],
            "camada": "firms_nrt_direta",
        },
        identidades=identidades,
        novos=[item[2] for item in sorted(novos, reverse=True)],
        total_novos=total_novos,
    )


def _resposta(entrada, depois):
    versao = entrada["versao"]
    cursor = depois
    encontrados = []
    total_novos = 0
    truncado = False
    if cursor:
        for passo in entrada["historico"]:
            if passo["antes"] == cursor:
                encontrados.extend(passo["novos"])
                total_novos += passo["total"]
                truncado = truncado or passo["total"] > len(passo["novos"])
                cursor = passo["depois"]
    reiniciada = bool(depois and cursor != versao)
    if reiniciada:
        encontrados = []
        total_novos = 0
        truncado = False
    unicos = {item["properties"]["id"]: item for item in encontrados}
    ordenados = sorted(unicos.values(), key=lambda item: (
        item["properties"]["observado_em_utc"], item["properties"]["id"]
    ), reverse=True)
    limite = entrada["dados"]["limite"]
    return {
        "type": "FeatureCollection",
        "features": ordenados[:limite],
        "metadata": {
            **entrada["dados"],
            "versao": versao,
            "referencia_reiniciada": reiniciada,
            "total_novos": total_novos,
            "novos_truncados": truncado or len(ordenados) > limite,
        },
    }


def recentes_em_cache(pais, regiao, limite, regioes_configuradas, depois=None):
    chave = ((pais or "").casefold().strip(), (regiao or "").casefold().strip(), limite)
    with _trava:
        item = _cache.get(chave)
        if item and item["expira"] > time.monotonic():
            _cache.move_to_end(chave)
            return _resposta(item, depois)
        evento = _em_andamento.get(chave)
        primeiro = evento is None
        if primeiro:
            evento = threading.Event()
            _em_andamento[chave] = evento
    if not primeiro:
        if not evento.wait(timeout=90):
            raise HTTPException(503, "A consulta às observações ainda está em andamento.")
        with _trava:
            item = _cache.get(chave)
            if item and item["expira"] > time.monotonic():
                return _resposta(item, depois)
        raise HTTPException(503, "Não foi possível atualizar as observações da NASA FIRMS.")
    try:
        if not _conexoes.acquire(timeout=5):
            raise HTTPException(503, "O monitoramento está ocupado. Tente novamente em instantes.")
        try:
            referencia = item["identidades"] if item else None
            resultado = consultar_recentes(pais, regiao, limite, regioes_configuradas, referencia)
        finally:
            _conexoes.release()
        with _trava:
            versao = uuid4().hex
            historico = list(item["historico"]) if item else []
            if item and item["dados"].get("fontes") == resultado.dados.get("fontes"):
                historico.append({"antes": item["versao"], "depois": versao,
                                  "novos": resultado.novos, "total": resultado.total_novos})
            elif item:
                historico = []
            entrada = {"expira": time.monotonic() + INTERVALO_CACHE, "dados": resultado.dados,
                       "identidades": resultado.identidades, "versao": versao,
                       "historico": historico[-6:]}
            _cache[chave] = entrada
            _cache.move_to_end(chave)
            while len(_cache) > 4:
                _cache.popitem(last=False)
            return _resposta(entrada, depois)
    finally:
        with _trava:
            _em_andamento.pop(chave, None)
            evento.set()
