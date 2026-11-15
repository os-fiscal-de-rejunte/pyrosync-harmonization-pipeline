import csv
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta

import httpx
from fastapi import HTTPException
from shapely import intersects_xy, make_valid, prepare
from shapely.geometry import box
from shapely.ops import unary_union

from backend.geografia import paises_detalhados, regioes_administrativas

URL = "https://firms.modaps.eosdis.nasa.gov/api"
SENSORES = {
    "MODIS": ("MODIS",),
    "VIIRS": ("VIIRS_SNPP", "VIIRS_NOAA20", "VIIRS_NOAA21"),
}
_disponibilidade = {}
_disponibilidade_ate = 0.0
_trava = threading.Lock()
logging.getLogger("httpx").setLevel(logging.WARNING)


def selecionar_area(area, pais, regiao, regioes_configuradas):
    if area:
        try:
            valores = tuple(float(valor) for valor in area.split(","))
        except ValueError:
            raise HTTPException(400, "A área deve ser oeste,sul,leste,norte.") from None
        if len(valores) != 4:
            raise HTTPException(400, "A área deve ser oeste,sul,leste,norte.")
        oeste, sul, leste, norte = valores
        if (
            not (-180 <= oeste <= 180 and -180 <= leste <= 180 and -90 <= sul < norte <= 90)
            or oeste == leste
        ):
            raise HTTPException(400, "Coordenadas da área inválidas.")
        caixas = (
            [box(oeste, sul, leste, norte)]
            if oeste < leste
            else [box(oeste, sul, 180, norte), box(-180, sul, leste, norte)]
        )
    else:
        caixas = [box(-180, -90, 180, 90)]

    nome_pais = None
    geometria_pais = None
    if pais:
        try:
            nome_pais, geometria_pais = paises_detalhados().obter(pais)
        except ValueError:
            raise HTTPException(404, "País não encontrado.") from None
        if not geometria_pais.is_valid:
            geometria_pais = make_valid(geometria_pais)

    nome_regiao = None
    geometria_regiao = None
    if regiao:
        if regiao in regioes_configuradas:
            item = regioes_configuradas[regiao]
            limites = item["bbox"]
            nome_regiao = item["display_name"]
            geometria_regiao = box(
                limites["west"], limites["south"], limites["east"], limites["north"]
            )
        else:
            try:
                nome_regiao, _, geometria_regiao = regioes_administrativas().obter(
                    regiao, nome_pais
                )
            except ValueError as exc:
                raise HTTPException(404, str(exc)) from None
        if not geometria_regiao.is_valid:
            geometria_regiao = make_valid(geometria_regiao)

    partes = []
    for caixa in caixas:
        parte = caixa
        if geometria_pais is not None:
            parte = parte.intersection(geometria_pais)
        if geometria_regiao is not None:
            parte = parte.intersection(geometria_regiao)
        if not parte.is_empty and parte.area > 0:
            partes.append(parte)
    if not partes:
        raise HTTPException(400, "A área, o país e a região informados não se sobrepõem.")
    geometria = unary_union(partes) if (pais or regiao or len(caixas) > 1) else None
    if geometria is not None:
        prepare(geometria)
    return [parte.bounds for parte in partes], geometria, nome_pais, nome_regiao


def obter_disponibilidade(chave, cliente):
    global _disponibilidade, _disponibilidade_ate
    with _trava:
        if _disponibilidade and time.monotonic() < _disponibilidade_ate:
            return _disponibilidade.copy()
        try:
            resposta = cliente.get(f"{URL}/data_availability/csv/{chave}/all")
            resposta.raise_for_status()
            linhas = csv.DictReader(resposta.text.splitlines())
            if not {"data_id", "min_date", "max_date"}.issubset(linhas.fieldnames or []):
                raise ValueError("Disponibilidade inválida")
            dados = {
                linha["data_id"]: (
                    date.fromisoformat(linha["min_date"]),
                    date.fromisoformat(linha["max_date"]),
                )
                for linha in linhas
                if linha.get("data_id") and linha.get("min_date") and linha.get("max_date")
            }
            if not dados:
                raise ValueError("Disponibilidade vazia")
        except (httpx.HTTPError, ValueError, KeyError):
            raise HTTPException(
                503, "Não foi possível verificar a disponibilidade dos dados na NASA."
            ) from None
        _disponibilidade = dados
        _disponibilidade_ate = time.monotonic() + 900
        return dados.copy()


def planejar(inicio, fim, sensor, processamento, disponibilidade):
    consultas = []
    periodos = []
    familias = [sensor] if sensor else list(SENSORES)
    for familia in familias:
        for instrumento in SENSORES[familia]:
            atual = inicio
            while atual <= fim:
                fontes = (
                    [f"{instrumento}_{processamento}"]
                    if processamento
                    else [f"{instrumento}_SP", f"{instrumento}_NRT"]
                )
                fonte = next(
                    (
                        f
                        for f in fontes
                        if f in disponibilidade
                        and disponibilidade[f][0] <= atual <= disponibilidade[f][1]
                    ),
                    None,
                )
                ultimo = atual
                while ultimo < fim and (ultimo - atual).days < 4:
                    proximo = ultimo + timedelta(days=1)
                    escolha = next(
                        (
                            f
                            for f in fontes
                            if f in disponibilidade
                            and disponibilidade[f][0] <= proximo <= disponibilidade[f][1]
                        ),
                        None,
                    )
                    if escolha != fonte:
                        break
                    ultimo = proximo
                periodos.append(
                    {
                        "instrumento": instrumento,
                        "produto": fonte,
                        "inicio": atual.isoformat(),
                        "fim": ultimo.isoformat(),
                        "disponivel": fonte is not None,
                    }
                )
                if fonte:
                    consultas.append((fonte, familia, atual, ultimo))
                atual = ultimo + timedelta(days=1)
    return consultas, periodos


def consultar_bloco(cliente, chave, fonte, familia, inicio, fim, limites, geometria):
    area = ",".join(format(valor, ".10g") for valor in limites)
    dias = (fim - inicio).days + 1
    url = f"{URL}/area/csv/{chave}/{fonte}/{area}/{dias}/{inicio.isoformat()}"
    contagens = Counter()

    def acumular(lote):
        if not lote:
            return
        if geometria is None:
            contagens.update(linha[0] for linha in lote)
        else:
            mascara = intersects_xy(
                geometria, [linha[1] for linha in lote], [linha[2] for linha in lote]
            )
            contagens.update(
                linha[0] for linha, dentro in zip(lote, mascara, strict=True) if dentro
            )

    try:
        with cliente.stream("GET", url) as resposta:
            resposta.raise_for_status()
            leitor = csv.DictReader(resposta.iter_lines())
            if not {"acq_date", "longitude", "latitude"}.issubset(leitor.fieldnames or []):
                raise ValueError("Resposta FIRMS inválida")
            lote = []
            for linha in leitor:
                dia = date.fromisoformat(linha["acq_date"])
                if inicio <= dia <= fim:
                    lote.append(
                        (dia.isoformat(), float(linha["longitude"]), float(linha["latitude"]))
                    )
                if len(lote) >= 5000:
                    acumular(lote)
                    lote.clear()
            acumular(lote)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(
            503,
            "A consulta à NASA falhou ou excedeu o tempo limite. Tente uma área ou período menor.",
        ) from None
    return {(dia, familia): quantidade for dia, quantidade in contagens.items()}


def consultar(
    inicio, fim, pais, area, regiao, sensor, processamento, camada, max_dias, regioes_configuradas
):
    if fim < inicio:
        raise HTTPException(400, "A data final deve ser igual ou posterior à inicial.")
    if fim > datetime.now(UTC).date():
        raise HTTPException(400, "Datas futuras ainda não possuem observações de satélite.")
    chave = os.environ.get("FIRMS_MAP_KEY")
    if not chave:
        raise HTTPException(503, "A chave da NASA FIRMS não está configurada.")
    limites, geometria, nome_pais, nome_regiao = selecionar_area(
        area, pais, regiao, regioes_configuradas
    )
    fim_pagina = min(fim, inicio + timedelta(days=max_dias - 1))
    proximo = (fim_pagina + timedelta(days=1)).isoformat() if fim_pagina < fim else None
    timeout = httpx.Timeout(45, connect=15)
    with httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=4)) as cliente:
        disponibilidade = obter_disponibilidade(chave, cliente)
        consultas, periodos = planejar(inicio, fim_pagina, sensor, processamento, disponibilidade)
        contagens = Counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            tarefas = [
                executor.submit(
                    consultar_bloco, cliente, chave, fonte, familia, de, ate, caixa, geometria
                )
                for fonte, familia, de, ate in consultas
                for caixa in limites
            ]
            for tarefa in as_completed(tarefas):
                contagens.update(tarefa.result())
    mensal = Counter()
    dias = []
    for (dia, familia), quantidade in sorted(contagens.items()):
        dias.append({"data": dia, "sensor_family": familia, "deteccoes": quantidade})
        mensal[(dia[:7], familia)] += quantidade
    return {
        "inicio": inicio.isoformat(),
        "fim": fim.isoformat(),
        "fim_consultado": fim_pagina.isoformat(),
        "proximo_inicio": proximo,
        "resultado_completo": proximo is None,
        "pais": nome_pais,
        "regiao": nome_regiao,
        "fonte": "NASA FIRMS - consulta direta",
        "camada": "firms_consulta_direta",
        "camada_solicitada": camada,
        "registros": [
            {"mes": mes, "sensor_family": familia, "deteccoes": quantidade}
            for (mes, familia), quantidade in sorted(mensal.items())
        ],
        "dias": dias,
        "disponibilidade": periodos,
        "aviso": "Dados FIRMS consultados diretamente, sem gravação ou harmonização no banco. "
        "Continue por proximo_inicio quando houver mais páginas. "
        "Detecções são registros de satélite, "
        "não incêndios independentes; ausência de registros não comprova ausência de fogo.",
    }
