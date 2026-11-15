import calendar
import json
import math
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi import HTTPException
from shapely.geometry import box

from backend.calendario import selecionar_area
from backend.modelo_trava import TRAVA_MODELO

RAIZ = Path(__file__).resolve().parent.parent
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
UNIDADES = {"T2M": "C", "RH2M": "%", "PRECTOTCORR": "mm/day", "WS10M": "m/s", "GWETROOT": "1"}
TOTAL_CELULAS = 1440 * 720
_cache = {}
_cache_trava = threading.Lock()
_power_trava = threading.BoundedSemaphore(2)
_previsoes_trava = threading.BoundedSemaphore(1)


def listar_celulas(limites, geometria, limite, cursor):
    faixas = []
    for oeste, sul, leste, norte in limites:
        x0 = max(0, math.floor((oeste + 180) * 4))
        x1 = min(1439, math.ceil((leste + 180) * 4) - 1)
        y0 = max(0, math.floor((sul + 90) * 4))
        y1 = min(719, math.ceil((norte + 90) * 4) - 1)
        faixas.append((x0, y0, x1, y1))
    celulas = []
    for linha in range(
        max(min(f[1] for f in faixas), cursor // 1440), max(f[3] for f in faixas) + 1
    ):
        colunas = set()
        for x0, y0, x1, y1 in faixas:
            if y0 <= linha <= y1:
                colunas.update(range(x0, x1 + 1))
        for coluna in sorted(colunas):
            indice = linha * 1440 + coluna
            if indice < cursor:
                continue
            oeste, sul = coluna / 4 - 180, linha / 4 - 90
            quadrado = box(oeste, sul, oeste + 0.25, sul + 0.25)
            if geometria is not None and (
                not geometria.intersects(quadrado) or geometria.intersection(quadrado).area <= 0
            ):
                continue
            if len(celulas) == limite:
                return celulas, indice
            celulas.append(
                {
                    "id": f"global_{linha}_{coluna}",
                    "latitude": sul + 0.125,
                    "longitude": oeste + 0.125,
                    "limites": [oeste, sul, oeste + 0.25, sul + 0.25],
                }
            )
    return celulas, None


def posicao_power(latitude, longitude):
    return math.floor(latitude / 0.5 + 0.5) * 0.5, math.floor(longitude / 0.625 + 0.5) * 0.625


def medias_climaticas(corpo, inicio, fim):
    header = corpo.get("header", {})
    if (
        header.get("time_standard") != "UTC"
        or header.get("start") != inicio.strftime("%Y%m%d")
        or header.get("end") != fim.strftime("%Y%m%d")
    ):
        raise ValueError("Período climático inválido.")
    valores = corpo.get("properties", {}).get("parameter", {})
    if set(valores) != set(UNIDADES):
        raise ValueError("Variáveis climáticas incompletas.")
    dias = [(inicio + timedelta(days=i)).strftime("%Y%m%d") for i in range(8)]
    ausente = header.get("fill_value", -999)
    resultado = {}
    for nome, unidade in UNIDADES.items():
        if corpo.get("parameters", {}).get(nome, {}).get("units") != unidade:
            raise ValueError("Unidade climática inesperada.")
        numeros = []
        for dia in dias:
            valor = valores[nome].get(dia)
            if valor is None or valor == ausente:
                return None
            valor = float(valor)
            if not math.isfinite(valor):
                return None
            numeros.append(valor)
        resultado["clima_" + nome] = sum(numeros) if nome == "PRECTOTCORR" else sum(numeros) / 8
    return resultado


def consultar_power(cliente, latitude, longitude, inicio, fim):
    chave = (latitude, longitude, inicio, fim)
    with _cache_trava:
        registro = _cache.get(chave)
        if registro and registro[0] > time.monotonic():
            return registro[1]
    parametros = {
        "parameters": ",".join(UNIDADES),
        "community": "AG",
        "latitude": latitude,
        "longitude": longitude,
        "start": inicio.strftime("%Y%m%d"),
        "end": fim.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "UTC",
    }
    try:
        with _power_trava:
            resposta = cliente.get(POWER, params=parametros)
        resposta.raise_for_status()
        corpo = resposta.json()
        coordenadas = corpo.get("geometry", {}).get("coordinates", [])
        if (
            len(coordenadas) < 2
            or abs(coordenadas[0] - longitude) > 0.001
            or abs(coordenadas[1] - latitude) > 0.001
        ):
            raise ValueError("Coordenadas climáticas divergentes.")
        dados = medias_climaticas(corpo, inicio, fim)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    if dados is not None:
        with _cache_trava:
            if len(_cache) >= 512:
                _cache.pop(next(iter(_cache)))
            _cache[chave] = (time.monotonic() + 21600, dados)
    return dados


def executar_modelo(entradas):
    python = os.environ.get("PYRO_MODEL_PYTHON", str(RAIZ / ".model-venv" / "bin" / "python"))
    if not TRAVA_MODELO.acquire(blocking=False):
        raise HTTPException(503, "Modelo em atualização. Tente novamente em alguns minutos.")
    try:
        ambiente = os.environ.copy()
        ambiente.update(
            {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        processo = subprocess.run(
            [python, str(RAIZ / "backend" / "inferir_global.py")],
            input=json.dumps(entradas, allow_nan=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=ambiente,
            timeout=50,
            check=True,
        )
        resultado = json.loads(processo.stdout)
        if len(resultado["valores"]) != len(entradas):
            raise ValueError("Quantidade de previsões incompatível.")
        return resultado
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Não foi possível executar o modelo preditivo.") from None
    finally:
        TRAVA_MODELO.release()


def _prever(pais, area, regiao, limite, cursor, regioes_configuradas):
    limites, geometria, nome_pais, nome_regiao = selecionar_area(
        area, pais, regiao, regioes_configuradas
    )
    cursor_solicitado = cursor
    cursor_aplicado = cursor or 0
    aviso_paginacao = None
    if cursor_aplicado >= TOTAL_CELULAS:
        cursor_aplicado = 0
        aviso_paginacao = (
            "O cursor informado está fora da grade. A consulta foi reiniciada na primeira página."
        )
    celulas, proximo = listar_celulas(limites, geometria, limite, cursor_aplicado)
    if not celulas and cursor_aplicado:
        celulas, proximo = listar_celulas(limites, geometria, limite, 0)
        if celulas:
            cursor_aplicado = 0
            aviso_paginacao = (
                "Não havia células para este cursor na seleção. "
                "A consulta foi reiniciada na primeira página."
            )
    hoje = datetime.now(UTC).date()
    alvo = hoje + timedelta(days=1)
    inicio_clima, fim_clima = alvo - timedelta(days=10), alvo - timedelta(days=3)
    posicoes = {posicao_power(c["latitude"], c["longitude"]) for c in celulas}
    clima = {}
    with (
        httpx.Client(timeout=httpx.Timeout(12, connect=8)) as cliente,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        tarefas = {
            executor.submit(consultar_power, cliente, lat, lon, inicio_clima, fim_clima): (lat, lon)
            for lat, lon in posicoes
        }
        for tarefa in as_completed(tarefas):
            clima[tarefas[tarefa]] = tarefa.result()
    angulo = (
        2 * math.pi * (alvo.timetuple().tm_yday - 1) / (366 if calendar.isleap(alvo.year) else 365)
    )
    entradas, indices = [], []
    for indice, celula in enumerate(celulas):
        ponto = posicao_power(celula["latitude"], celula["longitude"])
        if clima.get(ponto) is None:
            continue
        entradas.append(
            {
                "latitude": celula["latitude"],
                "longitude": celula["longitude"],
                "dia_seno": math.sin(angulo),
                "dia_cosseno": math.cos(angulo),
                **clima[ponto],
            }
        )
        indices.append(indice)
    resultado = executar_modelo(entradas) if entradas else None
    valores = dict(zip(indices, resultado["valores"], strict=True)) if resultado else {}
    feicoes = []
    for indice, celula in enumerate(celulas):
        oeste, sul, leste, norte = celula["limites"]
        ponto = posicao_power(celula["latitude"], celula["longitude"])
        feicoes.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[oeste, sul], [leste, sul], [leste, norte], [oeste, norte], [oeste, sul]]
                    ],
                },
                "properties": {
                    "celula_id": celula["id"],
                    "latitude": celula["latitude"],
                    "longitude": celula["longitude"],
                    "status": "experimental_nao_validado"
                    if indice in valores
                    else "dados_insuficientes",
                    "motivo": None
                    if indice in valores
                    else "Dados climáticos necessários ausentes ou indisponíveis.",
                    "probabilidade_condicional": valores.get(indice),
                    "clima_power": clima.get(ponto),
                    "coordenadas_power": [ponto[1], ponto[0]],
                },
            }
        )
    status = "experimental_nao_operacional"
    if not celulas:
        status = "sem_celulas"
    elif not valores:
        status = "dados_insuficientes"
    return {
        "type": "FeatureCollection",
        "features": feicoes,
        "status": status,
        "pais": nome_pais,
        "regiao": nome_regiao,
        "emitido_em_utc": datetime.now(UTC).isoformat(),
        "inicio_previsto_utc": alvo.isoformat() + "T00:00:00Z",
        "fim_previsto_utc": (alvo + timedelta(days=1)).isoformat() + "T00:00:00Z",
        "inicio_clima_utc": inicio_clima.isoformat(),
        "fim_clima_utc": fim_clima.isoformat(),
        "fonte_clima": "NASA POWER",
        "modo_modelo": "somente_clima",
        "calibrado": resultado["calibrado"] if resultado else None,
        "avaliacao_espacial_no_piloto": resultado["avaliacao_espacial_no_piloto"]
        if resultado
        else None,
        "avaliacao_global_independente": resultado.get("avaliacao_global_independente")
        if resultado
        else None,
        "sha256_modelo": resultado["sha256_modelo"] if resultado else None,
        "cursor_solicitado": cursor_solicitado,
        "cursor_aplicado": cursor_aplicado,
        "cursor_reiniciado": aviso_paginacao is not None,
        "aviso_paginacao": aviso_paginacao,
        "proximo_cursor": proximo,
        "interpretacao": "Saída do modelo para a chance condicional de detectar ao menos um "
        "pixel VIIRS NOAA-20 na célula de 0,25 grau, caso a máscara futura seja "
        "integralmente classificada.",
        "aviso": "Extrapolação experimental: modelo treinado e testado apenas em uma parte "
        "do MATOPIBA; "
        "não há validação ou calibração para regiões fora do piloto. "
        "Usa somente clima e não comprova "
        "a chance real de incêndio. Não serve para alertas ou decisões operacionais. "
        "Cada polígono é uma célula inteira que intersecta a região, não uma probabilidade "
        "da região inteira.",
    }


def prever(pais, area, regiao, limite, cursor, regioes_configuradas):
    if not _previsoes_trava.acquire(blocking=False):
        raise HTTPException(429, "Limite de previsões simultâneas atingido. Tente novamente.")
    try:
        return _prever(pais, area, regiao, limite, cursor, regioes_configuradas)
    finally:
        _previsoes_trava.release()
