import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from dotenv import dotenv_values

from avaliacao.comum import (
    PASTA,
    RAIZ,
    dias,
    grade,
    hash_arquivo,
    ler_config,
    posicao_power,
    salvar_json,
)

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
UNIDADES = {"T2M": "C", "RH2M": "%", "PRECTOTCORR": "mm/day", "WS10M": "m/s", "GWETROOT": "1"}
PADRAO = re.compile(r"^VJ114A1\.A(\d{7})\.(h\d{2}v\d{2})\.002\.\d{13}\.h5$")
MAGIC = b"\x89HDF\r\n\x1a\n"


def limitar(segundos):
    trava = threading.Lock()
    ultimo = [0.0]

    def aguardar():
        with trava:
            atraso = segundos - (time.monotonic() - ultimo[0])
            if atraso > 0:
                time.sleep(atraso)
            ultimo[0] = time.monotonic()

    return aguardar


def preparar_grade(config, codigos=None):
    areas = [a for a in config["areas"] if not codigos or a["codigo"] in codigos]
    if not areas or codigos and set(codigos) != {a["codigo"] for a in areas}:
        raise ValueError("Código de país não incluído no protocolo.")
    return pd.DataFrame([celula for area in areas for celula in grade(area)])


def catalogo(area, intervalo):
    caminho = PASTA / "catalogos" / f"{area['codigo']}_{intervalo['inicio']}.json"
    parametros = {
        "short_name": "VJ114A1",
        "version": "002",
        "bounding_box": ",".join(map(str, area["area"])),
        "temporal": f"{intervalo['inicio']}T00:00:00Z,{intervalo['fim']}T23:59:59Z",
        "page_size": 200,
        "sort_key": "start_date",
    }
    if caminho.exists():
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        if dados.get("codigo") != area["codigo"] or dados.get("parametros") != parametros:
            raise ValueError("Catálogo armazenado pertence a outro recorte ou intervalo.")
        return dados
    resposta = requests.get(CMR, params=parametros, timeout=60)
    resposta.raise_for_status()
    entradas = resposta.json()["feed"]["entry"]
    if int(resposta.headers.get("CMR-Hits", len(entradas))) != len(entradas):
        raise ValueError("Catálogo truncado.")
    itens = []
    for entrada in entradas:
        links = [
            x.get("href", "")
            for x in entrada.get("links", [])
            if x.get("href", "").endswith(".h5")
            and urlparse(x.get("href", "")).netloc == "data.lpdaac.earthdatacloud.nasa.gov"
        ]
        if len(links) != 1:
            raise ValueError("Link de grânulo ausente ou ambíguo.")
        endereco = urlparse(links[0])
        nome = Path(endereco.path).name
        achado = PADRAO.fullmatch(nome)
        if (
            not achado
            or nome != entrada["title"] + ".h5"
            or endereco.scheme != "https"
            or not endereco.path.startswith("/lp-prod-protected/VJ114A1.002/")
        ):
            raise ValueError("Endereço de grânulo inválido.")
        itens.append(
            {
                "nome": nome,
                "tile": achado.group(2),
                "url": links[0],
                "inicio_utc": entrada.get("time_start"),
                "fim_utc": entrada.get("time_end"),
                "tamanho_cmr_mb": entrada.get("granule_size"),
            }
        )
    if len({x["nome"] for x in itens}) != len(itens):
        raise ValueError("Grânulos duplicados no catálogo.")
    resultado = {
        "codigo": area["codigo"],
        "intervalo": intervalo,
        "parametros": parametros,
        "granulos": itens,
    }
    salvar_json(caminho, resultado)
    return resultado


def validar_power(corpo, lat, lon, inicio, fim):
    header = corpo.get("header", {})
    coordenadas = corpo.get("geometry", {}).get("coordinates", [])
    return not (
        header.get("time_standard") != "UTC"
        or header.get("start") != inicio.strftime("%Y%m%d")
        or header.get("end") != fim.strftime("%Y%m%d")
        or len(coordenadas) < 2
        or abs(coordenadas[0] - lon) > 0.001
        or abs(coordenadas[1] - lat) > 0.001
        or set(corpo.get("properties", {}).get("parameter", {})) != set(UNIDADES)
        or any(
            corpo.get("parameters", {}).get(k, {}).get("units") != v for k, v in UNIDADES.items()
        )
    )


def catalogar(config, codigos=None):
    areas = [a for a in config["areas"] if not codigos or a["codigo"] in codigos]
    tarefas = [(a, i) for a in areas for i in config["datas"]]
    resultados, falhas = [], []
    with ThreadPoolExecutor(max_workers=3) as executor:
        pendentes = {
            executor.submit(catalogo, a, i): (a["codigo"], i["inicio"]) for a, i in tarefas
        }
        for numero, tarefa in enumerate(as_completed(pendentes), 1):
            try:
                resultados.append(tarefa.result())
            except Exception as exc:
                falhas.append({"consulta": pendentes[tarefa], "erro": type(exc).__name__})
            if numero % 10 == 0 or numero == len(tarefas):
                print(f"Catálogos: {numero}/{len(tarefas)}; falhas: {len(falhas)}", flush=True)
    if falhas:
        salvar_json(PASTA / "falhas_catalogo.json", falhas)
        raise RuntimeError("Não foi possível consultar todos os catálogos.")
    return resultados


def carregar_catalogos(config, codigos=None):
    return [
        catalogo(a, i)
        for a in config["areas"]
        if not codigos or a["codigo"] in codigos
        for i in config["datas"]
    ]


def baixar_mascaras(config, codigos=None):
    token = os.environ.get("EARTHDATA_TOKEN") or dotenv_values(RAIZ / "storage" / ".env").get(
        "EARTHDATA_TOKEN"
    )
    if not token:
        raise ValueError("Credencial Earthdata não configurada.")
    catalogos = carregar_catalogos(config, codigos)
    granulos = {
        item["nome"]: item for catalogo_item in catalogos for item in catalogo_item["granulos"]
    }
    pasta = PASTA / "granulos"
    pasta.mkdir(parents=True, exist_ok=True)
    aguardar = limitar(0.5)
    parar = threading.Event()
    local = threading.local()

    def baixar(item):
        arquivo = pasta / item["nome"]
        if arquivo.exists():
            with arquivo.open("rb") as entrada:
                if entrada.read(8) == MAGIC:
                    return None
            return "arquivo existente com formato inválido"
        if parar.is_set():
            return "interrompido após falha de autenticação"
        if not hasattr(local, "sessao"):
            local.sessao = requests.Session()
        for tentativa in range(3):
            aguardar()
            try:
                resposta = local.sessao.get(
                    item["url"], headers={"Authorization": "Bearer " + token}, timeout=60
                )
                if resposta.status_code in (401, 403):
                    parar.set()
                    return f"autenticação HTTP {resposta.status_code}"
                if (resposta.status_code == 429 or resposta.status_code >= 500) and tentativa < 2:
                    time.sleep(2**tentativa)
                    continue
                if resposta.status_code != 200:
                    return f"HTTP {resposta.status_code}"
                if (
                    not resposta.content.startswith(MAGIC)
                    or len(resposta.content) > 128 * 1024 * 1024
                ):
                    return "formato ou tamanho inválido"
                temporario = arquivo.with_suffix(".part")
                temporario.write_bytes(resposta.content)
                os.replace(temporario, arquivo)
                return None
            except (requests.RequestException, OSError) as exc:
                if tentativa == 2:
                    return type(exc).__name__
                time.sleep(2**tentativa)
        return "falha inesperada"

    falhas = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        tarefas = {executor.submit(baixar, item): nome for nome, item in granulos.items()}
        for numero, tarefa in enumerate(as_completed(tarefas), 1):
            erro = tarefa.result()
            if erro:
                falhas.append({"nome": tarefas[tarefa], "erro": erro})
            if numero % 25 == 0 or numero == len(tarefas):
                print(f"Grânulos: {numero}/{len(tarefas)}; falhas: {len(falhas)}", flush=True)
    salvar_json(PASTA / "falhas_granulos.json", falhas)
    if falhas:
        raise RuntimeError("Alguns grânulos não foram obtidos.")
    manifesto = [
        {"nome": nome, "bytes": (pasta / nome).stat().st_size, "sha256": hash_arquivo(pasta / nome)}
        for nome in sorted(granulos)
    ]
    salvar_json(PASTA / "manifesto_granulos.json", manifesto)
    return len(manifesto)


def clima(config, codigos=None):
    celulas = preparar_grade(config, codigos)
    pontos = sorted(
        {posicao_power(x.latitude, x.longitude) for x in celulas.itertuples(index=False)}
    )
    datas = dias(config)
    inicio, fim = datas[0] - timedelta(days=10), datas[-1] - timedelta(days=3)
    pasta = PASTA / "clima"
    pasta.mkdir(parents=True, exist_ok=True)
    aguardar = limitar(0.5)
    local = threading.local()

    def buscar(ponto):
        lat, lon = ponto
        arquivo = pasta / f"{lat:+08.3f}_{lon:+09.3f}_{inicio:%Y%m%d}_{fim:%Y%m%d}.json"
        if arquivo.exists():
            try:
                dados = json.loads(arquivo.read_text(encoding="utf-8"))
                return (
                    None
                    if validar_power(dados, lat, lon, inicio, fim)
                    else "cache climático incompatível"
                )
            except (OSError, ValueError, TypeError, KeyError):
                return "cache climático inválido"
        if not hasattr(local, "sessao"):
            local.sessao = requests.Session()
        parametros = {
            "parameters": ",".join(UNIDADES),
            "community": "AG",
            "latitude": lat,
            "longitude": lon,
            "start": inicio.strftime("%Y%m%d"),
            "end": fim.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC",
        }
        for tentativa in range(3):
            aguardar()
            try:
                resposta = local.sessao.get(POWER, params=parametros, timeout=60)
                if (resposta.status_code == 429 or resposta.status_code >= 500) and tentativa < 2:
                    time.sleep(2**tentativa)
                    continue
                resposta.raise_for_status()
                corpo = resposta.json()
                if not validar_power(corpo, lat, lon, inicio, fim):
                    return "resposta climática incompatível"
                salvar_json(arquivo, corpo)
                return None
            except (requests.RequestException, ValueError, OSError, KeyError) as exc:
                if tentativa == 2:
                    return type(exc).__name__
                time.sleep(2**tentativa)
        return "falha inesperada"

    falhas = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        tarefas = {executor.submit(buscar, ponto): ponto for ponto in pontos}
        for numero, tarefa in enumerate(as_completed(tarefas), 1):
            erro = tarefa.result()
            if erro:
                falhas.append({"ponto": tarefas[tarefa], "erro": erro})
            if numero % 20 == 0 or numero == len(tarefas):
                print(
                    f"Pontos climáticos: {numero}/{len(tarefas)}; falhas: {len(falhas)}", flush=True
                )
    salvar_json(PASTA / "falhas_clima.json", falhas)
    if falhas:
        raise RuntimeError("Alguns pontos climáticos não foram obtidos.")
    return len(pontos)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("etapa", choices=["catalogar", "baixar", "clima"])
    parser.add_argument("--paises", nargs="+")
    args = parser.parse_args()
    config = ler_config()
    PASTA.mkdir(parents=True, exist_ok=True)
    if args.etapa == "catalogar":
        saida = catalogar(config, args.paises)
        print(f"Catálogos prontos: {len(saida)}", flush=True)
    elif args.etapa == "baixar":
        print(f"Grânulos disponíveis: {baixar_mascaras(config, args.paises)}", flush=True)
    else:
        print(f"Pontos climáticos disponíveis: {clima(config, args.paises)}", flush=True)


if __name__ == "__main__":
    main()
