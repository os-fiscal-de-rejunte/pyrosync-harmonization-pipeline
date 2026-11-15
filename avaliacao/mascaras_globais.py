import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from avaliacao.coletar_global import PADRAO, carregar_catalogos
from avaliacao.comum import CONFIG, PASTA, dias, grade, hash_arquivo, ler_config, salvar_json

RAIO = 6371007.181
LARGURA = 2 * math.pi * RAIO / 36
VALIDAS = np.array([3, 5, 7, 8, 9])
FOGO = np.array([7, 8, 9])


def tiles_area(area):
    oeste, sul, leste, norte = area
    latitudes = [sul, norte] + ([0] if sul <= 0 <= norte else [])
    xs = [
        RAIO * math.radians(lon) * math.cos(math.radians(lat))
        for lat in latitudes
        for lon in [oeste, leste]
    ]
    h0 = max(0, math.floor((min(xs) + math.pi * RAIO) / LARGURA))
    h1 = min(35, math.floor((max(xs) + math.pi * RAIO) / LARGURA))
    v0 = max(0, math.floor((math.pi * RAIO / 2 - RAIO * math.radians(norte)) / LARGURA))
    v1 = min(17, math.floor((math.pi * RAIO / 2 - RAIO * math.radians(sul)) / LARGURA))
    return [f"h{h:02d}v{v:02d}" for h in range(h0, h1 + 1) for v in range(v0, v1 + 1)]


def coordenadas_tile(tile):
    h, v = int(tile[1:3]), int(tile[4:6])
    passos = (np.arange(1200, dtype=float) + 0.5) / 1200
    x = -math.pi * RAIO + (h + passos) * LARGURA
    y = math.pi * RAIO / 2 - (v + passos) * LARGURA
    return x, y


def mapa_tile(tile, area, celulas):
    oeste, sul, leste, norte = area
    x, y = coordenadas_tile(tile)
    latitudes = np.rad2deg(y / RAIO)
    linhas_uteis = np.flatnonzero((latitudes >= sul) & (latitudes < norte))
    if not len(linhas_uteis):
        vazio = np.array([], dtype=int)
        return vazio, vazio, vazio
    lat = latitudes[linhas_uteis, None]
    lon = np.rad2deg(x[None, :] / (RAIO * np.cos(np.deg2rad(lat))))
    linhas, colunas = np.nonzero((lon >= oeste) & (lon < leste))
    if not len(linhas):
        vazio = np.array([], dtype=int)
        return vazio, vazio, vazio
    lat_pixel = latitudes[linhas_uteis[linhas]]
    lon_pixel = lon[linhas, colunas]
    linhas_grade = np.floor((lat_pixel - sul) * 4).astype(int)
    colunas_grade = np.floor((lon_pixel - oeste) * 4).astype(int)
    ncolunas = round((leste - oeste) * 4)
    mapa = np.full(round((norte - sul) * 4) * ncolunas, -1, dtype=int)
    for indice, celula in enumerate(celulas):
        mapa[celula["linha"] * ncolunas + celula["coluna"]] = indice
    identificadores = mapa[linhas_grade * ncolunas + colunas_grade]
    selecionados = identificadores >= 0
    return linhas_uteis[linhas[selecionados]], colunas[selecionados], identificadores[selecionados]


def ler_granulo(caminho, tile, data, mapa, total):
    with Dataset(os.path.relpath(caminho, Path.cwd())) as arquivo:
        if (
            arquivo.ShortName != "VJ114A1"
            or str(arquivo.VersionID) != "002"
            or arquivo.PlatformShortName != "JPSS-1"
            or arquivo.RangeBeginningDate != data
        ):
            raise ValueError("Produto ou data incompatível.")
        grupo = arquivo.groups["HDFEOS"].groups["GRIDS"].groups["VIIRS_Grid_Daily_Fire"]
        campos = grupo.groups["Data Fields"]
        projecao = campos.variables["Projection"]
        if (
            projecao.grid_mapping_name != "sinusoidal"
            or abs(float(projecao.earth_radius) - RAIO) > 0.01
        ):
            raise ValueError("Projeção incompatível.")
        xs = np.asarray(grupo.variables["XDim"][:], dtype=float)
        ys = np.asarray(grupo.variables["YDim"][:], dtype=float)
        esperado_x, esperado_y = coordenadas_tile(tile)
        if len(xs) != 1200 or len(ys) != 1200:
            raise ValueError("Dimensões de grânulo inválidas.")
        centros_x = xs + np.diff(xs)[0] / 2
        centros_y = ys + np.diff(ys)[0] / 2
        if not np.allclose(
            centros_x[[0, -1]], esperado_x[[0, -1]], atol=0.03, rtol=0
        ) or not np.allclose(centros_y[[0, -1]], esperado_y[[0, -1]], atol=0.03, rtol=0):
            raise ValueError("Coordenadas do grânulo divergentes.")
        valores = np.ma.filled(np.ma.asarray(campos.variables["FireMask"][:], dtype=np.int16), -1)
        if valores.shape != (1200, 1200):
            raise ValueError("Máscara VIIRS inválida.")
        linhas, colunas, ids = mapa
        amostra = valores[linhas, colunas]
        validos = np.bincount(ids[np.isin(amostra, VALIDAS)], minlength=total)
        focos = np.bincount(ids[np.isin(amostra, FOGO)], minlength=total)
        cobertos = np.bincount(ids, minlength=total)
        return validos, focos, cobertos


def processar_area(area, config, catalogos, manifesto, verificados):
    celulas = grade(area)
    tiles = tiles_area(area["area"])
    mapas = {tile: mapa_tile(tile, area["area"], celulas) for tile in tiles}
    mapas = {tile: mapa for tile, mapa in mapas.items() if len(mapa[2])}
    esperados = sum(
        (np.bincount(mapa[2], minlength=len(celulas)) for mapa in mapas.values()),
        np.zeros(len(celulas), dtype=np.int64),
    )
    if (esperados == 0).any():
        raise ValueError("Célula sem pixels esperados na grade VIIRS.")
    por_dia = defaultdict(dict)
    for item in catalogos:
        for granulo in item["granulos"]:
            resultado = PADRAO.fullmatch(granulo["nome"])
            data = datetime.strptime(resultado.group(1), "%Y%j").date().isoformat()
            tile = resultado.group(2)
            if tile in por_dia[data] and por_dia[data][tile] != granulo["nome"]:
                raise ValueError("Mais de um grânulo para o mesmo dia e tile.")
            por_dia[data][tile] = granulo["nome"]
    linhas = []
    for dia in dias(config):
        validos = np.zeros(len(celulas), dtype=np.int64)
        focos = np.zeros(len(celulas), dtype=np.int64)
        cobertos = np.zeros(len(celulas), dtype=np.int64)
        for tile, mapa in mapas.items():
            nome = por_dia[dia.isoformat()].get(tile)
            caminho = PASTA / "granulos" / nome if nome else None
            if not caminho:
                continue
            if nome not in manifesto or not caminho.is_file():
                raise ValueError("Grânulo catalogado ausente do manifesto ou do disco.")
            if nome not in verificados:
                if hash_arquivo(caminho) != manifesto[nome]:
                    raise ValueError("Hash do grânulo diverge do manifesto.")
                verificados.add(nome)
            v, f, c = ler_granulo(caminho, tile, dia.isoformat(), mapa, len(celulas))
            validos += v
            focos += f
            cobertos += c
        if (cobertos > esperados).any():
            raise ValueError("Tiles sobrepostos na contagem de pixels.")
        for i, celula in enumerate(celulas):
            completa = bool(validos[i] == esperados[i] and cobertos[i] == esperados[i])
            linhas.append(
                {
                    **celula,
                    "data_utc": dia.isoformat(),
                    "pixels_esperados": int(esperados[i]),
                    "pixels_cobertos": int(cobertos[i]),
                    "pixels_validos": int(validos[i]),
                    "pixels_fogo": int(focos[i]),
                    "mascara_completa": completa,
                    "alvo_condicional": int(focos[i] > 0) if completa else None,
                }
            )
    return linhas


def processar(config, codigos=None):
    catalogos = carregar_catalogos(config, codigos)
    manifesto = {
        x["nome"]: x["sha256"]
        for x in json.loads((PASTA / "manifesto_granulos.json").read_text(encoding="utf-8"))
    }
    verificados = set()
    linhas, resumo = [], []
    areas = [a for a in config["areas"] if not codigos or a["codigo"] in codigos]
    for area in areas:
        dados = processar_area(
            area,
            config,
            [c for c in catalogos if c["codigo"] == area["codigo"]],
            manifesto,
            verificados,
        )
        linhas.extend(dados)
        completos = [x for x in dados if x["mascara_completa"]]
        registro = {
            "codigo": area["codigo"],
            "conjunto": area["conjunto"],
            "linhas": len(dados),
            "completas": len(completos),
            "positivas": sum(x["alvo_condicional"] for x in completos),
        }
        resumo.append(registro)
        print(
            f"{area['codigo']}: {len(dados)} células-dia; {len(completos)} completas; "
            f"{registro['positivas']} positivas",
            flush=True,
        )
    quadro = pd.DataFrame(linhas)
    sufixo = "_" + "_".join(sorted(codigos)) if codigos else ""
    caminho = PASTA / f"rotulos{sufixo}.parquet"
    quadro.to_parquet(caminho, index=False)
    salvar_json(
        PASTA / f"resumo_rotulos{sufixo}.json",
        {
            "paises": resumo,
            "sha256": hash_arquivo(caminho),
            "sha256_protocolo": hash_arquivo(CONFIG),
            "sha256_manifesto_granulos": hash_arquivo(PASTA / "manifesto_granulos.json"),
        },
    )
    return quadro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paises", nargs="+")
    args = parser.parse_args()
    processar(ler_config(), args.paises)


if __name__ == "__main__":
    main()
