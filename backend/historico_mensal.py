import calendar
import io
import os
import time
from datetime import UTC, date, datetime
from functools import lru_cache

import httpx
from fastapi import HTTPException
from PIL import Image, ImageChops, ImageDraw
from shapely.geometry import box

from backend.calendario import selecionar_area

TAMANHO = 256
CAMADAS = "fires_viirs,fires_viirs_snpp,fires_modis"
URL = "https://firms.modaps.eosdis.nasa.gov/mapserver/wms/fires"
PNG = b"\x89PNG\r\n\x1a\n"


def periodo(mes):
    try:
        if len(mes) != 7 or mes[4] != "-":
            raise ValueError
        ano, numero = int(mes[:4]), int(mes[5:])
        inicio = date(ano, numero, 1)
        fim = date(ano, numero, calendar.monthrange(ano, numero)[1])
    except (ValueError, TypeError):
        raise HTTPException(400, "Informe um mês válido no formato AAAA-MM.") from None
    if inicio < date(2000, 11, 1) or inicio > datetime.now(UTC).date():
        raise HTTPException(400, "Escolha um mês entre novembro de 2000 e o mês atual.")
    return inicio, min(fim, datetime.now(UTC).date())


def limites_bloco(z, x, y):
    if not 0 <= z <= 8 or not 0 <= x < 2 ** (z + 1) or not 0 <= y < 2 ** z:
        raise HTTPException(400, "Coordenadas do mapa inválidas.")
    largura = 180 / 2 ** z
    oeste = -180 + x * largura
    norte = 90 - y * largura
    return oeste, norte - largura, oeste + largura, norte


@lru_cache(maxsize=256)
def geometria_pais(pais):
    _, geometria, _, _ = selecionar_area(None, pais, None, {})
    return geometria


def poligonos(geometria):
    if geometria.geom_type == "Polygon":
        yield geometria
    elif hasattr(geometria, "geoms"):
        for parte in geometria.geoms:
            yield from poligonos(parte)


def mascarar(conteudo, geometria, limites):
    oeste, sul, leste, norte = limites
    recorte = geometria.intersection(box(*limites))
    mascara = Image.new("L", (TAMANHO, TAMANHO), 0)
    desenho = ImageDraw.Draw(mascara)

    def pontos(anel):
        return [((lon - oeste) / (leste - oeste) * TAMANHO,
                 (norte - lat) / (norte - sul) * TAMANHO) for lon, lat in anel.coords]

    for poligono in poligonos(recorte):
        desenho.polygon(pontos(poligono.exterior), fill=255)
        for interior in poligono.interiors:
            desenho.polygon(pontos(interior), fill=0)
    imagem = Image.open(io.BytesIO(conteudo)).convert("RGBA")
    imagem.putalpha(ImageChops.multiply(imagem.getchannel("A"), mascara))
    resultado = io.BytesIO()
    imagem.save(resultado, format="PNG", optimize=True)
    return resultado.getvalue()


def obter_bloco(z, x, y, mes, pais):
    periodo(mes)
    atual = datetime.now(UTC).strftime("%Y-%m")
    versao = int(time.time() // 900) if mes == atual else 0
    return _obter_bloco(z, x, y, mes, pais, versao)


@lru_cache(maxsize=256)
def _obter_bloco(z, x, y, mes, pais, versao):
    inicio, fim = periodo(mes)
    limites = limites_bloco(z, x, y)
    geometria = geometria_pais(pais) if pais else None
    if geometria is not None and not geometria.intersects(box(*limites)):
        resultado = io.BytesIO()
        Image.new("RGBA", (TAMANHO, TAMANHO)).save(resultado, format="PNG")
        return resultado.getvalue()
    chave = os.environ.get("FIRMS_MAP_KEY")
    if not chave:
        raise HTTPException(503, "A chave da NASA FIRMS não está configurada.")
    params = {
        "service": "WMS", "request": "GetMap", "version": "1.1.1", "srs": "EPSG:4326",
        "format": "image/png", "transparent": "true", "styles": "", "layers": CAMADAS,
        "width": TAMANHO, "height": TAMANHO, "bbox": ",".join(map(str, limites)),
        "time": f"{inicio.isoformat()}/{fim.isoformat()}",
        "symbols": "circle,circle,circle", "size": "1,1,1",
        "colors": "235 48 46,235 48 46,235 48 46",
    }
    try:
        resposta = httpx.get(f"{URL}/{chave}/", params=params, timeout=httpx.Timeout(75, connect=15))
        resposta.raise_for_status()
        if not resposta.content.startswith(PNG):
            raise ValueError("Resposta de mapa inválida")
        conteudo = resposta.content
        return mascarar(conteudo, geometria, limites) if geometria is not None else conteudo
    except (httpx.HTTPError, ValueError, OSError):
        raise HTTPException(503, "Não foi possível carregar o mapa histórico da NASA.") from None
