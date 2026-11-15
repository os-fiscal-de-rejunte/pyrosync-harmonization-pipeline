import hashlib
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path

from shapely import make_valid
from shapely.geometry import box

from backend.geografia import paises_detalhados

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = RAIZ / "configs" / "avaliacao_global.json"
PASTA = RAIZ / "storage" / "avaliacao_global"
COLUNAS = [
    "latitude",
    "longitude",
    "dia_seno",
    "dia_cosseno",
    "clima_T2M",
    "clima_RH2M",
    "clima_PRECTOTCORR",
    "clima_WS10M",
    "clima_GWETROOT",
]


def ler_config():
    dados = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not dados["areas"] or not dados["datas"]:
        raise ValueError("Protocolo sem áreas ou datas.")
    if len({a["codigo"] for a in dados["areas"]}) != len(dados["areas"]):
        raise ValueError("Países duplicados no protocolo.")
    if any(a["conjunto"] not in {"calibracao", "teste"} for a in dados["areas"]):
        raise ValueError("Conjunto inválido.")
    if any(date.fromisoformat(d["inicio"]) <= date(2025, 12, 31) for d in dados["datas"]):
        raise ValueError("A avaliação deve ser posterior aos dados usados no piloto.")
    return dados


def dias(config):
    resultado = []
    for intervalo in config["datas"]:
        inicio, fim = date.fromisoformat(intervalo["inicio"]), date.fromisoformat(intervalo["fim"])
        if fim < inicio:
            raise ValueError("Intervalo de avaliação inválido.")
        resultado.extend(inicio + timedelta(days=i) for i in range((fim - inicio).days + 1))
    if len(set(resultado)) != len(resultado):
        raise ValueError("Datas duplicadas no protocolo.")
    return sorted(resultado)


def grade(area):
    nome, limite_pais = paises_detalhados().obter(area["pais"])
    if not limite_pais.is_valid:
        limite_pais = make_valid(limite_pais)
    oeste, sul, leste, norte = area["area"]
    if not (-180 <= oeste < leste <= 180 and -90 <= sul < norte <= 90):
        raise ValueError("Área de avaliação inválida.")
    if any(abs(x * 4 - round(x * 4)) > 1e-8 for x in [oeste, sul, leste, norte]):
        raise ValueError("A área precisa ser alinhada à grade de 0,25 grau.")
    resultado = []
    for linha in range(round((norte - sul) * 4)):
        y = sul + linha / 4
        for coluna in range(round((leste - oeste) * 4)):
            x = oeste + coluna / 4
            quadrado = box(x, y, x + 0.25, y + 0.25)
            if not limite_pais.intersects(quadrado) or limite_pais.intersection(quadrado).area <= 0:
                continue
            resultado.append(
                {
                    "pais": nome,
                    "codigo": area["codigo"],
                    "conjunto": area["conjunto"],
                    "celula_id": f"{area['codigo']}_{linha}_{coluna}",
                    "linha": linha,
                    "coluna": coluna,
                    "latitude": y + 0.125,
                    "longitude": x + 0.125,
                    "sul": y,
                    "oeste": x,
                }
            )
    if not resultado:
        raise ValueError(f"Recorte sem células para {area['codigo']}.")
    return resultado


def posicao_power(latitude, longitude):
    return math.floor(latitude / 0.5 + 0.5) * 0.5, math.floor(longitude / 0.625 + 0.5) * 0.625


def hash_arquivo(arquivo):
    digest = hashlib.sha256()
    with Path(arquivo).open("rb") as entrada:
        for parte in iter(lambda: entrada.read(1024 * 1024), b""):
            digest.update(parte)
    return digest.hexdigest()


def salvar_json(caminho, dados):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(
        json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporario, caminho)
