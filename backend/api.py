import hashlib
import json
import os
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import h3
import httpx
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from shapely import Point

from backend.banco import consulta
from backend.calendario import consultar as consultar_calendario
from backend.cenario import calcular_cenario
from backend.geografia import paises
from backend.historico_mensal import obter_bloco
from backend.monitoramento import recentes_em_cache
from backend.pontos_firms import consultar_pontos
from backend.previsao_global import prever as prever_global

RAIZ = Path(__file__).resolve().parent.parent
with (RAIZ / "configs" / "regions.yaml").open(encoding="utf-8") as arquivo:
    REGIOES_DETALHADAS = {x["region_id"]: x for x in yaml.safe_load(arquivo)["regions"]}
    REGIOES = {chave: valor["display_name"] for chave, valor in REGIOES_DETALHADAS.items()}

app = FastAPI(title="PYRO — API de dados harmonizados", version="2.0.0")
origens = os.environ.get(
    "PYRO_CORS_ORIGENS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in origens.split(",") if x.strip()],
    allow_methods=["GET"],
    allow_headers=["Content-Type"],
)


def datas(inicio, fim):
    if fim < inicio or (fim - inicio).days > 366:
        raise HTTPException(400, "Informe um período válido de até 367 dias.")
    return datetime.combine(inicio, time.min, UTC), datetime.combine(
        fim + timedelta(days=1), time.min, UTC
    )


def converter(valor):
    if isinstance(valor, (date, datetime)):
        return valor.isoformat()
    if isinstance(valor, Decimal):
        return str(valor)
    if isinstance(valor, dict):
        return {k: converter(v) for k, v in valor.items()}
    if isinstance(valor, (tuple, list)):
        return [converter(v) for v in valor]
    return valor


def area_consulta(area, pais):
    limites = (-180.0, -90.0, 180.0, 90.0)
    if area:
        try:
            limites = tuple(float(v) for v in area.split(","))
        except ValueError:
            raise HTTPException(400, "A área deve ser oeste,sul,leste,norte.") from None
        if len(limites) != 4 or not (
            -180 <= limites[0] < limites[2] <= 180 and -90 <= limites[1] < limites[3] <= 90
        ):
            raise HTTPException(400, "Coordenadas da área inválidas.")
    geometria = None
    nome = None
    if pais:
        try:
            nome, geometria = paises().obter(pais)
        except ValueError:
            raise HTTPException(404, "País não encontrado.") from None
        oeste, sul, leste, norte = geometria.bounds
        limites = (
            max(limites[0], oeste),
            max(limites[1], sul),
            min(limites[2], leste),
            min(limites[3], norte),
        )
    return limites, nome, geometria


def regioes(regiao):
    if regiao and regiao not in REGIOES:
        raise HTTPException(404, "Região não configurada.")
    return [regiao] if regiao else list(REGIOES)


def limites_da_regiao(limites, regiao):
    regioes(regiao)
    if not regiao:
        return limites
    bbox = REGIOES_DETALHADAS[regiao]["bbox"]
    return (
        max(limites[0], bbox["west"]),
        max(limites[1], bbox["south"]),
        min(limites[2], bbox["east"]),
        min(limites[3], bbox["north"]),
    )


def filtros_particao(alias, inicio, fim, limites):
    condicoes = [f"({alias}.year, {alias}.month) >= (%s, %s)",
                 f"({alias}.year, {alias}.month) <= (%s, %s)"]
    parametros = [inicio.year, inicio.month, fim.year, fim.month]
    oeste, sul, leste, norte = limites
    if oeste >= leste or sul >= norte:
        particoes = []
    elif leste - oeste >= 180:
        particoes = None
    else:
        poligono = h3.LatLngPoly([(sul, oeste), (sul, leste), (norte, leste), (norte, oeste)])
        particoes = h3.h3shape_to_cells_experimental(poligono, 1, contain="overlap")
    if particoes is not None:
        condicoes.append(f"{alias}.shard_id = ANY(%s)")
        parametros.append(particoes)
    return " AND ".join(condicoes), parametros


def percorrer(consulta_sql, parametros):
    try:
        with consulta() as cursor:
            cursor.execute(consulta_sql, parametros)
            yield from cursor
    except Exception:
        raise HTTPException(
            503, "Banco de dados indisponível ou consulta excedeu o tempo limite."
        ) from None


def dentro(item, geometria):
    return geometria is None or geometria.covers(Point(item["longitude"], item["latitude"]))


@app.get("/saude")
def saude():
    try:
        with consulta() as cursor:
            cursor.execute("SELECT 1 AS ok")
            cursor.fetchone()
        caminho = Path(os.environ.get("PYRO_DATA_ROOT", "./storage")) / "status.json"
        try:
            execucao = json.loads(caminho.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            execucao = {"harmonizador": "iniciando"}
        return {
            "status": "disponivel",
            "banco": "conectado",
            "camada": "gold",
            "regioes_configuradas": len(REGIOES),
            "execucao": execucao,
        }
    except Exception:
        raise HTTPException(503, "Banco de dados indisponível.") from None


@app.get("/live")
def live():
    return {"status": "ativo"}


@app.get("/api/paises")
def listar_paises():
    return {
        "paises": sorted(set(paises().nomes)),
        "aviso": "Lista geográfica; a disponibilidade de dados varia por região e data.",
    }


@app.get("/api/regioes")
def listar_regioes():
    return {"regioes": [{"id": chave, "nome": valor} for chave, valor in REGIOES.items()]}


def query_focos(camada, inicio, fim, pais, area, regiao, sensor, processamento):
    desde, ate = datas(inicio, fim)
    limites, nome_pais, geometria = area_consulta(area, pais)
    limites = limites_da_regiao(limites, regiao)
    filtro_particao, parametros = filtros_particao("e", inicio, fim, limites)
    if camada == "cleaned":
        fonte = "silver.silver_firms_detections e"
        join = ""
        familia = "e.sensor_family"
        ordem = "e.acq_datetime_utc,e.latitude,e.longitude,e.detection_nk"
    else:
        fonte = "gold.fact_fire_detections e"
        join = " LEFT JOIN gold.dim_sensor s ON s.sensor_key=e.sensor_key"
        familia = "s.instrument"
        ordem = "e.acq_datetime_utc,e.latitude,e.longitude,e.detection_sk"
    consulta_sql = (
        f"SELECT e.*, {familia} AS sensor_familia FROM {fonte}{join} "
        f"WHERE {filtro_particao} AND e.acq_datetime_utc >= %s AND e.acq_datetime_utc < %s "
        "AND e.longitude >= %s AND e.longitude <= %s AND e.latitude >= %s AND e.latitude <= %s"
    )
    parametros.extend([desde, ate, limites[0], limites[2], limites[1], limites[3]])
    if sensor:
        consulta_sql += f" AND {familia} = %s"
        parametros.append(sensor)
    if processamento:
        consulta_sql += " AND e.processing_tier = %s"
        parametros.append(processamento)
    return consulta_sql + " ORDER BY " + ordem, parametros, nome_pais, geometria


@app.get("/api/focos")
def focos(
    inicio: date,
    fim: date,
    pais: str | None = None,
    area: str | None = None,
    regiao: str | None = None,
    sensor: Literal["MODIS", "VIIRS"] | None = None,
    processamento: Literal["SP", "NRT"] | None = None,
    camada: Literal["curated", "cleaned"] = "curated",
    limite: int = Query(5000, ge=1, le=20000),
    deslocamento: int = Query(0, ge=0, le=1000000),
):
    sql, parametros, nome_pais, geometria = query_focos(
        camada, inicio, fim, pais, area, regiao, sensor, processamento
    )
    feicoes = []
    encontrados = 0
    mais = False
    for item in percorrer(sql, parametros):
        if not dentro(item, geometria):
            continue
        if encontrados < deslocamento:
            encontrados += 1
            continue
        if len(feicoes) == limite:
            mais = True
            break
        latitude, longitude = item.pop("latitude"), item.pop("longitude")
        item["country"] = nome_pais or paises().pais(latitude, longitude)
        item["sensor_family"] = item.pop("sensor_familia", None)
        feicoes.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
                "properties": converter(item),
            }
        )
        encontrados += 1
    return {
        "type": "FeatureCollection",
        "features": feicoes,
        "metadata": {
            "inicio": inicio.isoformat(),
            "fim": fim.isoformat(),
            "camada": camada,
            "quantidade": len(feicoes),
            "proximo_deslocamento": deslocamento + len(feicoes) if mais else None,
            "aviso": "Detecção térmica não comprova incêndio independente nem ausência de fogo.",
        },
    }


@app.get("/api/celulas")
def celulas(
    inicio: date,
    fim: date,
    pais: str | None = None,
    area: str | None = None,
    regiao: str | None = None,
    limite: int = Query(5000, ge=1, le=20000),
    deslocamento: int = Query(0, ge=0, le=1000000),
):
    datas(inicio, fim)
    limites, nome_pais, geometria = area_consulta(area, pais)
    limites = limites_da_regiao(limites, regiao)
    filtro_particao, parametros = filtros_particao("f", inicio, fim, limites)
    sql = f"""SELECT f.*, c.h3_index AS h3_index_res7,
                    c.centroid_lat AS latitude,c.centroid_lon AS longitude,
                    w.t2m_c,w.rh2m_pct,w.ws10m_ms,w.prectotcorr_mm_day,w.gwettop_frac,w.gwetroot_frac
             FROM gold.fact_grid_daily_fire_state f
             JOIN gold.dim_h3_cell c ON c.h3_cell_sk=f.h3_cell_sk AND c.shard_id=f.shard_id
             LEFT JOIN gold.dim_weather w ON w.weather_key=f.weather_key AND w.shard_id=f.shard_id
             WHERE {filtro_particao} AND f.date_key >= %s AND f.date_key <= %s
               AND c.centroid_lon >= %s AND c.centroid_lon <= %s
               AND c.centroid_lat >= %s AND c.centroid_lat <= %s
             ORDER BY f.date_key,f.shard_id,c.h3_index"""
    parametros.extend([
        int(inicio.strftime("%Y%m%d")),
        int(fim.strftime("%Y%m%d")),
        limites[0],
        limites[2],
        limites[1],
        limites[3],
    ])
    feicoes = []
    encontrados = 0
    mais = False
    for item in percorrer(sql, parametros):
        if not dentro(item, geometria):
            continue
        if encontrados < deslocamento:
            encontrados += 1
            continue
        if len(feicoes) == limite:
            mais = True
            break
        try:
            vertices = h3.cell_to_boundary(item["h3_index_res7"])
        except (ValueError, TypeError):
            continue
        anel = [[lon, lat] for lat, lon in vertices]
        anel.append(anel[0])
        item["country"] = nome_pais or paises().pais(item["latitude"], item["longitude"])
        if item["is_censored_unobserved"] and not item["total_detections_raw"]:
            item["total_detections_raw"] = None
            item["sum_frp_raw_mw"] = None
            item["sum_frp_harmonized_mw"] = None
        feicoes.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [anel]},
                "properties": converter(item),
            }
        )
        encontrados += 1
    return {
        "type": "FeatureCollection",
        "features": feicoes,
        "metadata": {
            "inicio": inicio.isoformat(),
            "fim": fim.isoformat(),
            "quantidade": len(feicoes),
            "proximo_deslocamento": deslocamento + len(feicoes) if mais else None,
            "aviso": "Células não observadas não representam ausência de foco; "
            "o país é atribuído pelo centro da célula.",
        },
    }


@app.get("/api/calendario")
def calendario(
    inicio: date,
    fim: date,
    pais: str | None = Query(
        None, description="Nome ou código ISO do país, por exemplo Brasil ou USA."
    ),
    area: str | None = Query(
        None, description="Retângulo oeste,sul,leste,norte em graus decimais."
    ),
    regiao: str | None = Query(
        None, description="Estado, província ou identificador de região configurada."
    ),
    sensor: Literal["MODIS", "VIIRS"] | None = None,
    processamento: Literal["SP", "NRT"] | None = None,
    camada: Literal["curated", "cleaned"] = Query(
        "curated",
        description="Mantido por compatibilidade. O calendário consulta dados FIRMS diretamente.",
    ),
    max_dias: int = Query(
        5, ge=1, le=31, description="Dias por página; use proximo_inicio para continuar."
    ),
):
    return consultar_calendario(
        inicio, fim, pais, area, regiao, sensor, processamento, camada, max_dias, REGIOES_DETALHADAS
    )


@app.get("/api/focos-firms")
def focos_firms(
    inicio: date,
    fim: date,
    pais: str | None = None,
    regiao: str | None = None,
    area: str | None = None,
    sensor: Literal["MODIS", "VIIRS"] = "VIIRS",
    limite: int = Query(350, ge=1, le=1000),
):
    return consultar_pontos(inicio, fim, pais, area, regiao, sensor, limite, REGIOES_DETALHADAS)


@app.get("/api/focos-recentes")
def focos_recentes(
    pais: str | None = Query(default=None, min_length=2, max_length=120),
    regiao: str | None = Query(default=None, max_length=120),
    depois: str | None = Query(default=None, pattern=r"^[0-9a-f]{32}$"),
):
    return recentes_em_cache(pais, regiao, 300000, REGIOES_DETALHADAS, depois)


@app.get("/api/historico-mensal/{z}/{x}/{y}.png")
def historico_mensal(z: int, x: int, y: int, mes: str = Query(min_length=7, max_length=7),
                      pais: str | None = Query(default=None, min_length=2, max_length=120)):
    imagem = obter_bloco(z, x, y, mes, pais)
    return Response(imagem, media_type="image/png", headers={"Cache-Control": "public, max-age=900"})


class PedidoCenario(BaseModel):
    pais: str = Field(min_length=2, max_length=120)
    regiao: str | None = Field(default=None, max_length=120)
    celula_id: str = Field(min_length=10, max_length=20)
    delta_temperatura: float = Field(ge=-5, le=5, allow_inf_nan=False)
    delta_umidade: float = Field(ge=-20, le=20, allow_inf_nan=False)
    delta_vento: float = Field(ge=-3, le=3, allow_inf_nan=False)


@app.post("/api/cenario")
def cenario(pedido: PedidoCenario):
    return calcular_cenario(pedido.pais, pedido.regiao, pedido.celula_id, pedido.delta_temperatura,
                            pedido.delta_umidade, pedido.delta_vento, REGIOES_DETALHADAS)


@app.get("/api/previsao")
def previsao(
    pais: str | None = Query(None, description="País para consulta experimental fora do piloto."),
    regiao: str | None = Query(None, description="Estado, província ou região configurada."),
    area: str | None = Query(None, description="Retângulo oeste,sul,leste,norte em graus."),
    limite: int = Query(8, ge=1, le=8, description="Quantidade máxima de células por página."),
    cursor: int | None = Query(
        None,
        ge=0,
        description=(
            "Primeira consulta: deixe em branco ou use 0. Para a página seguinte, "
            "informe o valor de proximo_cursor da mesma consulta. Ao trocar país, "
            "região ou área, deixe em branco novamente."
        ),
    ),
):
    if pais or regiao or area:
        return prever_global(pais, area, regiao, limite, cursor, REGIOES_DETALHADAS)
    destino = os.environ.get("PYRO_MODEL_URL", "").rstrip("/")
    if not destino:
        raiz = Path(os.environ.get("PYRO_DATA_ROOT", "./storage")) / "modelo"
        caminho = raiz / "modelo" / "artefatos" / "evolucao_grade"
        try:
            resultado = json.loads((caminho / "previsao_atual.json").read_text(encoding="utf-8"))
            fim = datetime.fromisoformat(resultado["fim_previsto_utc"].replace("Z", "+00:00"))
            digest = hashlib.sha256((caminho / "modelo_grade.joblib").read_bytes()).hexdigest()
            if fim <= datetime.now(UTC) or resultado["sha256_modelo"] != digest:
                raise ValueError("Previsão fora da validade ou modelo diferente")
            features = []
            for celula in resultado["celulas"]:
                oeste, sul, leste, norte = celula["limites"]
                properties = {
                    k: v for k, v in celula.items() if k not in ("limites", "latitude", "longitude")
                }
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [oeste, sul],
                                    [leste, sul],
                                    [leste, norte],
                                    [oeste, norte],
                                    [oeste, sul],
                                ]
                            ],
                        },
                        "properties": properties,
                    }
                )
            return {
                "type": "FeatureCollection",
                "features": features,
                "status": resultado["status"],
                "interpretacao": resultado["interpretacao"],
                "emitido_em_utc": resultado["emitido_em_utc"],
                "inicio_previsto_utc": resultado["inicio_previsto_utc"],
                "fim_previsto_utc": resultado["fim_previsto_utc"],
                "aviso": resultado.get("aviso"),
            }
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Previsão válida ainda indisponível.") from None
    try:
        resposta = httpx.get(f"{destino}/previsao", timeout=20)
        if resposta.status_code != 200:
            raise HTTPException(503, "Previsão atual indisponível.")
        return resposta.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, "Serviço do modelo indisponível.") from None


if (RAIZ / "atlas_dist" / "index.html").is_file():
    from server.app import app as atlas_app

    app.mount("/", atlas_app, name="atlas")
