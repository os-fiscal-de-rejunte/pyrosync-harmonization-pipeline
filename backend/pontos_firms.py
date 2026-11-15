import csv
import math
import os
from datetime import UTC, datetime

import httpx
from fastapi import HTTPException
from shapely import intersects_xy

from backend.calendario import URL, obter_disponibilidade, planejar, selecionar_area


def consultar_pontos(inicio, fim, pais, area, regiao, sensor, limite, regioes_configuradas):
    if fim < inicio or (fim - inicio).days > 4 or fim > datetime.now(UTC).date():
        raise HTTPException(400, "Informe um intervalo de até cinco dias, sem datas futuras.")
    if not (pais or area or regiao):
        raise HTTPException(400, "Informe um país, região ou área para limitar a consulta.")
    chave = os.environ.get("FIRMS_MAP_KEY")
    if not chave:
        raise HTTPException(503, "A chave da NASA FIRMS não está configurada.")
    limites, geometria, nome_pais, nome_regiao = selecionar_area(
        area, pais, regiao, regioes_configuradas
    )
    features = []
    truncado = False
    try:
        with httpx.Client(timeout=httpx.Timeout(45, connect=15)) as cliente:
            disponibilidade = obter_disponibilidade(chave, cliente)
            consultas, periodos = planejar(inicio, fim, sensor, None, disponibilidade)
            for fonte, familia, desde, ate in consultas:
                for caixa in limites:
                    area_texto = ",".join(format(valor, ".10g") for valor in caixa)
                    dias = (ate - desde).days + 1
                    url = f"{URL}/area/csv/{chave}/{fonte}/{area_texto}/{dias}/{desde.isoformat()}"
                    with cliente.stream("GET", url) as resposta:
                        resposta.raise_for_status()
                        leitor = csv.DictReader(resposta.iter_lines())
                        if not {"acq_date", "longitude", "latitude"}.issubset(
                            leitor.fieldnames or []
                        ):
                            raise ValueError("Resposta FIRMS inválida")
                        for linha in leitor:
                            longitude, latitude = (
                                float(linha["longitude"]),
                                float(linha["latitude"]),
                            )
                            if not (
                                math.isfinite(longitude)
                                and math.isfinite(latitude)
                                and -180 <= longitude <= 180
                                and -90 <= latitude <= 90
                            ):
                                continue
                            if geometria is not None and not intersects_xy(
                                geometria, longitude, latitude
                            ):
                                continue
                            if not desde.isoformat() <= linha["acq_date"] <= ate.isoformat():
                                continue
                            features.append(
                                {
                                    "type": "Feature",
                                    "geometry": {
                                        "type": "Point",
                                        "coordinates": [longitude, latitude],
                                    },
                                    "properties": {
                                        "sensor_family": familia,
                                        "produto": fonte,
                                        "data": linha["acq_date"],
                                        "hora_utc": linha.get("acq_time"),
                                        "satelite": linha.get("satellite"),
                                        "confianca": linha.get("confidence"),
                                        "frp": linha.get("frp"),
                                    },
                                }
                            )
                            if len(features) >= limite:
                                truncado = True
                                break
                    if truncado:
                        break
                if truncado:
                    break
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Não foi possível consultar os pontos do FIRMS.") from None
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "inicio": inicio.isoformat(),
            "fim": fim.isoformat(),
            "pais": nome_pais,
            "regiao": nome_regiao,
            "sensor": sensor,
            "camada": "firms_consulta_direta",
            "quantidade": len(features),
            "truncado": truncado,
            "disponibilidade": periodos,
            "aviso": "Amostra de detecções FIRMS sem harmonização. A seleção pode ser "
            "truncada e não representa uma contagem completa de incêndios.",
        },
    }
