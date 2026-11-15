import calendar
import json
import math
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from avaliacao.coletar_global import UNIDADES, validar_power
from avaliacao.comum import (
    COLUNAS,
    CONFIG,
    PASTA,
    RAIZ,
    dias,
    hash_arquivo,
    ler_config,
    posicao_power,
    salvar_json,
)

ARTEFATOS = RAIZ / "modelo_preditivo" / "modelo" / "artefatos" / "evolucao_grade"


def caracteristicas_clima(corpo, alvo):
    inicio, fim = alvo - timedelta(days=10), alvo - timedelta(days=3)
    cabecalho = corpo.get("header", {})
    if (
        cabecalho.get("time_standard") != "UTC"
        or cabecalho.get("start", "99999999") > inicio.strftime("%Y%m%d")
        or cabecalho.get("end", "00000000") < fim.strftime("%Y%m%d")
    ):
        raise ValueError("Série climática fora do intervalo necessário.")
    if any(corpo.get("parameters", {}).get(k, {}).get("units") != v for k, v in UNIDADES.items()):
        raise ValueError("Unidades climáticas incompatíveis.")
    parametros = corpo.get("properties", {}).get("parameter", {})
    if set(parametros) != set(UNIDADES):
        raise ValueError("Parâmetros climáticos incompatíveis.")
    vazio = cabecalho.get("fill_value", -999)
    resultado = {}
    for nome in UNIDADES:
        numeros = []
        for i in range(8):
            dia = (inicio + timedelta(days=i)).strftime("%Y%m%d")
            valor = parametros[nome].get(dia)
            if valor is None or valor == vazio:
                return None
            valor = float(valor)
            if not math.isfinite(valor):
                return None
            numeros.append(valor)
        resultado["clima_" + nome] = sum(numeros) if nome == "PRECTOTCORR" else sum(numeros) / 8
    return resultado


def preparar(config):
    arquivo_rotulos = PASTA / "rotulos.parquet"
    resumo_rotulos = json.loads((PASTA / "resumo_rotulos.json").read_text(encoding="utf-8"))
    if (
        resumo_rotulos.get("sha256") != hash_arquivo(arquivo_rotulos)
        or resumo_rotulos.get("sha256_protocolo") != hash_arquivo(CONFIG)
        or resumo_rotulos.get("sha256_manifesto_granulos")
        != hash_arquivo(PASTA / "manifesto_granulos.json")
    ):
        raise ValueError("Rótulos, grânulos ou protocolo divergiram do manifesto.")
    rotulos = pd.read_parquet(arquivo_rotulos)
    if rotulos.duplicated(["codigo", "celula_id", "data_utc"]).any():
        raise ValueError("Rótulos duplicados.")
    datas = dias(config)
    permitidas = {dia.isoformat() for dia in datas}
    if not set(rotulos["data_utc"]).issubset(permitidas):
        raise ValueError("Datas fora do protocolo.")
    inicio, fim = datas[0] - timedelta(days=10), datas[-1] - timedelta(days=3)
    arquivos_clima, series, resumo = {}, {}, {}
    entradas = []
    for item in rotulos.itertuples(index=False):
        if not item.mascara_completa:
            continue
        alvo = date.fromisoformat(item.data_utc)
        lat, lon = posicao_power(item.latitude, item.longitude)
        chave = (lat, lon)
        if chave not in series:
            arquivo = (
                PASTA / "clima" / f"{lat:+08.3f}_{lon:+09.3f}_{inicio:%Y%m%d}_{fim:%Y%m%d}.json"
            )
            if not arquivo.is_file():
                series[chave] = None
            else:
                corpo = json.loads(arquivo.read_text(encoding="utf-8"))
                if not validar_power(corpo, lat, lon, inicio, fim):
                    raise ValueError("Coordenadas ou metadados climáticos divergentes.")
                series[chave] = corpo
                arquivos_clima[arquivo.name] = hash_arquivo(arquivo)
        chave_dia = (lat, lon, alvo)
        if chave_dia not in resumo:
            resumo[chave_dia] = (
                caracteristicas_clima(series[chave], alvo) if series[chave] else None
            )
        clima = resumo[chave_dia]
        if clima is None:
            continue
        angulo = (
            2
            * math.pi
            * (alvo.timetuple().tm_yday - 1)
            / (366 if calendar.isleap(alvo.year) else 365)
        )
        entradas.append(
            {
                "pais": item.pais,
                "codigo": item.codigo,
                "conjunto": item.conjunto,
                "celula_id": item.celula_id,
                "data_utc": item.data_utc,
                "alvo_condicional": int(item.alvo_condicional),
                "latitude": item.latitude,
                "longitude": item.longitude,
                "dia_seno": math.sin(angulo),
                "dia_cosseno": math.cos(angulo),
                **clima,
            }
        )
    quadro = pd.DataFrame(entradas)
    if quadro.empty or not np.isfinite(quadro[COLUNAS].to_numpy(dtype=float)).all():
        raise ValueError("Não há entradas completas para avaliação.")
    caminho_modelo = ARTEFATOS / "modelo_grade.joblib"
    relatorio = json.loads((ARTEFATOS / "relatorio_grade.json").read_text(encoding="utf-8"))
    artefato = joblib.load(caminho_modelo)
    if artefato.get("versao") != 2 or artefato.get("sha256_dados") != relatorio.get("sha256_dados"):
        raise ValueError("Modelo e relatório não correspondem.")
    pacote = artefato["modos"]["somente_clima"]
    if pacote["colunas"] != COLUNAS:
        raise ValueError("As colunas do modelo mudaram.")
    with threadpool_limits(limits=1):
        prob = pacote["modelo"].predict_proba(quadro[COLUNAS])[:, 1]
        if pacote["calibrador"] is not None:
            p = np.clip(prob, 1e-6, 1 - 1e-6)
            prob = pacote["calibrador"].predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("Saídas não são probabilidades válidas.")
    quadro["probabilidade_bruta"] = prob
    saida = PASTA / "amostra_avaliacao.parquet"
    quadro.to_parquet(saida, index=False)
    completo = int(rotulos["mascara_completa"].sum())
    manifesto = {
        "sha256_protocolo": hash_arquivo(CONFIG),
        "sha256_modelo": hash_arquivo(caminho_modelo),
        "sha256_rotulos": hash_arquivo(arquivo_rotulos),
        "sha256_amostra": hash_arquivo(saida),
        "sha256_clima": arquivos_clima,
        "total_celulas_dia": len(rotulos),
        "mascaras_completas": completo,
        "mascaras_incompletas": len(rotulos) - completo,
        "sem_clima_completo": completo - len(quadro),
        "amostras_avaliaveis": len(quadro),
    }
    salvar_json(PASTA / "manifesto_avaliacao.json", manifesto)
    print(f"Máscaras completas: {completo}; avaliáveis com clima: {len(quadro)}", flush=True)
    return quadro


def main():
    preparar(ler_config())


if __name__ == "__main__":
    main()
