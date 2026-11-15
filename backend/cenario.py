import calendar
import math
import re
from datetime import date

from fastapi import HTTPException

from backend.previsao_global import executar_modelo, prever


def calcular_cenario(
    pais, regiao, celula_id, delta_temperatura, delta_umidade, delta_vento, regioes
):
    correspondencia = re.fullmatch(r"global_(\d{1,3})_(\d{1,4})", celula_id)
    if not correspondencia:
        raise HTTPException(400, "Identificador de célula inválido.")
    linha, coluna = map(int, correspondencia.groups())
    if linha >= 720 or coluna >= 1440:
        raise HTTPException(400, "Célula fora da grade.")
    previsao = prever(pais, None, regiao, 1, linha * 1440 + coluna, regioes)
    feicoes = previsao.get("features", [])
    if not feicoes or feicoes[0]["properties"].get("celula_id") != celula_id:
        raise HTTPException(400, "A célula não pertence ao território selecionado.")
    celula = feicoes[0]["properties"]
    clima = celula.get("clima_power")
    if not clima or celula.get("probabilidade_condicional") is None:
        raise HTTPException(503, "Não há clima suficiente para simular esta célula.")
    dia = date.fromisoformat(previsao["inicio_previsto_utc"][:10])
    angulo = (
        2 * math.pi * (dia.timetuple().tm_yday - 1) / (366 if calendar.isleap(dia.year) else 365)
    )
    base = {"latitude": celula["latitude"], "longitude": celula["longitude"],
            "dia_seno": math.sin(angulo), "dia_cosseno": math.cos(angulo), **clima}
    hipotese = dict(base)
    hipotese["clima_T2M"] += delta_temperatura
    hipotese["clima_RH2M"] += delta_umidade
    hipotese["clima_WS10M"] += delta_vento
    if not 0 <= hipotese["clima_RH2M"] <= 100 or hipotese["clima_WS10M"] < 0:
        raise HTTPException(400, "A alteração produziria umidade ou vento fisicamente inválidos.")
    resultado = executar_modelo([base, hipotese])
    return {"baseline": resultado["valores"][0], "scenario": resultado["valores"][1],
            "celula_id": celula_id, "inicio_previsto_utc": previsao["inicio_previsto_utc"],
            "fonte_clima": "NASA POWER", "clima_base": clima,
            "calibrado": resultado.get("calibrado"),
            "aviso": "Simulação hipotética da saída condicional não calibrada do modelo, "
            "treinado apenas em parte do MATOPIBA. Não é chance real de incêndio, "
            "não prevê propagação e não serve para alertas ou decisões operacionais."}
