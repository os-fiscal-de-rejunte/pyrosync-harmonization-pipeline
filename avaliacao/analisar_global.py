import json
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from avaliacao.comum import (
    CONFIG,
    PASTA,
    RAIZ,
    hash_arquivo,
    ler_config,
    posicao_power,
    salvar_json,
)

SAIDA = RAIZ / "docs" / "avaliacao_global"


def pesos_por_pais(dados):
    tamanhos = dados.groupby("codigo")["codigo"].transform("size").to_numpy(dtype=float)
    pesos = 1 / tamanhos
    return pesos / pesos.sum()


def ajustar(tipo, dados):
    p = dados["probabilidade_bruta"].to_numpy(dtype=float)
    y = dados["alvo_condicional"].to_numpy(dtype=int)
    pesos = pesos_por_pais(dados)
    if len(np.unique(y)) != 2:
        raise ValueError("Calibração exige exemplos das duas classes.")
    if tipo == "isotonica":
        modelo = IsotonicRegression(increasing=True, out_of_bounds="clip")
        modelo.fit(p, y, sample_weight=pesos)
        return {
            "tipo": tipo,
            "x": modelo.X_thresholds_.tolist(),
            "y": modelo.y_thresholds_.tolist(),
        }
    if tipo == "sigmoide":
        p = np.clip(p, 1e-6, 1 - 1e-6)
        x = np.log(p / (1 - p))
        prevalencia = float(np.clip(np.sum(pesos * y), 1e-6, 1 - 1e-6))
        intercepto = math.log(prevalencia / (1 - prevalencia)) - float(np.sum(pesos * x))

        def perda(variaveis):
            a, b = variaveis
            z = a * x + b
            return float(np.sum(pesos * (np.logaddexp(0, z) - y * z)) + 1e-6 * a * a)

        resultado = minimize(
            perda, [1.0, intercepto], method="L-BFGS-B", bounds=[(0, None), (None, None)]
        )
        if not resultado.success or not np.isfinite(resultado.x).all():
            raise ValueError("Calibrador sigmoide não convergiu.")
        return {"tipo": tipo, "a": float(resultado.x[0]), "b": float(resultado.x[1])}
    raise ValueError("Tipo de calibrador desconhecido.")


def aplicar(calibrador, probabilidades):
    p = np.asarray(probabilidades, dtype=float)
    if calibrador["tipo"] == "isotonica":
        return np.interp(p, calibrador["x"], calibrador["y"])
    if calibrador["tipo"] == "sigmoide":
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return expit(calibrador["a"] * np.log(p / (1 - p)) + calibrador["b"])
    raise ValueError("Tipo de calibrador desconhecido.")


def metricas(y, probabilidades):
    y, p = np.asarray(y, dtype=int), np.asarray(probabilidades, dtype=float)
    if len(y) == 0:
        return None
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return {
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "negativos": int(len(y) - y.sum()),
        "prevalencia": float(y.mean()),
        "media_prevista": float(p.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
    }


def validacao_cruzada(calibracao):
    paises = sorted(calibracao["codigo"].unique())
    partes = []
    for pais in paises:
        treino = calibracao[calibracao["codigo"] != pais]
        teste = calibracao[calibracao["codigo"] == pais]
        y = teste["alvo_condicional"].to_numpy(dtype=int)
        bruto = teste["probabilidade_bruta"].to_numpy(dtype=float)
        prevalencia = float(treino.groupby("codigo")["alvo_condicional"].mean().mean())
        item = {
            "pais_excluido": pais,
            "bruto": metricas(y, bruto),
            "referencia": metricas(y, np.full(len(y), prevalencia)),
        }
        for tipo in ["sigmoide", "isotonica"]:
            item[tipo] = metricas(y, aplicar(ajustar(tipo, treino), bruto))
        partes.append(item)
    medias = {
        nome: float(np.mean([parte[nome]["brier"] for parte in partes]))
        for nome in ["bruto", "referencia", "sigmoide", "isotonica"]
    }
    escolha = min(["sigmoide", "isotonica"], key=lambda nome: medias[nome])
    return {"dobras": partes, "brier_medio_entre_paises": medias, "candidato": escolha}


def resumo_conjunto(dados, calibrador, referencia):
    p = dados["probabilidade_bruta"].to_numpy(dtype=float)
    y = dados["alvo_condicional"].to_numpy(dtype=int)
    q = aplicar(calibrador, p)
    quadro = dados[["codigo", "pais", "alvo_condicional"]].copy()
    quadro["bruto"] = p
    quadro["calibrado"] = q
    por_pais = []
    for codigo, grupo in quadro.groupby("codigo", sort=True):
        alvo = grupo["alvo_condicional"].to_numpy(dtype=int)
        por_pais.append(
            {
                "codigo": codigo,
                "pais": grupo["pais"].iloc[0],
                "bruto": metricas(alvo, grupo["bruto"]),
                "calibrado": metricas(alvo, grupo["calibrado"]),
                "referencia": metricas(alvo, np.full(len(grupo), referencia)),
            }
        )
    macros = {}
    for coluna in ["bruto", "calibrado", "referencia"]:
        aucs = [x[coluna]["roc_auc"] for x in por_pais if x[coluna]["roc_auc"] is not None]
        macros[coluna] = {
            "brier": float(np.mean([x[coluna]["brier"] for x in por_pais])),
            "log_loss": float(np.mean([x[coluna]["log_loss"] for x in por_pais])),
            "roc_auc": float(np.mean(aucs)) if aucs else None,
            "paises_com_auc": len(aucs),
        }
    diferencas = np.array([x["bruto"]["brier"] - x["calibrado"]["brier"] for x in por_pais])
    rng = np.random.default_rng(42)
    amostras = rng.integers(0, len(diferencas), size=(2000, len(diferencas)))
    intervalo = np.quantile(diferencas[amostras].mean(axis=1), [0.025, 0.975]).tolist()
    aucs_pais = np.array(
        [x["bruto"]["roc_auc"] for x in por_pais if x["bruto"]["roc_auc"] is not None]
    )
    if len(aucs_pais) > 1:
        amostras_auc = rng.integers(0, len(aucs_pais), size=(2000, len(aucs_pais)))
        intervalo_auc = np.quantile(aucs_pais[amostras_auc].mean(axis=1), [0.025, 0.975]).tolist()
    else:
        intervalo_auc = None
    return {
        "n": len(dados),
        "positivos": int(y.sum()),
        "negativos": int(len(y) - y.sum()),
        "paises_com_duas_classes": sum(x["bruto"]["roc_auc"] is not None for x in por_pais),
        "global_por_linha": {
            "bruto": metricas(y, p),
            "calibrado": metricas(y, q),
            "referencia": metricas(y, np.full(len(y), referencia)),
        },
        "macro_por_pais": macros,
        "por_pais": por_pais,
        "intervalo_bootstrap_paises_brier_bruto_menos_calibrado": intervalo,
        "intervalo_bootstrap_paises_auc_bruta": intervalo_auc,
    }


def verificar_criterios(config, cv, calibracao, teste):
    limites = config["criterios_publicacao"]
    macros = teste["macro_por_pais"]
    return {
        "tamanho_calibracao": calibracao["n"] >= limites["minimo_rotulos_por_conjunto"],
        "tamanho_teste": teste["n"] >= limites["minimo_rotulos_por_conjunto"],
        "positivos_calibracao": calibracao["positivos"] >= limites["minimo_positivos_por_conjunto"],
        "positivos_teste": teste["positivos"] >= limites["minimo_positivos_por_conjunto"],
        "negativos_calibracao": calibracao["negativos"] >= limites["minimo_negativos_por_conjunto"],
        "negativos_teste": teste["negativos"] >= limites["minimo_negativos_por_conjunto"],
        "paises_calibracao_com_duas_classes": calibracao["paises_com_duas_classes"]
        >= limites["minimo_paises_com_duas_classes_por_conjunto"],
        "paises_teste_com_duas_classes": teste["paises_com_duas_classes"]
        >= limites["minimo_paises_com_duas_classes_por_conjunto"],
        "validacao_cruzada_melhor_que_bruto": cv["brier_medio_entre_paises"][cv["candidato"]]
        < cv["brier_medio_entre_paises"]["bruto"],
        "auc_media_teste": macros["bruto"]["roc_auc"] is not None
        and macros["bruto"]["roc_auc"] >= limites["auc_minima_teste"],
        "brier_teste_melhor_que_bruto": macros["calibrado"]["brier"] < macros["bruto"]["brier"],
        "brier_teste_melhor_que_referencia": macros["calibrado"]["brier"]
        < macros["referencia"]["brier"],
    }


def montar_relatorio(resultado):
    cv, cal, teste = resultado["validacao_cruzada"], resultado["calibracao"], resultado["teste"]
    qualidade = resultado["qualidade_dados"]

    def inteiro(valor):
        return f"{valor:,}".replace(",", ".")

    def decimal(valor):
        return "não calculável" if valor is None else f"{valor:.4f}".replace(".", ",")

    def tabela_metricas(titulo, campo):
        macro = teste["macro_por_pais"]
        valores = [decimal(macro[chave][campo]) for chave in ("bruto", "calibrado", "referencia")]
        return "| " + titulo + " | " + " | ".join(valores) + " |"

    quantidade_paises = len(cal["por_pais"]) + len(teste["por_pais"])
    linhas = [
        "# Avaliação independente e calibração experimental",
        "",
        f"Amostra retrospectiva de recortes em {quantidade_paises} países, com quatro semanas "
        "de 2026 definidas antes da análise. Os países de teste não foram usados para ajustar "
        "ou escolher o calibrador.",
        "",
        f"Foram examinadas {inteiro(qualidade['total_celulas_dia'])} células-dia; "
        f"{inteiro(qualidade['mascaras_completas'])} tinham máscara completa e "
        f"{inteiro(qualidade['amostras_avaliaveis'])} também tinham clima completo. "
        f"As demais {inteiro(qualidade['mascaras_incompletas'])} observações tiveram "
        "rótulo desconhecido.",
        "",
        "O método escolhido por validação cruzada entre países de calibração foi "
        f"**{cv['candidato']}**. A referência constante usa a prevalência média desses países "
        f"({decimal(resultado['prevalencia_referencia'])}).",
        "",
        "| Conjunto | Células-dia | Positivas | Países com duas classes |",
        "|---|---:|---:|---:|",
    ]
    for nome, conjunto in (("Calibração", cal), ("Teste reservado", teste)):
        linhas.append(
            f"| {nome} | {inteiro(conjunto['n'])} | {inteiro(conjunto['positivos'])} "
            f"| {conjunto['paises_com_duas_classes']} |"
        )
    linhas.extend(
        [
            "",
            "| Teste reservado, média por país | Bruto | Calibrado | Referência |",
            "|---|---:|---:|---:|",
            tabela_metricas("Brier, menor é melhor", "brier"),
            tabela_metricas("Perda logarítmica, menor é melhor", "log_loss"),
            tabela_metricas("Área ROC, maior é melhor", "roc_auc"),
            "",
            "| País de teste | Células-dia | Positivas | Brier bruto | "
            "Brier calibrado | Área ROC bruta |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in teste["por_pais"]:
        bruto, calibrado = item["bruto"], item["calibrado"]
        auc = "não calculável" if bruto["roc_auc"] is None else decimal(bruto["roc_auc"])
        nome_pais = {
            "Canada": "Canadá",
            "Spain": "Espanha",
            "Grenada": "Granada",
            "India": "Índia",
            "Zambia": "Zâmbia",
        }.get(item["pais"], item["pais"])
        linhas.append(
            f"| {nome_pais} | {inteiro(bruto['n'])} | {inteiro(bruto['positivos'])} | "
            f"{decimal(bruto['brier'])} | {decimal(calibrado['brier'])} | {auc} |"
        )
    criterios = resultado["criterios"]
    reprovados = [k for k, v in criterios.items() if not v]
    intervalo = teste["intervalo_bootstrap_paises_brier_bruto_menos_calibrado"]
    intervalo_auc = teste["intervalo_bootstrap_paises_auc_bruta"]
    diferenca = (
        teste["macro_por_pais"]["bruto"]["brier"] - teste["macro_por_pais"]["calibrado"]["brier"]
    )
    descricao_auc = (
        f"[{decimal(intervalo_auc[0])}; {decimal(intervalo_auc[1])}]"
        if intervalo_auc
        else "indisponível"
    )
    linhas += [
        "",
        "Na validação cruzada entre países de calibração, os erros Brier médios foram "
        f"{decimal(cv['brier_medio_entre_paises']['bruto'])} para a saída bruta, "
        f"{decimal(cv['brier_medio_entre_paises']['sigmoide'])} para a sigmoide e "
        f"{decimal(cv['brier_medio_entre_paises']['isotonica'])} para a isotônica.",
        "",
        "No teste, a diferença média de Brier entre a saída bruta e a calibrada foi "
        f"{decimal(diferenca)}; "
        "o intervalo de 95% por reamostragem dos países foi "
        f"[{decimal(intervalo[0])}; {decimal(intervalo[1])}]. "
        f"O intervalo correspondente para a área ROC média bruta foi {descricao_auc}. "
        "Esses intervalos são instáveis porque há poucos países e alguns têm pouquíssimos "
        "casos positivos.",
        "",
        "**Resultado do critério de publicação:** "
        f"{'aprovado' if not reprovados else 'não aprovado'}. "
        f"Critérios não atendidos: {', '.join(reprovados) if reprovados else 'nenhum'}. "
        "O candidato não aprovado não foi aplicado à API e o modelo-base não foi retreinado.",
        "",
        "O alvo é detectar ao menos um pixel VIIRS NOAA-20 na célula, condicionado a uma "
        "máscara totalmente classificada. Dias incompletos são excluídos, não tratados como "
        "ausência de fogo. Os recortes não representam cada país inteiro; países e células "
        "são espacial e temporalmente dependentes.",
        "",
        "O POWER histórico pode ter sido revisado após a data da previsão simulada. "
        "O modelo permanece experimental; as estimativas não são alertas operacionais. "
        "A calibração não demonstra generalização global nem transforma uma saída fraca "
        "em um modelo discriminativo.",
        "",
        "Fontes: [VIIRS/NOAA-20 VJ114A1.002](https://doi.org/10.5067/VIIRS/VJ114A1.002) "
        "e [NASA POWER](https://power.larc.nasa.gov/docs/services/).",
        "",
        "![Comparação do erro e da discriminação por país](comparacao_modelo.png)",
        "",
        "O protocolo, os critérios, os hashes e as métricas completas estão no arquivo JSON "
        "associado.",
        "",
    ]
    granada = next((item for item in teste["por_pais"] if item["codigo"] == "GRD"), None)
    if granada and granada["bruto"]["positivos"] == 0:
        posicao = next(i for i, linha in enumerate(linhas) if linha.startswith("Fontes:"))
        linhas[posicao:posicao] = [
            "Em Granada não houve nenhum caso positivo nas observações completas; "
            "a amostra não permite medir discriminação ou validar uma chance local.",
            "",
        ]
    return "\n".join(linhas)


def analisar(config):
    caminho = PASTA / "amostra_avaliacao.parquet"
    qualidade = json.loads((PASTA / "manifesto_avaliacao.json").read_text(encoding="utf-8"))
    modelo = (
        RAIZ
        / "modelo_preditivo"
        / "modelo"
        / "artefatos"
        / "evolucao_grade"
        / "modelo_grade.joblib"
    )
    if (
        qualidade.get("sha256_protocolo") != hash_arquivo(CONFIG)
        or qualidade.get("sha256_amostra") != hash_arquivo(caminho)
        or qualidade.get("sha256_modelo") != hash_arquivo(modelo)
        or qualidade.get("sha256_rotulos") != hash_arquivo(PASTA / "rotulos.parquet")
    ):
        raise ValueError("Modelo, amostra, rótulos ou protocolo divergiram do manifesto.")
    dados = pd.read_parquet(caminho)
    if dados.duplicated(["codigo", "celula_id", "data_utc"]).any():
        raise ValueError("Amostras duplicadas.")
    calibracao = dados[dados["conjunto"] == "calibracao"].copy()
    teste = dados[dados["conjunto"] == "teste"].copy()
    if set(calibracao["codigo"]) & set(teste["codigo"]) or calibracao.empty or teste.empty:
        raise ValueError("Divisão por países inválida.")
    celulas_cal = set(zip(calibracao["latitude"], calibracao["longitude"], strict=True))
    celulas_teste = set(zip(teste["latitude"], teste["longitude"], strict=True))
    if celulas_cal & celulas_teste:
        raise ValueError("Há células compartilhadas entre calibração e teste.")
    pontos_cal = {posicao_power(lat, lon) for lat, lon in celulas_cal}
    pontos_teste = {posicao_power(lat, lon) for lat, lon in celulas_teste}
    if pontos_cal & pontos_teste:
        raise ValueError("Há pontos climáticos compartilhados entre calibração e teste.")
    cv = validacao_cruzada(calibracao)
    candidato = ajustar(cv["candidato"], calibracao)
    referencia = float(calibracao.groupby("codigo")["alvo_condicional"].mean().mean())
    resumo_calibracao = resumo_conjunto(calibracao, candidato, referencia)
    resumo_teste = resumo_conjunto(teste, candidato, referencia)
    criterios = verificar_criterios(config, cv, resumo_calibracao, resumo_teste)
    resultado = {
        "status": "aprovado" if all(criterios.values()) else "nao_aprovado",
        "carater": "experimental_retrospectivo_nao_operacional",
        "sha256_protocolo": hash_arquivo(CONFIG),
        "sha256_amostra": hash_arquivo(caminho),
        "sha256_modelo": qualidade["sha256_modelo"],
        "qualidade_dados": qualidade,
        "prevalencia_referencia": referencia,
        "validacao_cruzada": cv,
        "calibrador_candidato": candidato,
        "criterios": criterios,
        "calibracao": resumo_calibracao,
        "teste": resumo_teste,
    }
    SAIDA.mkdir(parents=True, exist_ok=True)
    salvar_json(SAIDA / "resultado.json", resultado)
    (SAIDA / "relatorio.md").write_text(montar_relatorio(resultado), encoding="utf-8")
    print("Calibrador candidato:", cv["candidato"])
    print("Brier médio CV:", cv["brier_medio_entre_paises"])
    print("Métricas teste:", resumo_teste["macro_por_pais"])
    print(
        "Resultado:",
        resultado["status"],
        "; critérios não atendidos:",
        [x for x, v in criterios.items() if not v],
    )
    return resultado


if __name__ == "__main__":
    analisar(ler_config())
