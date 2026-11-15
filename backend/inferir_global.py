import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ARTEFATOS = RAIZ / "modelo_preditivo" / "modelo" / "artefatos" / "evolucao_grade"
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


def main():
    dados = json.load(sys.stdin)
    caminho = ARTEFATOS / "modelo_grade.joblib"
    relatorio = json.loads((ARTEFATOS / "relatorio_grade.json").read_text(encoding="utf-8"))
    artefato = joblib.load(caminho)
    if artefato.get("versao") != 2 or artefato.get("sha256_dados") != relatorio.get("sha256_dados"):
        raise ValueError("Modelo e relatório não correspondem.")
    pacote = artefato["modos"]["somente_clima"]
    if pacote["colunas"] != COLUNAS:
        raise ValueError("As entradas do modelo mudaram.")
    quadro = pd.DataFrame(dados, columns=COLUNAS, dtype=float)
    if not np.isfinite(quadro.to_numpy()).all():
        raise ValueError("Entradas climáticas incompletas.")
    probabilidades = pacote["modelo"].predict_proba(quadro)[:, 1]
    if pacote["calibrador"] is not None:
        limitado = np.clip(probabilidades, 1e-6, 1 - 1e-6)
        logito = np.log(limitado / (1 - limitado)).reshape(-1, 1)
        probabilidades = pacote["calibrador"].predict_proba(logito)[:, 1]
    if not np.isfinite(probabilidades).all() or ((probabilidades < 0) | (probabilidades > 1)).any():
        raise ValueError("Resultado do modelo inválido.")
    avaliacao = relatorio["modos"]["somente_clima"]["teste"]["espacial"]
    hash_modelo = hashlib.sha256(caminho.read_bytes()).hexdigest()
    avaliacao_global = None
    arquivo_avaliacao = RAIZ / "docs" / "avaliacao_global" / "resultado.json"
    if arquivo_avaliacao.exists():
        documento = json.loads(arquivo_avaliacao.read_text(encoding="utf-8"))
        if documento.get("sha256_modelo") == hash_modelo:
            teste = documento["teste"]
            avaliacao_global = {
                "status_calibrador": documento["status"],
                "paises_de_teste": [item["codigo"] for item in teste["por_pais"]],
                "amostras_teste": teste["n"],
                "positivos_teste": teste["positivos"],
                "auc_media_paises": teste["macro_por_pais"]["bruto"]["roc_auc"],
                "brier_bruto": teste["macro_por_pais"]["bruto"]["brier"],
                "brier_calibrador_candidato": teste["macro_por_pais"]["calibrado"]["brier"],
                "brier_referencia": teste["macro_por_pais"]["referencia"]["brier"],
            }
    print(
        json.dumps(
            {
                "valores": probabilidades.tolist(),
                "calibrado": pacote["calibrador"] is not None,
                "avaliacao_espacial_no_piloto": {"roc_auc": avaliacao.get("roc_auc")},
                "avaliacao_global_independente": avaliacao_global,
                "sha256_modelo": hash_modelo,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
