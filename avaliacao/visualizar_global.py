import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from avaliacao.analisar_global import SAIDA


def principal():
    resultado = json.loads((SAIDA / "resultado.json").read_text(encoding="utf-8"))
    teste = resultado["teste"]
    cores = {"bruto": "#496d91", "calibrado": "#e59741", "referencia": "#929eaa"}
    fig, eixos = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Avaliação independente do modelo", fontsize=19, fontweight="bold", x=0.08, ha="left"
    )
    fig.text(
        0.08,
        0.91,
        "Recortes em países reservados para teste · máscaras VIIRS NOAA-20 · 2026",
        fontsize=10.5,
        color="#596775",
    )
    eixo = eixos[0]
    nomes = ["Modelo bruto", "Calibrador candidato", "Referência constante"]
    chaves = ["bruto", "calibrado", "referencia"]
    valores = [teste["macro_por_pais"][x]["brier"] for x in chaves]
    barras = eixo.barh(nomes, valores, color=[cores[x] for x in chaves], height=0.58)
    eixo.invert_yaxis()
    eixo.set_title(
        "Erro de Brier médio por país", loc="left", fontsize=12, fontweight="bold", pad=18
    )
    eixo.set_xlabel("Menor é melhor", color="#596775")
    eixo.set_xlim(0, max(valores) * 1.3)
    eixo.grid(axis="x", color="#e6e9ec", linewidth=0.8)
    eixo.set_axisbelow(True)
    for barra, valor in zip(barras, valores, strict=True):
        eixo.text(
            valor + 0.0015,
            barra.get_y() + barra.get_height() / 2,
            f"{valor:.4f}".replace(".", ","),
            va="center",
            fontsize=10,
        )
    eixo = eixos[1]
    paises = teste["por_pais"]
    posicoes = np.arange(len(paises))
    nomes_paises = {
        "Canada": "Canadá",
        "Chile": "Chile",
        "Spain": "Espanha",
        "Grenada": "Granada",
        "India": "Índia",
        "Zambia": "Zâmbia",
    }
    for i, item in enumerate(paises):
        auc = item["bruto"]["roc_auc"]
        if auc is None:
            eixo.text(0.535, i, "sem casos positivos", va="center", fontsize=9, color="#66737f")
        else:
            eixo.scatter([auc], [i], s=65, color=cores["bruto"], zorder=3)
            eixo.text(
                min(auc + 0.025, 0.98), i, f"{auc:.2f}".replace(".", ","), va="center", fontsize=9
            )
    eixo.axvline(0.5, color="#b1bac4", linestyle="--", linewidth=1.2)
    eixo.set_yticks(
        posicoes,
        [
            f"{nomes_paises.get(x['pais'], x['pais'])}  (positivos: {x['bruto']['positivos']})"
            for x in paises
        ],
    )
    eixo.invert_yaxis()
    eixo.set_xlim(0, 1)
    eixo.set_xlabel("Área ROC · 0,50 equivale ao acaso", color="#596775")
    eixo.set_title(
        "Discriminação do modelo bruto", loc="left", fontsize=12, fontweight="bold", pad=18
    )
    eixo.grid(axis="x", color="#e6e9ec", linewidth=0.8)
    eixo.set_axisbelow(True)
    for eixo in eixos:
        eixo.xaxis.set_major_formatter(
            FuncFormatter(lambda valor, _: f"{valor:g}".replace(".", ","))
        )
        for borda in eixo.spines.values():
            borda.set_visible(False)
        eixo.tick_params(length=0, labelsize=9, colors="#344352")
    fig.text(
        0.08,
        0.045,
        "Amostra exploratória; poucos casos positivos em alguns países. "
        "As células e os dias não são observações independentes.",
        fontsize=9,
        color="#596775",
    )
    fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.17, wspace=0.7)
    fig.savefig(SAIDA / "comparacao_modelo.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    principal()
