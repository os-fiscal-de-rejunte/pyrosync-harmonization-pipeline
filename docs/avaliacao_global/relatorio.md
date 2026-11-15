# Avaliação independente e calibração experimental

Amostra retrospectiva de recortes em 11 países, com quatro semanas de 2026 definidas antes da análise. Os países de teste não foram usados para ajustar ou escolher o calibrador.

Foram examinadas 17.584 células-dia; 10.005 tinham máscara completa e 10.005 também tinham clima completo. As demais 7.579 observações tiveram rótulo desconhecido.

O método escolhido por validação cruzada entre países de calibração foi **sigmoide**. A referência constante usa a prevalência média desses países (0,0647).

| Conjunto | Células-dia | Positivas | Países com duas classes |
|---|---:|---:|---:|
| Calibração | 5.537 | 328 | 5 |
| Teste reservado | 4.468 | 432 | 5 |

| Teste reservado, média por país | Bruto | Calibrado | Referência |
|---|---:|---:|---:|
| Brier, menor é melhor | 0,0654 | 0,0643 | 0,0607 |
| Perda logarítmica, menor é melhor | 0,2682 | 0,2691 | 0,2403 |
| Área ROC, maior é melhor | 0,4157 | 0,4157 | 0,5000 |

| País de teste | Células-dia | Positivas | Brier bruto | Brier calibrado | Área ROC bruta |
|---|---:|---:|---:|---:|---:|
| Canadá | 572 | 2 | 0,0083 | 0,0064 | 0,2886 |
| Chile | 654 | 23 | 0,0348 | 0,0343 | 0,5833 |
| Espanha | 826 | 1 | 0,0070 | 0,0048 | 0,3097 |
| Granada | 77 | 0 | 0,0154 | 0,0101 | não calculável |
| Índia | 1.181 | 50 | 0,0485 | 0,0460 | 0,5146 |
| Zâmbia | 1.158 | 356 | 0,2786 | 0,2844 | 0,3823 |

Na validação cruzada entre países de calibração, os erros Brier médios foram 0,0596 para a saída bruta, 0,0682 para a sigmoide e 0,0701 para a isotônica.

No teste, a diferença média de Brier entre a saída bruta e a calibrada foi 0,0011; o intervalo de 95% por reamostragem dos países foi [-0,0018; 0,0034]. O intervalo correspondente para a área ROC média bruta foi [0,3157; 0,5156]. Esses intervalos são instáveis porque há poucos países e alguns têm pouquíssimos casos positivos.

**Resultado do critério de publicação:** não aprovado. Critérios não atendidos: validacao_cruzada_melhor_que_bruto, auc_media_teste, brier_teste_melhor_que_referencia. O candidato não aprovado não foi aplicado à API e o modelo-base não foi retreinado.

O alvo é detectar ao menos um pixel VIIRS NOAA-20 na célula, condicionado a uma máscara totalmente classificada. Dias incompletos são excluídos, não tratados como ausência de fogo. Os recortes não representam cada país inteiro; países e células são espacial e temporalmente dependentes.

O POWER histórico pode ter sido revisado após a data da previsão simulada. O modelo permanece experimental; as estimativas não são alertas operacionais. A calibração não demonstra generalização global nem transforma uma saída fraca em um modelo discriminativo.

Em Granada não houve nenhum caso positivo nas observações completas; a amostra não permite medir discriminação ou validar uma chance local.

Fontes: [VIIRS/NOAA-20 VJ114A1.002](https://doi.org/10.5067/VIIRS/VJ114A1.002) e [NASA POWER](https://power.larc.nasa.gov/docs/services/).

![Comparação do erro e da discriminação por país](comparacao_modelo.png)

O protocolo, os critérios, os hashes e as métricas completas estão no arquivo JSON associado.
