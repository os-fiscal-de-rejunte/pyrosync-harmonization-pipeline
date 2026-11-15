# Protocolo de avaliação independente

A avaliação usa o artefato existente no modo `somente_clima`. O modelo-base não é ajustado. Os países, recortes, datas e critérios de liberação são definidos em `configs/avaliacao_global.json` antes da análise. A amostra é intencional e exploratória: representa recortes de cada país, não o território nacional nem uma amostra estatística de todos os ecossistemas.

Os rótulos vêm de máscaras diárias NOAA-20 VJ114A1.002, independentes dos anos e do recorte usados no treinamento. Cada célula mede 0,25 grau. Uma célula é positiva quando há ao menos um pixel de fogo, e negativa quando não há nenhum, somente se todos os pixels esperados tiverem classificação válida. Nuvens, pixels sem classificação ou grânulos ausentes tornam o rótulo desconhecido. A célula é selecionada se intersecta o país, como na API; o rótulo se refere à célula inteira, que pode atravessar fronteiras ou incluir mar.

As variáveis meteorológicas vêm da NASA POWER e seguem a API publicada: temperatura, umidade, vento e umidade do solo são médias em D-10 a D-3, enquanto a precipitação é acumulada no mesmo período. A consulta histórica atual pode conter revisões e não comprova que os mesmos valores estavam disponíveis no momento de uma previsão real. A avaliação é retrospectiva.

Os países de calibração não aparecem no teste. A escolha do calibrador é feita apenas nos países de calibração, por validação cruzada que deixa um país inteiro de fora por vez. O teste independente compara saída bruta, saída calibrada e uma referência constante derivada somente dos países de calibração, usando Brier, perda logarítmica e área ROC quando as duas classes existem. Também são apresentados contagens, métricas e cobertura por país.

A publicação do calibrador depende dos limiares predefinidos de tamanho, representação das duas classes, discriminação e melhora de Brier sobre a saída bruta e a referência no conjunto reservado. A calibração não corrige falta de capacidade de discriminação nem demonstra generalização mundial. Se os critérios falharem, os resultados e o calibrador candidato são preservados para análise, sem apresentar a API como validada.

Para reproduzir a coleta, configure `EARTHDATA_TOKEN` no ambiente ou no arquivo local `storage/.env`. Em um ambiente Python 3.11 com as dependências de `modelo_preditivo/modelo/requirements.txt`, execute nesta ordem:

```text
python -m avaliacao.coletar_global catalogar
python -m avaliacao.coletar_global baixar
python -m avaliacao.coletar_global clima
python -m avaliacao.mascaras_globais
python -m avaliacao.preparar_global
python -m avaliacao.analisar_global
python -m avaliacao.visualizar_global
```

O último comando também exige `matplotlib`. Os grânulos, dados meteorológicos, rótulos por célula e arquivos intermediários ficam em `storage/avaliacao_global`, fora do Git. Os catálogos, hashes de entrada, conjunto avaliado e hashes do protocolo e do modelo permitem auditar a execução sem registrar credenciais no repositório.
