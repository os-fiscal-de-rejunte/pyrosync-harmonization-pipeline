# Previsão experimental fora do piloto

`GET /api/previsao` sem filtros mantém a previsão existente para a grade piloto do MATOPIBA. Com `pais`, `regiao` ou `area`, a API solicita clima local à NASA POWER e aplica o modo `somente_clima` do artefato já treinado. Nenhum novo treinamento é realizado.

Exemplo: `GET /api/previsao?pais=Grenada&regiao=Saint%20George`. Países são aceitos por nome ou código ISO; `regiao` aceita estados e províncias; `area` aceita `oeste,sul,leste,norte`. A resposta é um GeoJSON com células de 0,25 grau que intersectam a seleção. Na primeira consulta, deixe `cursor` em branco ou use `0`. Por padrão são retornadas até oito células; informe `limite` entre 1 e 8. Se `proximo_cursor` não for nulo, informe esse valor na próxima consulta com os mesmos filtros. Ao trocar país, região ou área, volte a deixar `cursor` em branco ou use `0`.

Quando um cursor estiver fora da grade ou depois da última célula da seleção, a API reinicia na primeira página e informa o ajuste em `cursor_reiniciado`, `cursor_aplicado` e `aviso_paginacao`. Se `proximo_cursor` for nulo, a página atual já é a última.

A previsão se refere ao próximo dia UTC. As variáveis climáticas seguem o preparo usado no treinamento: oito dias entre D-10 e D-3; chuva acumulada e médias das demais variáveis. A temperatura, umidade, vento, precipitação e umidade do solo são consultados na resolução da NASA POWER. Quando qualquer variável necessária falta, a célula retorna `dados_insuficientes` e probabilidade nula.

O campo `probabilidade_condicional` é a saída do modelo para detectar ao menos um pixel VIIRS NOAA-20 na célula, condicionada à classificação integral da máscara futura. A célula pode conter mar ou áreas fora da região selecionada. O valor não é uma probabilidade para o país ou a região administrativa inteira e não deve ser agregado somando ou fazendo média das células.

O modelo foi treinado e testado retrospectivamente apenas em uma pequena área do MATOPIBA. O modo climático não está calibrado; em seu teste espacial dentro do piloto, a área sob a curva ROC foi aproximadamente 0,49. A aplicação em outros locais é uma extrapolação sem validação local e não deve ser interpretada como uma chance confiável de incêndio nem usada para alertas operacionais. A resposta inclui o desempenho espacial no piloto, a identificação do modelo e o status experimental.

Uma [avaliação independente em recortes de 11 países](avaliacao_global/relatorio.md) testou um calibrador candidato. Ele não atendeu aos critérios predefinidos de liberação, portanto não foi aplicado à API. A resposta identifica esse resultado em `avaliacao_global_independente` quando o hash do modelo corresponde ao avaliado.
