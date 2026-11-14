# Prévia gratuita no Render

Este projeto integra a API ao harmonizador V2 e ao modelo regional já treinado. A configuração
`render.yaml` desta branch usa uma instância gratuita para a API e uma atualização experimental
do modelo, com ambientes Python separados para preservar as dependências e os pesos originais.
O plano gratuito suspende a instância após inatividade e apaga seus arquivos ao reiniciá-la.

A API lê as tabelas existentes em `bronze`, `silver` e `gold`. O harmonizador fica desativado
nessa prévia, pois seu armazenamento de arquivos brutos, Parquet e checkpoints precisa persistir.
A previsão é recalculada enquanto a instância está ativa e poderá ficar temporariamente indisponível
após uma suspensão ou reinicialização. O plano gratuito não garante execução contínua.

O serviço precisa das seguintes variáveis privadas no Render:

- `DATABASE_URL`: conexão do banco PostgreSQL existente.
- `FIRMS_MAP_KEY`: chave da NASA FIRMS.
- `EARTHDATA_TOKEN`: token Earthdata para as fontes protegidas e o modelo.
- `EARTHDATA_USERNAME` e `EARTHDATA_PASSWORD`: opcionais, necessários para AppEEARS.
- `PYRO_CORS_ORIGENS`: origens web autorizadas, separadas por vírgula, quando a interface for publicada.

Nunca inclua os valores dessas variáveis no repositório ou nos comandos de exemplo. A cópia local
usada pela API está em `storage/.env`, fora do carregamento automático dos testes e ignorada pelo Git.

Para execução contínua do harmonizador, use `backend.executar` apenas em um ambiente com disco
persistente. Na primeira execução, o conteúdo das tabelas do banco é copiado para o armazenamento
local antes de qualquer sincronização. Execute apenas uma instância de escrita por banco; outros
processos que modifiquem as mesmas partições podem entrar em conflito. O ciclo principal processa
FIRMS e POWER, com ORNL e CMR separados; AppEEARS exige usuário e senha Earthdata. Falhas na
ingestão ou limpeza impedem a atualização da camada final daquele ciclo.

O sistema cria estados diários por célula H3, inclusive para ausência de observação. Esse volume
cresce conforme as regiões e os dias processados. Acompanhe o uso e o limite do banco e do disco
antes de ampliar períodos ou regiões. O primeiro teste para MATOPIBA gerou mais de um milhão de
estados para um mês parcial. Faça backups e mantenha uma única instância de escrita ativa.

Consulte `/live` para saber se o processo está ativo, `/saude` para verificar banco e processamento,
`/docs` para os parâmetros da API e `/api/previsao` para o GeoJSON da previsão válida. Os dados do
modelo são experimentais, referentes ao recorte piloto de MATOPIBA, e representam probabilidade
condicional de detecção sob a hipótese de cobertura completa da máscara futura. Eles não são uma
previsão operacional de incêndio nem uma estimativa nacional.

As regiões disponíveis na camada de dados são as três configuradas em `configs/regions.yaml`.
A lista de países é geográfica e não indica cobertura de dados. No banco examinado, as detecções
existentes eram registros de teste; elas não são apresentadas como observações reais da aplicação.
