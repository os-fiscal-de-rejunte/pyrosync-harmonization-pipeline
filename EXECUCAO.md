# API e processamento no Render

Este projeto integra a API ao harmonizador V2 e ao modelo regional já treinado. Os três
componentes são iniciados no mesmo serviço, com ambientes Python separados para preservar as
dependências e os pesos originais do modelo.

O arquivo `render.yaml` descreve um serviço de 1 CPU e 2 GB com disco persistente. O processamento grava
seus arquivos e checkpoints no disco e lê as tabelas existentes em `bronze`, `silver` e `gold`.
Na primeira execução, o conteúdo dessas tabelas é copiado para o armazenamento local antes de
qualquer sincronização. Execute apenas uma instância de escrita por banco; outros processos que
modifiquem as mesmas partições podem entrar em conflito.

O serviço precisa das seguintes variáveis privadas no Render:

- `DATABASE_URL`: conexão do banco PostgreSQL existente.
- `FIRMS_MAP_KEY`: chave da NASA FIRMS.
- `EARTHDATA_TOKEN`: token Earthdata para as fontes protegidas e o modelo.
- `EARTHDATA_USERNAME` e `EARTHDATA_PASSWORD`: opcionais, necessários para AppEEARS.
- `PYRO_CORS_ORIGENS`: origens web autorizadas, separadas por vírgula, quando a interface for publicada.

Nunca inclua os valores dessas variáveis no repositório ou nos comandos de exemplo. A cópia local
usada pela API está em `storage/.env`, fora do carregamento automático dos testes e ignorada pelo Git.

O ciclo principal processa FIRMS e POWER por região; as máscaras ORNL e CMR são verificadas
separadamente. AppEEARS é executado quando usuário e senha Earthdata estiverem disponíveis. O
intervalo padrão entre ciclos principais é de seis horas após o fim da execução anterior, e a
previsão é atualizada periodicamente com as mesmas verificações de validade do modelo original.
Falhas nas etapas de ingestão ou limpeza impedem a atualização da camada final daquele ciclo.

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
