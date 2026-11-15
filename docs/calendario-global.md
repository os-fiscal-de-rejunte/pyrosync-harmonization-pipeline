# Calendário global de detecções

`GET /api/calendario` consulta a NASA FIRMS sob demanda. Informe `inicio` e `fim` no formato `AAAA-MM-DD`. As datas representam os dias de aquisição em UTC. Sem filtro geográfico, a consulta cobre o mundo.

Filtros opcionais:

- `pais`: nome do país em português, inglês ou espanhol, ou código ISO. Exemplos: `Brasil`, `Estados Unidos`, `FRA`.
- `regiao`: nome de estado ou província, como `Bahia`, `São Paulo` ou `California`, ou identificador de uma das regiões configuradas. Se o nome for ambíguo, informe também `pais`.
- `area`: retângulo `oeste,sul,leste,norte`, em graus decimais. Um oeste maior que leste representa uma área que cruza o antimeridiano. Pode ser combinado com país e região; nesse caso, é consultada a interseção.
- `sensor`: `MODIS` ou `VIIRS`. Sem esse filtro, os dois são consultados.
- `processamento`: `SP` ou `NRT`. Sem esse filtro, é escolhido SP quando disponível e NRT nos demais dias, para cada instrumento.
- `max_dias`: tamanho da página, de 1 a 31 dias, com padrão 5. A NASA limita cada solicitação individual a cinco dias, então períodos maiores são divididos internamente.

O campo `registros` contém totais por mês e família de sensor; `dias` contém totais diários. Os totais se referem somente ao intervalo entre `inicio` e `fim_consultado` da resposta. Para obter o restante, repita a consulta com `inicio` igual a `proximo_inicio`, preservando `fim` e os outros filtros. Repita até que `resultado_completo` seja verdadeiro. Some os totais das páginas que pertençam ao mesmo mês.

`disponibilidade` identifica os períodos e instrumentos sem produtos disponíveis, assim como a fonte SP ou NRT efetivamente usada. Não se deve interpretar a ausência de detecções como prova de que não houve fogo ou que a região inteira foi observada. Datas futuras não possuem observações e são rejeitadas. As séries históricas dependem do início e da disponibilidade de cada sensor na NASA.

Essa consulta global traz contagens de produtos FIRMS diretamente, sem salvá-las no banco e sem aplicar o harmonizador. A resposta informa `camada: firms_consulta_direta`; o parâmetro antigo `camada` permanece aceito apenas por compatibilidade. As rotas de focos e células continuam consultando as camadas do banco e estão limitadas ao que o harmonizador carregou.

Os limites de países e de estados ou províncias são provenientes do [Natural Earth](https://www.naturalearthdata.com/), em domínio público, em escala cartográfica. São aproximados e não substituem limites oficiais. Para regiões sem nome nessa base, utilize o retângulo do mapa em `area`.
