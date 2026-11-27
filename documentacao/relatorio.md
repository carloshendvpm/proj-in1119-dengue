# Incidência notificada de dengue em 2024

O estudo mede quanto a incidência de dengue de 2024 se afastou do esperado com base no histórico municipal. Dos 319 municípios analisados, 311 ficaram acima da previsão do Ridge e 202 superaram seu máximo anual de 2010 a 2023. O delineamento é observacional e os contrastes por grupo são exploratórios.

## Dados

As séries semanais vêm do [InfoDengue](../dados/infodengue/) e a população municipal vem do [Censo 2022](../dados/referencia/municipios_censo2022.csv), SIDRA/IBGE, tabela 4709. A extração congelada de 23/11/2026 inclui os municípios com pelo menos 100 mil habitantes no Censo 2022. São 835 semanas completas por município, de 2010 a 2025, totalizando 266.365 registros semanais e 5.104 observações município-ano. A proposta v4 cita 879 semanas. Os resultados usam a extração congelada de 835 semanas.

A incidência anual é a soma das notificações do ano epidemiológico por 100 mil habitantes, com população municipal fixa de 2022. Os casos notificados estão preenchidos em toda a base. A população fixa torna o denominador comparável ao longo da série e deixa de captar mudanças demográficas. Os [dados derivados](../dados/processed/), o [notebook](../analise_dengue.ipynb) e as [figuras e tabelas exploratórias](../resultados/) documentam a preparação.

## Validação temporal e previsão de 2024

A validação retrospectiva de 2019 a 2023 comparou mediana histórica, regressão Ridge e gradient boosting. Cada previsão e cada preditor de treino usaram apenas informação anterior ao respectivo ano-alvo. A população participou do cálculo da incidência. Os modelos usaram os preditores históricos e geográficos descritos na [especificação de E3](../analises/e3/metodo.md).

| Modelo | Erro absoluto mediano de 2019–2023 | Municípios acima da previsão de 2024 |
| --- | ---: | ---: |
| Ridge | 0,928771 | 311 |
| Gradient boosting | 0,929197 | 311 |
| Mediana histórica | 0,990743 | 308 |

A regra de menor erro selecionou Ridge na janela de validação. A vantagem de 0,000426 sobre boosting foi pequena, com IC de 95% para a diferença Ridge menos boosting de −0,0503 a +0,0362 (2.000 reamostragens por município, semente 42). A mediana do erro com sinal do Ridge no Sul foi +0,639 em log na validação, o que indica subprevisão anterior a 2024.

### Excesso e recorde em 2024

A previsão de 2024 foi produzida com dados até 2023. O excesso é `ln(1 + incidência observada) − ln(1 + incidência prevista)`. Sua exponencial equivale a `(1 + observada)/(1 + prevista)`. O recorde exige incidência de 2024 estritamente acima do máximo anual de 2010 a 2023. A [validação temporal](../analises/e3/validacao_temporal.csv), a [calibração](../analises/e3/calibracao.csv) e a [tabela de 2024](../analises/e4/tabela_2024.csv) registram as previsões e os resultados por município.

## Hipóteses e resultados

Os níveis históricos usam a mediana anual de 2010 a 2023 por 100 mil habitantes. As faixas são baixa abaixo de 100, média de 100 a menos de 300 e alta a partir de 300. H3 compara baixa e alta transmissão dentro de macrorregiões com pelo menos cinco municípios por grupo e exige pelo menos duas macrorregiões elegíveis.

Os valores de p municipais são referências exploratórias. O ajuste de Holm foi aplicado à família principal de H2 a H5 e separadamente às famílias secundárias. Os intervalos percentis de 95% condicionam às previsões já obtidas e usam 4.999 reamostragens por blocos de UF dentro de macrorregião. São relatados quando pelo menos 95% das réplicas são válidas e o menor componente tem pelo menos três UFs. Componentes com menos de dez UFs produzem intervalos discretizados.

| Hipótese | Resultado principal na referência Ridge |
| --- | --- |
| H1 · Forma do excesso | Shapiro–Wilk W = 0,996. Assimetria de −0,013 na escala log, com finalidade diagnóstica. |
| H2 · Região | Kruskal–Wallis com ε² ordinal de 0,298 e IC de 95% [0,195, 0,483]. O contraste de Cliff Sul × demais foi +0,375. |
| H3 · Transmissão histórica | Van Elteren bilateral com δ estratificado de +0,554 em 217 municípios de quatro macrorregiões. O IC ficou indisponível, com 4.233 de 4.999 réplicas válidas e dois blocos no menor estrato-lado. |
| H4 · População | Spearman de −0,011 e IC de 95% [−0,111, +0,063]. O diagnóstico dentro das UFs usou postos padronizados. |
| H5 · Região e recorde | V de Cramér de 0,438 e IC de 95% [0,352, 0,560]. A proporção de recordes foi de 85,5% no Sul e de 26,6% no Nordeste. |

A análise climática de H4 foi suspensa após a identificação de uma descontinuidade na [série de temperatura em 2023](../dados/diagnosticos/temperatura-2023.csv). O diagnóstico de qualidade também registrou [valores de umidade acima de 100%](../dados/diagnosticos/umidade-acima-100.csv).

## Sensibilidade e interpretação

A análise repetiu os contrastes com a mediana histórica, o gradient boosting, o excesso Ridge dividido pelo erro típico de 2019 a 2023, tercis históricos e o segundo maior ano como limiar de recorde. O excesso dividido pelo erro típico é adimensional. A [matriz de sensibilidade](../analises/e6/matriz.csv) registra as estimativas e a aplicabilidade de cada cenário. Os [parâmetros de E5](../analises/e5/congelamento.json) e [E6](../analises/e6/congelamento.json) detalham sementes, margens e regras de comparação.

- O contraste Sul × demais de H2 e o contraste baixa × alta de H3 preservaram a direção nos cenários comparáveis, com magnitude sensível ao modelo e à escala.
- H4 apresentou efeitos pequenos e sensíveis à definição do excesso.
- A estabilidade de H5 ficou perto da margem de 0,10 na troca para o segundo maior ano. O V de Cramér passou de 0,438 a 0,532.

A amostra de 2024 já havia sido explorada no piloto. A dependência entre UFs vizinhas permanece como limitação, assim como a revisão de notificações pela fonte. A leitura regional deve considerar a subprevisão histórica do Ridge no Sul. As estimativas descrevem o recorte estudado e o delineamento deixa as causas do excesso em aberto.
