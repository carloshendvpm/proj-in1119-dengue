# Incidência notificada de dengue em 2024

O estudo mede quanto a incidência de dengue de 2024 se afastou do esperado com base no histórico municipal. Dos 319 municípios analisados, 310 ficaram acima da previsão do Ridge e 202 superaram seu máximo anual de 2010 a 2023. O delineamento é observacional: os testes descrevem diferenças entre grupos de municípios e não identificam causas.

## Dados

As séries semanais vêm do [InfoDengue](../dados/infodengue/) e a população municipal vem do [Censo 2022](../dados/referencia/municipios_censo2022.csv), SIDRA/IBGE, tabela 4709. A extração congelada de 23/11/2026 inclui os municípios com pelo menos 100 mil habitantes no Censo 2022. São 835 semanas por município, de 2010 a 2025, totalizando 266.365 registros semanais e 5.104 observações município-ano. A proposta v4 cita 879 semanas; a diferença são semanas de 2026 de uma extração anterior.

A incidência anual é a soma das notificações do ano epidemiológico por 100 mil habitantes, com população fixa de 2022. A população fixa torna o denominador comparável ao longo da série e deixa de captar mudanças demográficas. Os [dados derivados](../dados/processed/), o [notebook](../analise_dengue.ipynb) e as [figuras e tabelas exploratórias](../resultados/) documentam a preparação.

**Lacuna da fonte: Espírito Santo, 2021.** O InfoDengue não tem as notificações do ES em 2021: os 9 municípios do estado têm de 0 a 74 notificações no ano (Vitória: 11.291 em 2020, 14 em 2021 e 2.540 em 2022), enquanto o boletim da Sesa-ES registra 6.388 notificações só nas semanas 1 a 21. Esses 9 município-anos ficam ausentes. O histórico do ES usa os 13 anos observados, e o tratamento no modelo está em [E3](../analises/e3/metodo.md). Outras 8 quedas bruscas (anos com menos de 5% do menor ano vizinho) foram listadas no notebook, mas não foram conferidas no SINAN e ficam como estão.

**Clima.** O InfoDengue troca a fonte da temperatura na semana 23 de 2023: até 2022 cada semana tem cerca de 70 valores distintos entre os municípios, e depois quase um por município. Por isso a temperatura histórica usa 2010–2022, e a anomalia de 2024 prevista na proposta, que compararia duas fontes, não é usada. Em 2010–2022, 301 municípios têm temperatura em pelo menos 90% das semanas; eles compartilham só 62 séries distintas (estações). A série tem uma queda de cerca de 2 °C em 2016–2019 e 24% de faltantes em 2017, mas a ordem dos municípios se mantém entre os períodos (Spearman global de 0,95 a 0,97; dentro das regiões cai a 0,67 no Centro-Oeste e no Sul; [tabela](../resultados/tabelas/clima_qualidade.csv)).

## Validação temporal e previsão de 2024

A validação retrospectiva de 2019 a 2023 comparou mediana histórica, regressão Ridge e gradient boosting. Cada previsão e cada preditor de treino usaram apenas informação anterior ao respectivo ano-alvo. Os preditores estão descritos na [especificação de E3](../analises/e3/metodo.md). O ES 2021 não é alvo de treino nem entra na avaliação; nas defasagens, ele é imputado só com anos anteriores ao alvo de cada linha.

| Modelo | Erro absoluto mediano de 2019–2023 | Municípios acima da previsão de 2024 |
| --- | ---: | ---: |
| Ridge | 0,906 | 310 |
| Gradient boosting | 0,915 | 311 |
| Mediana histórica | 0,983 | 308 |

A regra de menor erro selecionou o Ridge. A mediana do erro com sinal do Ridge no Sul foi +0,639 em log na validação, o que indica subprevisão já antes de 2024. Em 2024, o erro absoluto mediano dos três modelos ficou entre 2,06 e 2,30, mais que o dobro do habitual ([figura 13](../resultados/figuras/13_validacao.png)).

![Validação](../resultados/figuras/13_validacao.png)

### Excesso e recorde em 2024

O excesso é `ln(1 + incidência observada) − ln(1 + incidência prevista)`; sua exponencial é `(1 + observada)/(1 + prevista)`. A mediana do excesso foi 2,09 em log, ou cerca de 8 vezes o esperado. O recorde exige incidência de 2024 estritamente acima do máximo de 2010 a 2023. A [tabela de 2024](../analises/e4/tabela_2024.csv) registra previsões e resultados por município.

## Hipóteses e resultados

Os níveis de transmissão usam a mediana anual de 2010 a 2023 por 100 mil habitantes: baixa abaixo de 100, média de 100 a 299 e alta a partir de 300 (83, 79 e 157 municípios). O nível de significância é 0,05. O ajuste de Holm vale dentro de cada família: a principal tem os cinco testes de H2 a H5, e há famílias separadas para os pós-testes. Os intervalos de 95% vêm de 4.999 reamostragens por blocos de UF dentro de macrorregião, porque municípios da mesma UF não são independentes. A [tabela de decisões](../analises/e5/decisoes.csv) reúne todos os testes.

| Hipótese | Teste | Efeito [IC 95%] | p | Decisão |
| --- | --- | --- | --- | --- |
| H1 · forma | Shapiro–Wilk | W = 0,995 | 0,32 | não rejeita a normalidade |
| H2 · região | Kruskal–Wallis | ε² = 0,263 [0,174; 0,413] | < 0,001 (Holm) | rejeita |
| | ANOVA de Welch (concordância) | — | < 0,001 | rejeita |
| | Kruskal–Wallis nas médias das 27 UFs | ε² = 0,383 | 0,027 (permutação) | rejeita |
| H3 · transmissão | Van Elteren, baixa × alta dentro da região | δ = 0,584 (sem IC) | < 0,001 (Holm) | rejeita |
| | Mann–Whitney unilateral, baixa > alta | δ = 0,561 [0,386; 0,714] | < 0,001 (Holm) | rejeita |
| | Kruskal–Wallis, 3 níveis | ε² = 0,172 [0,087; 0,273] | < 0,001 (Holm) | rejeita |
| | ANOVA de Welch (concordância) | — | < 0,001 | rejeita |
| H4 · clima e tamanho | Spearman, temperatura 2010–2022 (n = 301) | ρ = −0,454 [−0,600; −0,304] | < 0,001 (Holm) | rejeita |
| | Spearman, população | ρ = −0,024 [−0,147; 0,057] | 0,67 (Holm) | não rejeita |
| | Spearman nas médias das UFs: temperatura (26) e população (27) | ρ = −0,426 e −0,060 | 0,030 e 0,76 | confirma só a temperatura |
| H5 · região e recorde | Qui-quadrado | V = 0,438 [0,352; 0,560] | < 0,001 (Holm) | rejeita |

![H1](../resultados/figuras/14_h1_distribuicao.png)

**H1.** O excesso é compatível com a normal na escala log, então a ANOVA de Welch entra como concordância dos testes de postos, como previa a proposta.

![H2](../resultados/figuras/15_h2_regioes.png)

**H2.** O excesso difere entre regiões. O Sul tem o maior excesso (δ de Cliff Sul × demais = 0,401 [0,221; 0,617]), seguido do Sudeste; a diferença entre os dois não é clara (δ = −0,181 [−0,450; 0,046]). Com a UF como unidade, a diferença se mantém (p = 0,027 por permutação; p assintótico 0,041), e a ordem pela mediana das médias por UF é Sul > Sudeste > Centro-Oeste > Nordeste > Norte.

![H3](../resultados/figuras/16_h3_transmissao.png)

**H3.** O excesso é maior onde a transmissão histórica era baixa, também dentro de cada região. A diferença de Hodges–Lehmann entre baixa e alta é 1,11 em log [0,75; 1,48], cerca de 3 vezes. O pós-teste de Dunn separa os três níveis (Holm: baixa × média p = 0,007; média × alta p < 0,001). O Centro-Oeste fica fora do Van Elteren por ter menos de 5 municípios de transmissão baixa. O efeito de Van Elteren não tem intervalo porque Norte e Sul têm só 2 UFs em um dos lados.

![H4](../resultados/figuras/17_h4_clima_populacao.png)

**H4.** Municípios mais frios tiveram excesso maior; o tamanho do município não se associa ao excesso. Duas ressalvas limitam a leitura da temperatura. Dentro das regiões o sinal não se repete: é negativo no Sudeste (ρ = −0,22) e no Sul (−0,35), próximo de zero no Centro-Oeste e no Nordeste, e positivo no Norte (+0,72). A correlação global acompanha, em boa parte, o gradiente Norte–Sul, que também separa as regiões em H2. E os 301 municípios usam só 62 séries de temperatura, de modo que a amostra efetiva é menor. Por médias de UF a associação se mantém (ρ = −0,426, p = 0,030, 26 UFs). Nesse teste, o excesso médio de cada UF usa todos os seus municípios (os mesmos de H2) e a temperatura média usa só os que têm clima, por isso a tabela de decisões mostra n = 317 nessa linha; usando os mesmos 301 municípios nos dois lados, o resultado muda pouco (ρ = −0,425, p = 0,030).

**H5.** 2024 foi o maior ano da série em 85,5% dos municípios do Sul e em 26,6% dos do Nordeste ([figura 12](../resultados/figuras/12_recorde_regiao.png)).

## Sensibilidade

A análise repetiu os efeitos com a mediana histórica e o gradient boosting como referência, com o excesso dividido pelo erro típico de 2019 a 2023, com tercis históricos, com o segundo maior ano como limiar de recorde e com a temperatura de 2010–2015 e de 2016–2019. A [matriz](../analises/e6/matriz.csv) e as [comparações](../analises/e6/comparacoes.csv) registram cada cenário. Nos cenários de temperatura (10 e 11), a matriz mostra o efeito da população, que não muda por construção; os números da temperatura estão em `comparacoes.csv` (`H4_rho_temp`) e na figura 18.

![Robustez](../resultados/figuras/18_robustez.png)

- As direções dos efeitos não nulos se mantêm em todos os cenários: Sul acima das demais regiões (H2), baixa acima de alta (H3), temperatura negativa (H4). O efeito da população em H4 oscila em torno de zero (de −0,06 a +0,08).
- A magnitude é sensível à referência. Por isso H2, H3 e o efeito da população em H4 aparecem como "sensíveis" na matriz, que marca diferenças acima de ±0,10.
- O efeito da temperatura é estável em quatro de cinco cenários, inclusive antes da queda de 2016–2019 (ρ = −0,44) e durante ela (−0,45). Fica maior só com a mediana histórica (−0,66).
- H5 é estável com o segundo maior ano (V = 0,532).

Efeito da lacuna do ES nos resultados. As duas primeiras colunas vêm de uma reanálise feita antes da versão final do código (fora do repositório; a interpolação ainda mantinha o ES 2021 como alvo de treino, ao contrário da regra adotada); a versão anterior desta análise usava o ES 2021 como dado real, e a imputação por interpolação é a alternativa à regra adotada.

| Medida (Ridge) | Lacuna como dado (versão anterior) | Interpolação 2020–2022 | Regra adotada |
| --- | ---: | ---: | ---: |
| Acima da previsão | 311 | 310 | 310 |
| Excesso mediano (log) | 2,17 | 2,09 | 2,09 |
| Razão observada/prevista no ES | 9,3 a 45,5 | 1,4 a 6,3 | 1,6 a 7,4 |
| H2: ε² | 0,298 | 0,260 | 0,263 |
| H2 por UF: p assintótico | 0,010 | 0,046 | 0,041 |
| H3: δ de Van Elteren | 0,554 | 0,585 | 0,584 |
| H3: Hodges–Lehmann (log) | 1,02 | 1,12 | 1,11 |

A lacuna inflava o excesso do ES, o que favorecia o Sudeste em H2 e enfraquecia H3, porque os 9 municípios são de transmissão alta. As conclusões não mudam com a correção.

## Desvios da proposta

**1. Correção de um defeito da base.** A lacuna do ES 2021 foi encontrada depois da primeira execução. A correção (13 anos de histórico, imputação nas defasagens, exclusão do treino e da avaliação) foi feita depois de ver os resultados da versão anterior, que aparecem na tabela acima.

**2. Testes pré-registrados que faltavam na primeira versão e foram incluídos:** ANOVA de Welch para H2 e H3, repetição de H2 e H4 com médias por UF, Mann–Whitney unilateral e Dunn para H3, e a temperatura histórica em H4.

**3. Decisões analíticas tomadas depois dos resultados:**
- protocolo recongelado depois de ver os resultados ([E5](../analises/e5/congelamento.json), campo `revisao_protocolo`);
- imputação do ES pela variação mediana do Sudeste em vez da interpolação, que fica como sensibilidade;
- p por permutação ao lado do assintótico no teste por UF, que tem só 27 unidades em grupos de 3 a 9; regra: a diferença é confirmada se p < 0,05;
- temperatura de 2010–2022 em vez de 2010–2023, e a anomalia de 2024 fora da H4;
- Van Elteren bilateral como teste principal de H3 (a proposta o tinha como complemento), por causa da confusão entre região e transmissão;
- família principal de Holm com os cinco testes de H2 a H5, em vez de Holm só dentro de H4;
- Ridge com penalidade α = 10 e UF como variáveis indicadoras;
- 835 semanas em vez das 879 citadas na proposta.

## Errata

A [especificação de E3](../analises/e3/metodo.md) tem dois trechos desatualizados, que não foram corrigidos no arquivo porque ele entra no hash de configuração de E3 e alterá-lo exigiria refazer E3–E6:
- ela diz que o critério de seleção usa "1.595 pares município-ano de cada candidato"; o número correto é **1.586**, porque os 9 pares do ES 2021 ficam fora da avaliação (310 pares em 2021, 319 nos demais anos), como mostra `selecao.json` (`pares_por_candidato`);
- ela diz que a regra de imputação do ES foi escolhida "depois de comparar alternativas no piloto"; foi escolhida na **reanálise posterior à primeira execução** da Parte 2, depois de ver os resultados, como declarado em "Desvios da proposta".

Dois textos descritivos em arquivos congelados também ficaram como estavam: o critério de H4 em `analises/e6/conclusoes.csv` não cita o efeito da temperatura (`H4_rho_temp`), e `analises/e5/congelamento.json` fala em "cinco anos" de erro típico, enquanto o ES tem quatro (`analises/e6/congelamento.json` diz isso corretamente).

## Limitações

O estudo usa notificações, não casos confirmados (`casconf` está vazio em toda a base), e o InfoDengue revisa as notificações. A amostra de 2024 já tinha sido explorada no piloto. Os testes por UF têm grupos muito desiguais (de 1 a 78 municípios por UF) e as UFs vizinhas não são independentes. O Ridge subprevê o Sul já antes de 2024, o que deve ser considerado na leitura regional. O clima tem só 62 séries de temperatura para 301 municípios, a fonte não é documentada e há faltantes em 2017. A população fixa de 2022 não capta mudanças demográficas. As estimativas descrevem o recorte de municípios com 100 mil habitantes ou mais.
