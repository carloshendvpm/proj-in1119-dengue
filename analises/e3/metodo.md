# Validação temporal do modelo para incidência anual

Para cada ano-alvo de 2019 a 2023, os modelos foram ajustados com uma janela expansiva que termina no ano anterior. Cada linha supervisionada, disponível a partir de 2013, usa somente seu próprio histórico anterior. A unidade de previsão é um município em um ano, no painel fixo de 319 municípios definido pelo Censo 2022.

O alvo é `ln(1 + incidência anual)`. Os modelos supervisionados usam três defasagens anuais e a mediana, o máximo e o desvio-padrão amostral dos valores históricos nessa escala. Região e UF entram como variáveis indicadoras. População e nível de transmissão histórica são usados, respectivamente, no cálculo da incidência e na avaliação por grupos.

- **Mediana histórica:** calcula a mediana na escala de incidência e aplica `log1p` ao resultado.
- **Ridge:** regressão com penalização L2, `alpha=10` e solução por SVD. Os seis preditores numéricos são padronizados usando apenas o treino.
- **Gradient boosting:** loss quadrática, 200 estimadores, taxa de aprendizagem de 0,05, profundidade máxima 2, mínimo de 20 exemplos por folha e semente 221119. Os parâmetros completos estão em [e3.py](e3.py).

**Lacuna da fonte (ES 2021).** O InfoDengue não tem as notificações do Espírito Santo em 2021; a Parte 1 marca esses 9 município-anos como ausentes. Eles não são alvo de treino nem entram na avaliação do corte de 2021 (310 pares nesse ano). Mediana, máximo e desvio-padrão do histórico usam só os anos observados. Nas defasagens, o ano ausente é imputado em `ln(1 + incidência)` pela média de duas estimativas: o ano anterior do município mais a variação mediana dos outros municípios da região, e o ano seguinte menos a variação mediana da região. A segunda só entra quando o ano seguinte é anterior ao alvo da linha; para alvos de 2022 a estimativa é só a primeira. O resultado não fica abaixo de zero. Essa regra foi escolhida depois de comparar alternativas no piloto e está declarada como decisão posterior aos resultados no relatório.

Previsões negativas na escala de ajuste são truncadas em zero. O erro com sinal é observado menos previsto em log. O critério de seleção é a mediana do erro absoluto sobre os 1.595 pares município-ano de cada candidato. Dentro da tolerância de 1e-10, a ordem de desempate é mediana, Ridge e boosting. A calibração relata erros por região, nível histórico e seus cruzamentos, com os níveis recalculados usando apenas o histórico anterior ao ano-alvo.

Os [testes](test_e3.py) e as [sondagens de invariância](invariancia.json) conferem se alterações no ano-alvo e em anos futuros preservam as matrizes de treino e as previsões. As versões dos pacotes estão fixadas em [requirements.lock](requirements.lock).
