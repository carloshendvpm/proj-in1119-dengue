from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analise_dengue import (
    ANOS, agregar_anual, caracteristicas_historicas, classificar_transmissao, incidencia,
    inicio_semana, ler_infodengue, remover_duplicatas, semanas_no_ano, validar_semanas,
    variaveis_climaticas,
)

RAIZ = Path(__file__).resolve().parents[1]


def test_calendario_epidemiologico():
    assert sum(semanas_no_ano(ano) for ano in ANOS) == 835
    assert [ano for ano in ANOS if semanas_no_ano(ano) == 53] == [2014, 2020, 2025]
    assert inicio_semana(2024, 1) == pd.Timestamp("2023-12-31")


def test_validacao_das_semanas():
    df = pd.DataFrame({"semana_epi": [202401, 202552], "data_inicio_semana": ["2023-12-31", "2025-12-21"]})
    assert validar_semanas(df).ano_epi.tolist() == [2024, 2025]
    with pytest.raises(ValueError, match="não existe"):
        validar_semanas(df.assign(semana_epi=[202453, 202552]))
    with pytest.raises(ValueError, match="não corresponde"):
        validar_semanas(df.assign(data_inicio_semana=["2024-01-01", "2025-12-21"]))


def test_leitura_usa_notificacoes_e_rejeita_casos_invalidos(tmp_path):
    arquivo = tmp_path / "fonte.csv"
    cabecalho = "data_iniSE,SE,casos,casos_est,tempmed,umidmed,Localidade_id\n"
    arquivo.write_text(cabecalho + "2023-12-31,202401,10,999,27.5,80,0\n")
    assert ler_infodengue(arquivo, "2611606").casos_semanais.tolist() == [10]
    arquivo.write_text(cabecalho + "2023-12-31,202401,-1,999,27.5,80,0\n")
    with pytest.raises(ValueError, match="casos"):
        ler_infodengue(arquivo, "2611606")


def test_duplicatas(semanal):
    semanal = semanal.assign(arquivo_fonte="fonte.csv", linha_fonte=range(len(semanal)))
    repetida = semanal.iloc[:1].assign(arquivo_fonte="outro.csv")
    assert len(remover_duplicatas(pd.concat([semanal, repetida]))) == len(semanal)
    with pytest.raises(ValueError, match="divergentes"):
        remover_duplicatas(pd.concat([semanal, repetida.assign(casos_semanais=99)]))


def test_soma_anual_e_ano_incompleto(semanal, municipios):
    anual = agregar_anual(semanal, municipios)
    assert anual.loc[anual.ano_epi == 2014, "casos_anuais"].item() == 530  # ano com SE 53
    assert anual.incidencia_anual.iloc[0] == incidencia(520, 100_000)
    incompleto = agregar_anual(semanal[semanal.semana_epi != 202401], municipios)
    ano_2024 = incompleto[incompleto.ano_epi == 2024].iloc[0]
    assert ano_2024.casos_observados == 510
    assert pd.isna(ano_2024.casos_anuais) and pd.isna(ano_2024.incidencia_anual)


def test_classificacao_nos_cortes():
    niveis = classificar_transmissao(pd.Series([0, 99.9, 100, 299.9, 300, np.nan]))
    assert niveis[:5].tolist() == ["baixa", "baixa", "media", "media", "alta"]
    assert pd.isna(niveis[5])


@pytest.fixture
def anual():
    return pd.DataFrame({"codigo_ibge": "2611606", "ano_epi": list(ANOS),
                         "incidencia_anual": [*range(10, 150, 10), 200.0, 999.0]})


def test_historico_e_recorde(anual, municipios):
    df = caracteristicas_historicas(anual, municipios).iloc[0]
    assert (df.inc_hist_mediana, df.inc_hist_min, df.inc_hist_max) == (75, 10, 140)
    assert df.inc_hist_dp == pytest.approx(np.std(range(10, 150, 10), ddof=1))
    assert df.nivel_transmissao == "baixa"
    assert df.recorde_2024

    empate = anual.copy()
    empate.loc[empate.ano_epi == 2024, "incidencia_anual"] = 140
    assert not caracteristicas_historicas(empate, municipios).recorde_2024.iloc[0]

    lacuna = caracteristicas_historicas(anual[anual.ano_epi != 2010], municipios).iloc[0]
    assert pd.isna(lacuna.inc_hist_mediana) and pd.isna(lacuna.recorde_2024)


def test_cobertura_climatica(semanal, municipios):
    semanal.loc[semanal.ano_epi == 2024, "temperatura"] = 28.0
    clima = variaveis_climaticas(semanal, municipios).iloc[0]
    assert (clima.temp_hist, clima.anom_temp, clima.cobertura_clima) == (25, 3, 1)

    # 18 de 20 semanas (90%) ainda vale; semana sem linha conta como faltante.
    inicio_2024 = (semanal.ano_epi == 2024) & (semanal.semana <= 2)
    semanal = semanal[~inicio_2024].copy()
    assert variaveis_climaticas(semanal, municipios).anom_temp.iloc[0] == 3

    semanal.loc[(semanal.ano_epi == 2024) & (semanal.semana == 3), "temperatura"] = np.nan
    clima = variaveis_climaticas(semanal, municipios).iloc[0]
    assert clima.cobertura_clima == pytest.approx(0.85)
    assert pd.isna(clima.anom_temp) and clima.temp_hist == 25


def test_notebook_reproduz_os_csvs(execucao):
    pasta, ns = execucao
    bruto = pd.concat(pd.read_csv(arquivo, usecols=["SE", "casos"]).assign(codigo_ibge=arquivo.stem)
                      for arquivo in (RAIZ / "dados/infodengue").glob("*.csv"))
    casos_por_ano = bruto.groupby(["codigo_ibge", bruto.SE // 100]).casos.sum()
    anual = ns["anual"].set_index(["codigo_ibge", "ano_epi"]).casos_anuais
    assert ns["semanal"].codigo_ibge.nunique() == 319
    assert anual.sort_index().tolist() == casos_por_ano.sort_index().tolist()
    for arquivo in (RAIZ / "dados/processed").glob("*.csv"):
        assert (pasta / "dados/processed" / arquivo.name).read_bytes() == arquivo.read_bytes()
    assert len(list((pasta / "resultados/figuras").glob("*.png"))) == 11
