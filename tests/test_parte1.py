from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analise_dengue import (
    ANOS, agregar_anual, caracteristicas_historicas, classificar_transmissao, incidencia,
    inicio_semana, ler_infodengue, qualidade_clima, quedas_suspeitas, remover_duplicatas, semanas_no_ano, validar_semanas,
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

    # 13 dos 14 anos ainda valem; com 12, os resumos e o recorde ficam ausentes.
    um_ano = caracteristicas_historicas(anual[anual.ano_epi != 2010], municipios).iloc[0]
    assert um_ano.inc_hist_mediana == 80 and um_ano.recorde_2024
    lacuna = caracteristicas_historicas(anual[~anual.ano_epi.isin([2010, 2011])], municipios).iloc[0]
    assert pd.isna(lacuna.inc_hist_mediana) and pd.isna(lacuna.recorde_2024)


def test_lacuna_da_fonte(semanal, municipios):
    es = municipios.assign(uf="ES")
    anual = agregar_anual(semanal, es)
    ano_2021 = anual[anual.ano_epi == 2021].iloc[0]
    assert ano_2021.lacuna_fonte and not ano_2021.ano_completo
    assert ano_2021.casos_observados == 520 and pd.isna(ano_2021.casos_anuais)
    assert not anual[anual.ano_epi != 2021].lacuna_fonte.any()
    hist = caracteristicas_historicas(anual, es).iloc[0]
    assert hist.n_anos_hist == 13 and hist.inc_hist_mediana == incidencia(520, 100_000)


def test_quedas_suspeitas():
    casos = {2019: 1000, 2020: 2000, 2021: 40, 2022: 900, 2023: 50, 2024: 60}
    anual = pd.DataFrame({"codigo_ibge": "3205309", "municipio": "Vitória", "uf": "ES", "regiao": "Sudeste",
                          "ano_epi": list(casos), "casos_observados": list(casos.values()), "lacuna_fonte": False})
    quedas = quedas_suspeitas(anual)
    # 2021 tem 40 < 5% de 900; 2023 não conta porque o vizinho 2024 tem menos de 100.
    assert quedas.ano_epi.tolist() == [2021]
    assert (quedas.casos_ano_anterior.item(), quedas.casos_ano_seguinte.item()) == (2000, 900)


def test_temp_hist_ignora_2023(semanal, municipios):
    # A fonte do clima muda na SE 202323: 2023 não entra na temperatura histórica.
    semanal.loc[semanal.ano_epi == 2023, "temperatura"] = 40.0
    assert variaveis_climaticas(semanal, municipios).temp_hist.iloc[0] == 25


def test_qualidade_clima(semanal):
    # Três municípios da mesma região, com temperaturas de ordem conhecida em cada período.
    base = {"A": 20.0, "B": 22.0, "C": 24.0}
    partes, cadastro = [], []
    for i, (nome, t0) in enumerate(base.items()):
        d = semanal.drop(columns=["municipio", "uf", "regiao", "pop2022"]).copy()
        d["codigo_ibge"] = f"000000{i}"
        d["temperatura"] = np.select(
            [d.ano_epi.between(2010, 2015), d.ano_epi.between(2016, 2019)],
            [t0, t0 - 2], default=48.0 - t0)  # 2020–2022 em ordem invertida
        partes.append(d)
        cadastro.append({"codigo_ibge": f"000000{i}", "regiao": "Nordeste", "clima_suficiente": True})
    todos = pd.concat(partes, ignore_index=True)
    todos.loc[(todos.codigo_ibge == "0000002") & (todos.ano_epi == 2017), "temperatura"] = np.nan

    q = qualidade_clima(todos, pd.DataFrame(cadastro))
    valor = lambda bloco, chave: q.query("bloco == @bloco and chave == @chave").valor.iloc[0]

    assert valor("media_anual", "2010") == 22
    assert valor("faltante_pct", "2010") == 0
    assert valor("faltante_pct", "2017") == pytest.approx(100 / 3)
    assert valor("valores_distintos_por_semana", "2010") == 3
    assert valor("spearman_2010_2015_vs_2016_2019", "global") == pytest.approx(1)
    assert valor("spearman_2010_2015_vs_2020_2022", "global") == pytest.approx(-1)
    assert valor("spearman_2010_2015_vs_2020_2022", "Nordeste") == pytest.approx(-1)
    assert valor("deslocamento_2016_2019_menos_2010_2015", "mediana") == pytest.approx(-2)
    assert valor("cobertura_2016_2019", "mediana") == 1 and valor("cobertura_2016_2019", "min") < 1
    assert valor("series_distintas", "municipios_clima_suficiente") == 3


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
    # A cobertura exigida é só a do histórico: a anomalia perde o valor, o município não sai.
    assert clima.cobertura_clima == 1 and clima.clima_suficiente
    assert pd.isna(clima.anom_temp) and clima.temp_hist == 25


def test_subperiodos_do_clima(semanal, municipios):
    semanal.loc[semanal.ano_epi.between(2010, 2015), "temperatura"] = 20.0
    semanal.loc[semanal.ano_epi.between(2016, 2019), "temperatura"] = 18.0
    clima = variaveis_climaticas(semanal, municipios).iloc[0]
    assert (clima.temp_2010_2015, clima.temp_2016_2019) == (20, 18)

    # Os dois subperíodos só valem nos municípios com histórico suficiente (mesma amostra pareada).
    semanal.loc[semanal.ano_epi.isin([2020, 2021, 2022]), "temperatura"] = np.nan
    clima = variaveis_climaticas(semanal, municipios).iloc[0]
    assert not clima.clima_suficiente and pd.isna(clima.temp_2010_2015) and pd.isna(clima.temp_2016_2019)


def test_historico_climatico_insuficiente(semanal, municipios):
    semanal.loc[semanal.ano_epi.isin([2010, 2011, 2012]), "temperatura"] = np.nan  # cerca de 23% faltante
    clima = variaveis_climaticas(semanal, municipios).iloc[0]
    assert not clima.clima_suficiente and clima.cobertura_clima < 0.9 and pd.isna(clima.temp_hist)


def test_notebook_reproduz_os_csvs(execucao):
    pasta, ns = execucao
    bruto = pd.concat(pd.read_csv(arquivo, usecols=["SE", "casos"]).assign(codigo_ibge=arquivo.stem)
                      for arquivo in (RAIZ / "dados/infodengue").glob("*.csv"))
    casos_por_ano = bruto.groupby(["codigo_ibge", bruto.SE // 100]).casos.sum()
    anual = ns["anual"].set_index(["codigo_ibge", "ano_epi"])
    assert ns["semanal"].codigo_ibge.nunique() == 319
    assert anual.casos_observados.sort_index().tolist() == casos_por_ano.sort_index().tolist()
    assert anual.casos_anuais.isna().sum() == anual.lacuna_fonte.sum() == 9  # ES 2021
    figuras = pasta / "resultados/figuras"
    assert len(list(figuras.glob("*.png"))) == 12
    assert {f.stem for f in figuras.glob("*.png")} == {f.stem for f in (figuras / "pdf").glob("*.pdf")}  # PDF para os slides
    assert {"bloco", "chave", "valor", "n"} <= set(pd.read_csv(pasta / "resultados/tabelas/clima_qualidade.csv"))
    for arquivo in (RAIZ / "dados/processed").glob("*.csv"):
        assert (pasta / "dados/processed" / arquivo.name).read_bytes() == arquivo.read_bytes()
