"""Figuras 13–18 dos resultados (E3–E6), no estilo do notebook da Parte 1.

Lê só saídas já versionadas em analises/e3–e6 e resultados/tabelas, sem scipy. Grava PNG em
resultados/figuras/ e PDF vetorial (para os slides) em resultados/figuras/pdf/, que o Git ignora.
Uso, na raiz do repositório:  python analises/figuras.py
"""
import json
import sys
from pathlib import Path
from statistics import NormalDist, median

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
RAIZ = Path(__file__).resolve().parents[1]
A = RAIZ / "analises"

# Mesmo estilo do notebook (analise_dengue.ipynb, Seção 5).
sns.set_theme(style="whitegrid")
plt.rcParams.update({"axes.titlesize": 12, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9})
AZUL, AZUL_CLARO, LARANJA = "#28628a", "#9abbd0", "#b84c24"
CORES_NIVEIS = ["#639e77", "#dfaa48", LARANJA]
REGIOES = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]
NIVEIS = ["baixa", "media", "alta"]
NOMES_NIVEIS = {"baixa": "baixa", "media": "média", "alta": "alta"}
CORES_REGIOES = dict(zip(REGIOES, sns.color_palette(n_colors=len(REGIOES))))
MODELOS = {"mediana": "Mediana histórica", "ridge": "Ridge", "gradient_boosting": "Gradient boosting"}


def br(x, casas=3):
    """Número com vírgula decimal."""
    return f"{x:.{casas}f}".replace(".", ",")


def texto_p(p):
    return "p < 0,001" if p < 0.001 else f"p = {br(p)}"


def qq_normal(valores):
    """Pontos do gráfico Q–Q normal com a biblioteca padrão: quantis de (i − 0,5)/n contra a amostra ordenada."""
    amostra = sorted(valores)
    n = len(amostra)
    return [NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)], amostra


def salvar(fig, saida, nome, titulo, nota=None):
    fig.suptitle(titulo)
    if nota:
        fig.text(0.5, 0.005, nota, ha="center", va="bottom", fontsize=8, color="#555555", wrap=True)
    fig.tight_layout(rect=(0, 0.05 if nota else 0, 1, 1))
    (saida / "pdf").mkdir(parents=True, exist_ok=True)
    fig.savefig(saida / f"{nome}.png", dpi=200, bbox_inches="tight")
    fig.savefig(saida / "pdf" / f"{nome}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def ler():
    np.random.seed(221119)  # o jitter dos pontos (stripplot) usa o gerador global: PNGs iguais a cada execução
    d = {"tabela": pd.read_csv(A / "e4/tabela_2024.csv", dtype={"codigo_ibge": str}),
         "validacao": pd.read_csv(A / "e3/validacao_temporal.csv", dtype={"codigo_ibge": str}),
         "base": pd.read_csv(A / "e6/cenarios/0.csv", dtype={"codigo_ibge": str}),
         "efeitos": pd.read_csv(A / "e6/efeitos.csv", dtype={"cenario": str}),
         "decisoes": pd.read_csv(A / "e5/decisoes.csv").set_index("id"),
         "resultados": pd.read_csv(A / "e5/resultados.csv").set_index("id"),
         "ufs": pd.read_csv(A / "e5/ufs.csv"),
         "clima": pd.read_csv(RAIZ / "resultados/tabelas/clima_qualidade.csv"),
         "cfg": json.loads((A / "e5/congelamento.json").read_text(encoding="utf-8"))}
    d["tabela"]["excesso"] = d["tabela"].excesso_log_ridge
    d["tabela"]["razao"] = d["tabela"].razao_1mais_inc_ridge
    return d


def fig13(d, saida):
    v, t = d["validacao"], d["tabela"]
    erros = v.groupby(["ano_alvo", "modelo"]).abs_erro_log.median().unstack()
    erros.loc[2024] = [t[f"excesso_log_{m}"].abs().median() for m in erros.columns]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cores = {"mediana": AZUL_CLARO, "ridge": AZUL, "gradient_boosting": "#639e77"}
    for m, nome in MODELOS.items():
        ax.plot(erros.index, erros[m], marker="o", color=cores[m], label=nome)
    ax.axvspan(2023.5, 2024.5, color=LARANJA, alpha=0.12)
    ax.text(2024, ax.get_ylim()[0] + 0.02, "2024", ha="center", va="bottom", color=LARANJA)
    ax.set(xlabel="Ano previsto", ylabel="Erro absoluto mediano\n(log(1 + incidência))",
           xticks=list(erros.index))
    ax.legend(loc="upper left")
    salvar(fig, saida, "13_validacao", "Erro dos modelos: validação 2019–2023 e 2024",
           "Cada ano é previsto só com os anteriores. O ES 2021 (lacuna da fonte) fica fora da avaliação de 2021.")


def fig14(d, saida):
    x = d["tabela"].excesso.to_numpy()
    w = d["decisoes"].loc["H1_W"]
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
    eixos[0].hist(x, bins=30, color=AZUL, edgecolor="white")
    eixos[0].axvline(0, color=LARANJA, linestyle="--", label="Igual ao esperado")
    eixos[0].set(title="Excesso em 2024", xlabel="log(1 + observada) − log(1 + prevista)", ylabel="Municípios")
    eixos[0].legend()
    teo, amostra = qq_normal(x)
    q1, q3 = np.quantile(amostra, [.25, .75])
    z1, z3 = np.quantile(teo, [.25, .75])
    eixos[1].scatter(teo, amostra, s=8, color=AZUL, alpha=0.6)
    inclinacao = (q3 - q1) / (z3 - z1)
    ref = np.array([min(teo), max(teo)])
    eixos[1].plot(ref, q1 + inclinacao * (ref - z1), color=LARANJA)
    eixos[1].set(title="Gráfico Q–Q normal", xlabel="Quantis teóricos", ylabel="Quantis do excesso")
    salvar(fig, saida, "14_h1_distribuicao", "H1: forma do excesso",
           f"Shapiro–Wilk W = {br(w.estatistica)}, p = {br(w.p)}: não rejeita a normalidade (n = 319, municípios).")


def fig15(d, saida):
    t, ufs = d["tabela"], d["ufs"]
    p = d["decisoes"].loc["H2_kw_medias_uf"].p
    ordem = (ufs.groupby("regiao").excesso_medio_log.median().sort_values(ascending=False).index.tolist())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.boxplot(data=t, x="regiao", y="razao", order=REGIOES, ax=ax, color=AZUL_CLARO, showfliers=False, log_scale=True)
    sns.stripplot(data=t, x="regiao", y="razao", order=REGIOES, ax=ax, color=AZUL, size=2.5, alpha=0.5)
    ax.axhline(1, color=LARANJA, linestyle="--")
    ax.set(xlabel="Região", ylabel="(1 + observada) / (1 + prevista)\n(escala log; 1 = esperado)")
    salvar(fig, saida, "15_h2_regioes", "H2: o excesso difere entre regiões",
           f"Cada ponto é um município. Por médias de UF (n = 27), Kruskal–Wallis com p = {br(p)} (permutação); "
           f"ordem pela mediana das médias por UF: {' > '.join(ordem)}.")


def fig16(d, saida):
    t = d["tabela"].assign(nivel=lambda x: x.nivel_historico.map(NOMES_NIVEIS))
    minimo = d["cfg"]["minimos"]["H3_lado_regiao"]
    contagem = d["tabela"].pivot_table(index="regiao", columns="nivel_historico", values="excesso", aggfunc="size",
                                       fill_value=0)
    elegiveis = [r for r in REGIOES if contagem.loc[r, "baixa"] >= minimo and contagem.loc[r, "alta"] >= minimo]
    fora = [r for r in REGIOES if r not in elegiveis]
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ordem = [NOMES_NIVEIS[n] for n in NIVEIS]
    sns.boxplot(data=t, x="nivel", y="excesso", order=ordem, hue="nivel", legend=False, ax=eixos[0],
                palette=CORES_NIVEIS, showfliers=False)
    sns.stripplot(data=t, x="nivel", y="excesso", order=ordem, ax=eixos[0], color="#333333", size=2.5, alpha=0.4)
    eixos[0].set(title="Todos os municípios", xlabel="Transmissão histórica", ylabel="Excesso (log)")
    sub = t[t.regiao.isin(elegiveis) & t.nivel_historico.isin(["baixa", "alta"])]
    cores = [CORES_NIVEIS[0], CORES_NIVEIS[2]]
    sns.boxplot(data=sub, x="regiao", y="excesso", hue="nivel", order=elegiveis, hue_order=["baixa", "alta"],
                palette=cores, ax=eixos[1], showfliers=False)
    sns.stripplot(data=sub, x="regiao", y="excesso", hue="nivel", order=elegiveis, hue_order=["baixa", "alta"],
                  dodge=True, palette=["#333333", "#333333"], size=2.5, alpha=0.4, ax=eixos[1], legend=False)
    eixos[1].set(title="Baixa × alta dentro de cada região", xlabel="Região", ylabel="")
    eixos[1].legend(title="Transmissão")
    v = d["decisoes"].loc["H3_delta_V"]
    salvar(fig, saida, "16_h3_transmissao", "H3: o excesso é maior onde a dengue era rara",
           f"Van Elteren (baixa × alta por região): δ = {br(v.efeito, 2)}, {texto_p(v.p)} (Holm). "
           f"{', '.join(fora)}: menos de {minimo} municípios em um dos lados, fora do teste.")


def fig17(d, saida):
    b = d["base"]
    clima = b[b.temp_hist.notna()]
    rho_t, rho_p = d["decisoes"].loc["H4_rho_temp"], d["decisoes"].loc["H4_rho"]
    series = int(d["clima"].query("bloco == 'series_distintas'").valor.iloc[0])
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))
    for regiao in REGIOES:
        c = clima[clima.regiao == regiao]
        eixos[0].scatter(c.temp_hist, c.excesso, s=12, alpha=0.7, color=CORES_REGIOES[regiao], label=regiao)
        g = b[b.regiao == regiao]
        eixos[1].scatter(g.pop2022, g.excesso, s=12, alpha=0.7, color=CORES_REGIOES[regiao], label=regiao)
    eixos[0].set(title=f"Temperatura 2010–2022 (n = {len(clima)})", xlabel="Temperatura média (°C)",
                 ylabel="Excesso (log)")
    eixos[1].set(title="População (n = 319)", xlabel="Habitantes, Censo 2022 (escala log)", xscale="log", ylabel="")
    eixos[1].legend(title="Região", loc="upper left", bbox_to_anchor=(1.01, 1))  # fora, sem cobrir pontos
    salvar(fig, saida, "17_h4_clima_populacao", "H4: clima e tamanho do município",
           f"Spearman: temperatura ρ = {br(rho_t.efeito, 2)} [{br(rho_t.ic95_inf, 2)}; {br(rho_t.ic95_sup, 2)}], "
           f"população ρ = {br(rho_p.efeito, 2)}. Os {len(clima)} municípios com clima usam só {series} séries de "
           "temperatura distintas (estações). Dentro das regiões, a temperatura inverte no Norte.")


def fig18(d, saida):
    e = d["efeitos"]
    painel = [("H2_epsilon2", "H2 · ε² entre regiões", ["0", "1", "2", "3"]),
              ("H3_delta_V", "H3 · δ de Van Elteren", ["0", "1", "2", "3", "4"]),
              ("H4_rho", "H4 · ρ com a população", ["0", "1", "2", "3"]),
              ("H4_rho_temp", "H4 · ρ com a temperatura", ["0", "1", "2", "3", "10", "11"]),
              ("H5_V", "H5 · V de Cramér", ["0", "6"])]
    nomes = {"0": "Ridge (base)", "1": "Mediana histórica", "2": "Gradient boosting",
             "3": "Ridge / erro típico", "4": "Tercis históricos", "6": "Segundo maior ano",
             "10": "Temp. 2010–2015", "11": "Temp. 2016–2019"}
    fig, eixos = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (id_, titulo, cenarios) in zip(eixos.ravel(), painel):
        linhas = e[(e.id == id_) & e.cenario.isin(cenarios)].set_index("cenario").loc[cenarios]
        y = np.arange(len(linhas))[::-1]
        for yi, (cen, r) in zip(y, linhas.iterrows()):
            cor = LARANJA if cen == "0" else AZUL
            if pd.notna(r.ic95_inf):
                ax.hlines(yi, r.ic95_inf, r.ic95_sup, color=cor, linewidth=2)
            ax.plot(r.efeito, yi, "o", color=cor)
        ax.set(title=titulo, yticks=y, yticklabels=[nomes[c] for c in linhas.index])
        if id_.startswith("H4"):
            ax.axvline(0, color="#999999", linestyle=":")
    eixos[1, 2].axis("off")
    eixos[1, 2].text(0, 0.6, "Ponto: estimativa; barra: IC de 95%\n(bootstrap por UF). Laranja: base.\n\n"
                     "H3 não tem IC: Norte e Sul têm\napenas 2 UFs em um dos lados.\n\n"
                     "As direções dos efeitos não nulos se\nmantêm em todos os cenários (a população\noscila em torno de zero); a magnitude varia.", va="top", fontsize=9)
    salvar(fig, saida, "18_robustez", "Robustez: efeitos principais por cenário (E6)")


def main(saida=RAIZ / "resultados/figuras"):
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    d = ler()
    for f in (fig13, fig14, fig15, fig16, fig17, fig18):
        f(d, saida)
    print(f"OK 6 figuras em {saida} (PNG) e {saida / 'pdf'} (PDF)")


if __name__ == "__main__":
    main(*sys.argv[1:])
