"""Carrega as funções do notebook (células com a tag "funcoes") como o módulo analise_dengue."""

import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parents[1]
CELULAS = json.loads((RAIZ / "analise_dengue.ipynb").read_text(encoding="utf-8"))["cells"]

nb = ModuleType("analise_dengue")
for celula in CELULAS:
    if "funcoes" in celula["metadata"].get("tags", []):
        exec("".join(celula["source"]), nb.__dict__)
sys.modules["analise_dengue"] = nb


@pytest.fixture
def municipios():
    return pd.DataFrame({"codigo_ibge": ["2611606"], "municipio": ["Recife"], "uf": ["PE"],
                         "regiao": ["Nordeste"], "pop2022": [100_000]})


@pytest.fixture
def semanal(municipios):
    """Série completa de 2010 a 2025 com 10 casos, 25 °C e 70% de umidade em todas as semanas."""
    semanas = [(ano, s) for ano in nb.ANOS for s in range(1, nb.semanas_no_ano(ano) + 1)]
    df = pd.DataFrame(semanas, columns=["ano_epi", "semana"])
    df["semana_epi"] = df.ano_epi * 100 + df.semana
    df["codigo_ibge"] = "2611606"
    df["casos_semanais"] = 10
    df["temperatura"] = 25.0
    df["umidade"] = 70.0
    return df.merge(municipios, on="codigo_ibge")


@pytest.fixture(scope="session")
def execucao(tmp_path_factory):
    """Roda o notebook inteiro numa pasta temporária com os mesmos dados de entrada."""
    pasta = tmp_path_factory.mktemp("execucao")
    for entrada in ["dados/infodengue", "dados/referencia"]:
        shutil.copytree(RAIZ / entrada, pasta / entrada)
    namespace = {}
    anterior = Path.cwd()
    os.chdir(pasta)
    try:
        for celula in CELULAS:
            if celula["cell_type"] == "code":
                exec("".join(celula["source"]), namespace)
    finally:
        os.chdir(anterior)
    return pasta, namespace
