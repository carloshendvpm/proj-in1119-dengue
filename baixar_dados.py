"""Baixa a base do projeto: cadastro dos municípios com 100 mil habitantes ou mais (Censo 2022)
e a série semanal de dengue de cada um no InfoDengue, de 2010 a 2025.

Uso, na pasta do projeto: python baixar_dados.py
Arquivos que já existem em dados/infodengue/ não são baixados de novo.
"""

import csv
import json
import time
import urllib.request
from datetime import date
from pathlib import Path

SIDRA = "https://apisidra.ibge.gov.br/values/t/4709/n6/all/v/93/p/2022"  # população residente, Censo 2022
INFODENGUE = ("https://info.dengue.mat.br/api/alertcity?geocode={}&disease=dengue&format=csv"
              "&ew_start=1&ew_end=53&ey_start=2010&ey_end=2025")
REGIOES = {"1": "Norte", "2": "Nordeste", "3": "Sudeste", "4": "Sul", "5": "Centro-Oeste"}

CADASTRO = Path("dados/referencia/municipios_censo2022.csv")
PASTA = Path("dados/infodengue")


def baixar(url):
    with urllib.request.urlopen(url, timeout=120) as resposta:
        return resposta.read()


def montar_cadastro():
    municipios = []
    for linha in json.loads(baixar(SIDRA))[1:]:  # a primeira linha é o cabeçalho
        if int(linha["V"]) >= 100_000:
            nome, uf = linha["D1N"].rsplit(" - ", 1)
            municipios.append({"codigo_ibge": linha["D1C"], "municipio": nome, "uf": uf,
                               "regiao": REGIOES[linha["D1C"][0]], "pop2022": int(linha["V"]), "fonte": SIDRA,
                               "proveniencia": f"SIDRA/IBGE, tabela 4709 (Censo 2022), consultada em {date.today()}"})
    municipios.sort(key=lambda m: m["codigo_ibge"])
    CADASTRO.parent.mkdir(parents=True, exist_ok=True)
    with CADASTRO.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(municipios[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(municipios)
    return [m["codigo_ibge"] for m in municipios]


def baixar_series(codigos):
    PASTA.mkdir(parents=True, exist_ok=True)
    falhas = []
    for codigo in codigos:
        arquivo = PASTA / f"{codigo}.csv"
        if arquivo.exists():
            continue
        for tentativa in range(4):
            try:
                conteudo = baixar(INFODENGUE.format(codigo))
                if not conteudo.startswith(b"data_iniSE,"):
                    raise ValueError(f"resposta inesperada: {conteudo[:80]!r}")
                arquivo.write_bytes(conteudo)
                break
            except Exception as erro:
                if tentativa == 3:
                    falhas.append(codigo)
                    print("falhou:", codigo, erro)
                time.sleep(5 * (tentativa + 1))
        time.sleep(0.5)  # para não sobrecarregar a API
    return falhas


if __name__ == "__main__":
    codigos = montar_cadastro()
    print(len(codigos), "municípios no cadastro")
    falhas = baixar_series(codigos)
    print(len(codigos) - len(falhas), "séries em", PASTA, "| falhas:", falhas or "nenhuma")
