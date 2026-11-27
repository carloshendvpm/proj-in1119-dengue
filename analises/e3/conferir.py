"""Recalcula a entrega pelos CSVs e compara uma reexecução integral isolada."""
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from e3 import same_content  # noqa: E402


def csv_rows(name):
    with (BASE / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def comparable(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)


def quantile(sorted_values, p):
    index = p * (len(sorted_values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (index - lo)


def main():
    source = csv_rows("validacao_temporal.csv")
    metrics = csv_rows("calibracao.csv")
    alerts = csv_rows("alertas_calibracao.csv")
    manifest = json.loads((BASE / "manifesto.json").read_text())
    selection = json.loads((BASE / "selecao.json").read_text())
    invariance = json.loads((BASE / "invariancia.json").read_text())
    # A tabela normativa da especificação enumera 22 campos; o parecer resume 21.
    columns = ("codigo_ibge ano_alvo modelo regiao uf ano_inicio_historico ano_fim_historico "
               "ano_inicio_treino_painel ano_fim_treino_painel n_treino_painel mediana_hist_inc nivel_historico "
               "observado_inc observado_log previsto_log_bruto previsto_log previsto_inc erro_log abs_erro_log "
               "truncado revisao_dados id_configuracao").split()
    # 319 municípios × 5 anos × 3 modelos, menos os 9 do ES em 2021 (lacuna da fonte, fora da avaliação).
    assert len(source) == 4758 and list(source[0]) == columns
    assert len({(x["codigo_ibge"], x["ano_alvo"], x["modelo"]) for x in source}) == 4758
    assert set(x["ano_alvo"] for x in source) == set(map(str, range(2019, 2024)))
    assert len(metrics) == 432 and len(alerts) == 72
    counts = Counter((x["ano_alvo"], x["modelo"]) for x in source)
    assert len(counts) == 15 and all(n == (310 if year == "2021" else 319) for (year, _), n in counts.items())
    by_model = defaultdict(list)
    for row in source:
        by_model[row["modelo"]].append(abs(float(row["observado_log"]) - float(row["previsto_log"])))
        expected_empty = ({"ano_inicio_treino_painel", "ano_fim_treino_painel"}
                          if row["modelo"] == "mediana" else set())
        assert {name for name, value in row.items() if value == ""} == expected_empty
        assert comparable(row["previsto_log"], max(0, float(row["previsto_log_bruto"])))
    scores = {m: median(a) for m, a in by_model.items()}
    assert scores == selection["medae_agrupado"]
    order = ("mediana", "ridge", "gradient_boosting")
    expected = next(m for m in order if scores[m] - min(scores.values()) <= 1e-10)
    assert expected == selection["candidato"]

    for row in metrics:
        subset = [r for r in source if r["modelo"] == row["modelo"]
                  and row["periodo"] in ("2019–2023", r["ano_alvo"])
                  and row["regiao"] in ("", r["regiao"])
                  and row["nivel"] in ("", r["nivel_historico"])]
        values = sorted(float(r["erro_log"]) for r in subset)
        n = len(values)
        distinct = len({r["codigo_ibge"] for r in subset})
        assert n == int(row["n_pares"]) and distinct == int(row["n_municipios"])
        assert int(row["celula_pequena"]) == (distinct < 10)
        names = ("mediana_erro", "media_erro", "q25_erro", "q75_erro", "medae", "fracao_erro_positivo")
        if n:
            expected_metrics = (median(values), math.fsum(values) / n, quantile(values, 0.25),
                                quantile(values, 0.75), median(map(abs, values)),
                                sum(x > 0 for x in values) / n)
            assert all(comparable(row[k], v) for k, v in zip(names, expected_metrics, strict=True)), row
        else:
            assert all(not row[k] for k in names)

    for row in alerts:
        key_fields = ("modelo", "escopo", "regiao", "nivel")
        matching = [r for r in metrics if all(r[k] == row[k] for k in key_fields)]
        assert len(matching) == 6
        pooled = next(r for r in matching if r["periodo"] == "2019–2023")
        selected_years = [r for r in matching if r is not pooled and int(r["n_municipios"]) >= 10]
        positives = [r["periodo"] for r in selected_years if float(r["mediana_erro"]) > 0]
        negatives = [r["periodo"] for r in selected_years if float(r["mediana_erro"]) < 0]
        flag = pooled["mediana_erro"] != "" and abs(float(pooled["mediana_erro"])) >= 0.25
        flag = flag and max(len(positives), len(negatives)) >= 4
        assert row["anos_positivos_elegiveis"] == ",".join(positives)
        assert row["anos_negativos_elegiveis"] == ",".join(negatives)
        assert int(row["alerta"]) == flag

    assert sum(f["linhas_por_corte"] for f in invariance) == 12742  # 12.760 menos 9 alvos nos cortes 2022 e 2023
    assert all(f["controle_negativo_detectado"] == f["linhas_por_corte"] for f in invariance)
    errors = [v for f in invariance for mode in f["maior_diferenca_previsao_log"].values()
              for v in mode.values()]
    assert len(errors) == 30 and max(errors) <= 1e-12
    for name in ("observado_previsto.svg", "erro_anual_por_grupo.svg"):
        root = ElementTree.parse(BASE / name).getroot()
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
    for collection in ("arquivos_sha256", "codigo_sha256"):
        for path, digest in manifest[collection].items():
            assert hashlib.sha256((BASE / path).read_bytes()).hexdigest() == digest, path
    assert manifest["protegidos_antes"] == manifest["protegidos_depois"]
    print("OK recálculo independente de escores, 432 células, 72 alertas, chaves, nulos, gráficos e hashes.",
          flush=True)
    print(f"Maior diferença de previsão nas 30 sondagens por fold/candidato: {max(errors):.17g}", flush=True)

    with tempfile.TemporaryDirectory(prefix=".reexecucao-", dir=BASE) as temp:
        command = [sys.executable, "-B", str(BASE / "e3.py"), "--saida", temp]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        print("Comando interno:", *command)
        print("Código de saída interno:", run.returncode, flush=True)
        if run.returncode:
            print(run.stdout, run.stderr)
        run.check_returncode()
        replica = json.loads((Path(temp) / "manifesto.json").read_text())
        assert replica["protegidos_antes"] == replica["protegidos_depois"]
        for name in manifest["arquivos_sha256"]:
            assert same_content(BASE / name, Path(temp) / name), name
        assert replica["configuracao"] == manifest["configuracao"]
        assert replica["codigo_sha256"] == manifest["codigo_sha256"]
    print(f"OK reexecução isolada, {len(manifest['arquivos_sha256'])} saídas iguais (números a 1e-9).", flush=True)


if __name__ == "__main__":
    main()
