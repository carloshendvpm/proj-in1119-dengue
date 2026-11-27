"""Produz E4 sob D12. O observado de 2024 é materializado após o ajuste."""
import argparse
import csv
import io
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
E3_DIR = HERE.parent / "e3"
sys.path.insert(0, str(E3_DIR))
import e3

YEAR = 2024
TRAIN_ROWS = 319 * (YEAR - 2013) - 9  # alvos de 2013 a 2023, menos os 9 do ES 2021 (lacuna da fonte)
MAIN_MODEL = "ridge"
MODES = (MAIN_MODEL, "mediana", "gradient_boosting")
MODEL_METRICS = ("previsto_log_bruto", "previsto_log", "previsto_inc",
                 "excesso_log", "truncado", "razao_1mais_inc")
BASE_FIELDS = ("codigo_ibge", "regiao", "uf", "ano", "pop2022", "observado_notificacoes",
               "observado_inc", "observado_log", "ano_inicio_historico", "ano_fim_historico",
               "ano_inicio_treino_painel", "ano_fim_treino_painel", "n_treino_painel",
               "mediana_hist_inc", "nivel_historico", "maximo_hist_inc", "recorde_2024", "modelo_principal",
               "revisao_dados", "id_configuracao_e3", "id_execucao_e4")
FIELDS = [*BASE_FIELDS, *(f"{metric}_{model}" for model in MODES for metric in MODEL_METRICS)]
PATH_ANNUAL = "dados/processed/incidencia_anual.csv"
PATH_WEEKLY = "dados/processed/semanal_inc.csv"


def protection():
    base = e3.protected()
    e3_hashes = {}
    for line in (E3_DIR / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split(maxsplit=1)
        actual = e3.sha((E3_DIR / filename).read_bytes())
        e3.require(actual == checksum, f"Artefato E3 alterado: {filename}")
        e3_hashes[filename] = actual
    base["execucao_e3_sha256"] = e3_hashes
    base["inventario_e3_sha256"] = e3.sha((E3_DIR / "SHA256SUMS").read_bytes())
    return base


def fit_approved(history, geo, year):
    """Mesma implementação de E3, ampliada para o corte fixo de E4."""
    e3.require(history.shape == (len(geo), year - e3.FIRST), "Entram apenas anos anteriores ao alvo")
    train_years = range(e3.FIRST_TRAIN, year)
    train = np.concatenate([e3.features(history, geo, t) for t in train_years])
    labels = np.log1p(history[:, e3.FIRST_TRAIN - e3.FIRST:]).T.ravel()
    observed = np.isfinite(labels)  # lacuna da fonte nunca é alvo de treino
    train, labels = train[observed], labels[observed]
    external = e3.features(history, geo, year)
    train_g, test_g, categories = e3.encode_geography(np.tile(geo, (len(train_years), 1))[observed], geo)
    scaler = e3.StandardScaler().fit(train)
    bundle = {"numericos_treino": train, "numericos_externos": external, "rotulos": labels,
              "linhas_observadas": observed,
              "ridge_treino": np.column_stack((scaler.transform(train), train_g)),
              "ridge_externo": np.column_stack((scaler.transform(external), test_g)),
              "boost_treino": np.column_stack((train, train_g)),
              "boost_externo": np.column_stack((external, test_g)),
              "mediana_bruta": np.nanmedian(history, axis=1), "maximo_bruto": np.nanmax(history, axis=1),
              "centro": scaler.mean_, "escala": scaler.scale_, "categorias": categories}
    ridge = e3.Ridge(**e3.RIDGE).fit(bundle["ridge_treino"], labels)
    boosting = e3.GradientBoostingRegressor(**e3.BOOST).fit(bundle["boost_treino"], labels)
    scores = {"mediana": np.log1p(bundle["mediana_bruta"]),
              "ridge": ridge.predict(bundle["ridge_externo"]),
              "gradient_boosting": boosting.predict(bundle["boost_externo"])}
    e3.require(all(np.all(np.isfinite(v)) for v in scores.values()), "Previsão não finita")
    return bundle, scores


def forecast_2024(panel, geo):
    # Corte de dados compartilhado pela execução e pela sondagem que injeta o alvo.
    return fit_approved(panel[:, :YEAR - e3.FIRST], geo, YEAR)


def load_observed(codes, geo, inputs):
    """Confere observado anual e soma semanal, com junção um para um."""
    geography = dict(zip(codes, map(tuple, geo), strict=True))
    join, totals, seen = {}, Counter(), set()

    def rows(path):
        raw = e3.git("show", f"{e3.REV}:{path}")
        e3.require(e3.sha(raw) == inputs[path]["sha256"], f"Entrada mudou entre cortes: {path}")
        return csv.DictReader(io.StringIO(raw.decode("utf-8")))

    for row in rows(PATH_ANNUAL):
        if int(row["ano_epi"]) != YEAR:
            continue
        c = row["codigo_ibge"]
        e3.require(c in geography and c not in join and geography[c] == (row["regiao"], row["uf"]),
                   f"Chave anual/geografia inválida: {c}")
        seen_weeks = {int(row[k]) for k in ("semanas_observadas", "semanas_com_casos", "semanas_esperadas")}
        e3.require(seen_weeks == {52} and row["ano_completo"] == "True", f"2024 incompleto: {c}")
        pop, cases = int(row["pop2022"]), int(row["casos_anuais"])
        inc = float(row["incidencia_anual"])
        e3.require(pop >= 100000 and cases >= 0 and math.isfinite(inc) and
                   math.isclose(inc, cases / pop * 1e5, rel_tol=5e-12, abs_tol=1e-12),
                   f"Contagem, população ou incidência inválida: {c}")
        join[c] = (pop, cases, inc)

    for row in rows(PATH_WEEKLY):
        if int(row["ano_epi"]) != YEAR:
            continue
        c, w = row["codigo_ibge"], int(row["semana"])
        e3.require(c in join and (c, w) not in seen and 1 <= w <= 52
                   and row["semana_epi"] == f"{YEAR}{w:02d}" and int(row["pop2022"]) == join[c][0],
                   f"Chave semanal/população inválida: {c}/{w}")
        cases = int(row["casos_semanais"])
        e3.require(cases >= 0, f"Contagem semanal inválida: {c}/{w}")
        seen.add((c, w))
        totals[c] += cases
    e3.require(set(join) == set(codes) and len(seen) == len(codes) * 52
               and all(totals[c] == join[c][1] for c in codes), "Junção ou somas semanais divergentes")
    return join, len(seen)


def strict_record(observed, historic_max):
    return int(observed > historic_max)


def assemble(codes, geo, observed, bundle, predictions, config_id, execution_id):
    e3.require(set(codes) == set(observed) and len(codes) == len(set(codes)),
               "Chave observada ausente, excedente ou duplicada")
    rows = []
    for i, c in enumerate(codes):
        pop, cases, incidence = observed[c]
        hist_median = float(bundle["mediana_bruta"][i])
        hist_max = float(bundle["maximo_bruto"][i])
        values = (c, *geo[i], YEAR, pop, cases, incidence, math.log1p(incidence), e3.FIRST, YEAR - 1,
                  e3.FIRST_TRAIN, YEAR - 1, len(bundle["rotulos"]), hist_median, e3.level(hist_median),
                  hist_max, strict_record(incidence, hist_max), MAIN_MODEL, e3.REV, config_id, execution_id)
        predicted = []
        for m in MODES:
            _, _, raw, log_pred, incidence_pred, excess, _, trunc = e3.score(incidence, predictions[m][i])
            predicted.extend((raw, log_pred, incidence_pred, excess, trunc, math.exp(excess)))
        rows.append(dict(zip(FIELDS, (*values, *predicted), strict=True)))
    return rows


def same_predictions(base, other):
    differences = {model: float(np.max(np.abs(base[model] - other[model]))) for model in MODES}
    e3.require(max(differences.values()) <= 1e-12, f"Previsões mudaram: {differences}")
    return differences


def checks_after_join(codes, geo, history, observed, bundle, predictions, config_id, execution_id):
    holdout = np.array([observed[c][2] for c in codes])
    perturbed = holdout + 1e6 + np.arange(len(codes), dtype=float)
    alternatives = {"com_coluna_2024": holdout, "com_coluna_2024_perturbada": perturbed}
    results = {}
    for name, values in alternatives.items():
        altered, forecast = forecast_2024(np.column_stack((history, values)), geo)
        for key, original in bundle.items():
            np.testing.assert_array_equal(original, altered[key], err_msg=f"{name}: {key}")
        results[name] = same_predictions(predictions, forecast)

    # Sondagem por linha: inspeciona o alvo do treino sem usar o valor futuro como preditor.
    controls = start = 0
    for k, t in enumerate(range(e3.FIRST_TRAIN, YEAR)):
        keep = bundle["linhas_observadas"][k * len(codes):(k + 1) * len(codes)]  # sem as lacunas da fonte
        altered = e3.perturb(history, t)
        np.testing.assert_array_equal(bundle["numericos_treino"][start:start + keep.sum()],
                                      e3.features(altered, geo, t)[keep])
        changed_max = np.nanmax(altered, axis=1) != np.nanmax(history, axis=1)
        controls += int(np.count_nonzero(changed_max[keep]))
        start += int(keep.sum())
    e3.require(controls == len(bundle["rotulos"]), "Sondagem por linha incompleta")

    shifted = {c: (*observed[c][:2], float(x)) for c, x in zip(codes, perturbed, strict=True)}
    before = assemble(codes, geo, observed, bundle, predictions, config_id, execution_id)
    after = assemble(codes, geo, shifted, bundle, predictions, config_id, execution_id)
    changed = {}
    for m in MODES:
        stable = [f"{k}_{m}" for k in ("previsto_log_bruto", "previsto_log", "previsto_inc", "truncado")]
        e3.require(all(all(a[k] == b[k] for k in stable) for a, b in zip(before, after)),
                   f"Junção alterou previsões: {m}")
        changed[m] = sum(a[f"excesso_log_{m}"] != b[f"excesso_log_{m}"] for a, b in zip(before, after))
    e3.require(set(changed.values()) == {len(codes)}, "Perturbação não alterou todos os excessos")
    return {"diferenca_maxima_previsao_log": results, "matrizes_identicas": True,
            "linhas_treino_sondadas": controls, "excessos_alterados_pela_sondagem": changed}


def summarize(rows):
    return {"municipios": len(rows), "recordes_estritos": sum(int(r["recorde_2024"]) for r in rows),
            "observado_mediana_inc": median(float(r["observado_inc"]) for r in rows),
            "modelos": {m: {"previsto_mediana_inc": median(float(r[f"previsto_inc_{m}"]) for r in rows),
                            "mediana_excesso_log": median(float(r[f"excesso_log_{m}"]) for r in rows),
                            "excesso_positivo": sum(float(r[f"excesso_log_{m}"]) > 0 for r in rows),
                            "truncamentos": sum(int(r[f"truncado_{m}"]) for r in rows)} for m in MODES}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", type=Path, default=HERE)
    out = parser.parse_args().saida.resolve()
    e3.require(out.is_relative_to(HERE), "Saída fora da pasta exclusiva E4")
    out.mkdir(parents=True, exist_ok=True)
    before = protection()
    manifest_e3 = json.loads((E3_DIR / "manifesto.json").read_text())
    cfg, config_id = e3.config()
    e3.require(cfg == manifest_e3["configuracao"] and config_id == manifest_e3["id_configuracao"],
               "Configuração de E3 divergente")
    selection = json.loads((E3_DIR / "selecao.json").read_text())
    e3.require(selection["candidato"] == MAIN_MODEL, "Principal não coincide com D12")
    env = manifest_e3["ambiente"]
    e3.require(platform.python_version() == env["python"]
               and all(e3.importlib.metadata.version(p) == v for p, v in env["dependencias"].items())
               and all(e3.os.environ[k] == v for k, v in env["threads_configurados"].items())
               and e3.os.environ["PYTHONHASHSEED"] == env["pythonhashseed"], "Ambiente mudou desde E3")
    execution_id = "e4-" + e3.sha(f"{config_id}|D12|2024|{MAIN_MODEL}".encode())[:16]
    codes, geo, history, inputs, inventory = e3.load_panel()
    e3.require(inputs == manifest_e3["entradas"], "Entradas conferidas em E3 divergiram")

    with threadpool_limits(limits=1):
        runtime = threadpool_info()
        e3.require(all(lib["num_threads"] == 1 for lib in runtime), "Thread numérica fora do protocolo")
        prior = history[:, :-1]
        bundle_e3, forecast_e3 = e3.predict_fold(prior, geo, 2023)
        bundle_parity, forecast_parity = fit_approved(prior, geo, 2023)
        for key in bundle_e3:
            np.testing.assert_array_equal(bundle_e3[key], bundle_parity[key], err_msg=f"Paridade E3: {key}")
        parity = same_predictions(forecast_e3, forecast_parity)
        print("OK paridade de matrizes e previsões com o código aprovado de E3 no corte de 2023", flush=True)

        bundle, predictions = forecast_2024(history, geo)
        e3.require(len(bundle["rotulos"]) == TRAIN_ROWS and len(codes) == 319, "Treino ou recorte E4 divergente")
        seal = {m: e3.sha(np.asarray(predictions[m], dtype="<f8").tobytes()) for m in MODES}
        print("OK 957 previsões congeladas a partir de 2010–2023, antes de carregar o observado", flush=True)
        observed, weeks = load_observed(codes, geo, inputs)
        print("OK observado de 2024 lido e reconciliado depois da previsão", flush=True)
        check = checks_after_join(codes, geo, history, observed, bundle, predictions, config_id, execution_id)
        e3.require(seal == {m: e3.sha(np.asarray(predictions[m], dtype="<f8").tobytes()) for m in MODES},
                   "A junção modificou o objeto de previsão")

    rows = assemble(codes, geo, observed, bundle, predictions, config_id, execution_id)
    path = out / "tabela_2024.csv"
    e3.csv_write(path, rows)
    proof = {"ajuste": {"janela_dados": [2010, 2023], "alvos_supervisionados": [2013, 2023],
                        "linhas_por_modelo_supervisionado": TRAIN_ROWS, "previsoes": 957,
                        "sha256_previsoes_brutas_antes_da_juncao": seal,
                        "paridade_com_e3_2023_max_abs_log": parity},
             "observado_pos_previsao": {"municipios": len(observed), "pares_municipio_semana": weeks},
             "invariancia": check}
    e3.dump(out / "validacoes.json", proof)
    summary = summarize(e3.csv_read(path))
    e3.dump(out / "resumo_descritivo.json", summary)
    after = protection()
    e3.require(before == after, "Os dados de referência ou os arquivos de E3 mudaram durante E4")
    e3.dump(out / "manifesto.json", {"revisao": e3.REV, "id_execucao_e4": execution_id,
             "id_configuracao_e3": config_id, "decisao": "D12", "configuracao_e3": cfg,
             "modelo_principal": MAIN_MODEL, "selecao_congelada_e3": selection,
             "ambiente_e3": env, "runtime_e4": runtime, "entradas": inputs, "historico": inventory,
             "protegidos_antes": before, "protegidos_depois": after,
             "codigo_sha256": {name: e3.sha((HERE / name).read_bytes()) for name in
                               ("e4.py", "test_e4.py", "conferir.py", "rodar.sh")},
             "saidas_sha256": {name: e3.sha((out / name).read_bytes()) for name in
                               ("tabela_2024.csv", "validacoes.json", "resumo_descritivo.json")}})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
