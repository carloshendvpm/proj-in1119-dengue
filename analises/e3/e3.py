"""Execução local e retrospectiva de E3, limitada aos anos 2010–2023."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = "5896d7fcf260ffe98958e8960456069766473d14"  # Fase 1: lacuna do ES 2021 e clima 2010–2022
SPEC = "analises/e3/metodo.md"
DATA_HASHES = "dados/processed/SHA256SUMS"
FIRST, FIRST_TRAIN, LAST = 2010, 2013, 2023
FOLDS = tuple(range(2019, LAST + 1))
MODELS = ("mediana", "ridge", "gradient_boosting")
LEVELS = ("baixa", "media", "alta")
TOL = 1e-10
SEED = 221119
RIDGE = dict(alpha=10.0, fit_intercept=True, solver="svd", positive=False)
BOOST = dict(loss="squared_error", n_estimators=200, learning_rate=0.05, subsample=1.0,
             criterion="friedman_mse", max_depth=2, min_samples_split=2, min_samples_leaf=20,
             min_weight_fraction_leaf=0.0, max_features=None, max_leaf_nodes=None,
             min_impurity_decrease=0.0, init=None, n_iter_no_change=None, ccp_alpha=0.0,
             warm_start=False, random_state=SEED)
FIELDS = ("codigo_ibge ano_alvo modelo regiao uf ano_inicio_historico ano_fim_historico "
          "ano_inicio_treino_painel ano_fim_treino_painel n_treino_painel mediana_hist_inc nivel_historico "
          "observado_inc observado_log previsto_log_bruto previsto_log previsto_inc erro_log abs_erro_log "
          "truncado revisao_dados id_configuracao").split()
PROTECTED = (SPEC, DATA_HASHES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def protected():
    return {"head": git("rev-parse", "HEAD").decode().strip(),
            "arvore_dados_git": git("rev-parse", f"{REV}:dados").decode().strip(),
            "arquivos_sha256": {p: sha((ROOT / p).read_bytes()) for p in PROTECTED}}


def config():
    settings = {"revisao_dados": REV, "especificacao_sha256": sha((ROOT / SPEC).read_bytes()),
                "periodo_e3": list(FOLDS), "inicio_historico": FIRST, "primeiro_alvo_treino": FIRST_TRAIN,
                "faixas_D02": [100, 300], "desempate": list(MODELS), "tol_medAE": TOL,
                "semente": SEED, "ridge": RIDGE, "gradient_boosting": BOOST,
                "lock_sha256": sha((HERE / "requirements.lock").read_bytes())}
    return settings, "e3-" + sha(json.dumps(settings, sort_keys=True).encode())[:16]


def load_panel():
    inventory = {}
    for line in (ROOT / DATA_HASHES).read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        inventory[path] = digest
    inputs = {}

    def rows(name):
        path = f"dados/processed/{name}.csv"
        raw = git("show", f"{REV}:{path}")
        digest = sha(raw)
        require(inventory.get(path) == digest, f"Hash de entrada divergente: {path}")
        inputs[path] = {"sha256": digest, "comando": ["git", "show", f"{REV}:{path}"], "retorno": 0}
        return csv.DictReader(io.StringIO(raw.decode("utf-8")))

    cities = {}
    for row in rows("municipios_caracteristicas"):
        city = row["codigo_ibge"]
        require(len(city) == 7 and city.isascii() and city.isdigit() and city not in cities,
                f"Chave municipal inválida: {city}")
        cities[city] = (row["regiao"], row["uf"])
    codes = sorted(cities)
    geo = np.array([cities[c] for c in codes])
    require(len(codes) == 319 and len(set(geo[:, 0])) == 5 and len(set(geo[:, 1])) == 27,
            "Recorte fixo de 319 municípios, 5 regiões e 27 UFs")
    annual, expected_weeks = {}, {}
    for row in rows("incidencia_anual"):
        year = int(row["ano_epi"])
        if year > LAST:
            continue
        city = row["codigo_ibge"]
        key = city, year
        require(city in cities and key not in annual and FIRST <= year, f"Chave anual inválida: {key}")
        gap = row["lacuna_fonte"] == "True"  # lacuna da fonte (ES 2021): vira NaN e é tratada no ajuste
        incidence = math.nan if gap else float(row["incidencia_anual"])
        require(cities[city] == (row["regiao"], row["uf"])
                and ((gap and row["ano_completo"] == "False" and row["incidencia_anual"] == "")
                     or (not gap and row["ano_completo"] == "True" and math.isfinite(incidence) and incidence >= 0)),
                f"Linha anual inválida: {key}")
        annual[key] = incidence
        expected_weeks[key] = int(row["semanas_esperadas"])
    require(set(annual) == {(c, y) for c in codes for y in range(FIRST, LAST + 1)},
            "Painel anual incompleto")
    weekly = set()
    coverage = Counter()
    for row in rows("semanal_inc"):
        year = int(row["ano_epi"])
        if year > LAST:
            continue
        city = row["codigo_ibge"]
        key = city, row["semana_epi"]
        require((city, year) in annual and key not in weekly
                and key[1] == f"{year}{int(row['semana']):02d}"
                and 1 <= int(row["semana"]) <= expected_weeks[city, year],
                f"Chave semanal inválida: {key}")
        weekly.add(key)
        coverage[city, year] += 1
    require(coverage == expected_weeks, "Cobertura semanal divergente")
    panel = np.array([[annual[c, y] for y in range(FIRST, LAST + 1)] for c in codes])
    return codes, geo, panel, inputs, {"municipios": len(codes), "municipio_anos": len(annual),
                                       "municipio_semanas": len(weekly)}


def impute_gaps(history, geo):
    """Preenche lacunas da fonte (NaN, em log1p) só com as colunas recebidas, isto é, anos anteriores ao alvo.

    Regra B2: média de duas estimativas. Para frente: ano anterior do município mais a variação mediana dos
    outros municípios da região. Para trás, só se o ano seguinte já estiver na janela: ano seguinte menos a
    variação mediana da região. O resultado não fica abaixo de zero.
    """
    filled = history.copy()
    regions = geo[:, 0]
    for i, j in zip(*np.nonzero(np.isnan(history))):
        estimates = []
        for step in (-1, 1):
            k = j + step
            if not 0 <= k < history.shape[1]:
                continue
            peers = (regions == regions[i]) & np.isfinite(history[:, j]) & np.isfinite(history[:, k])
            require(peers.any(), f"Região sem municípios observados para imputar a coluna {j}")
            estimates.append(history[i, k] + np.median(history[peers, j] - history[peers, k]))
        require(estimates and np.all(np.isfinite(estimates)), f"Lacuna sem vizinho observado: linha {i}")
        filled[i, j] = max(0.0, float(np.mean(estimates)))
    return filled


def features(panel, geo, year):
    """Defasagens 1–3 com lacunas imputadas; mediana, máximo e desvio-padrão só com anos observados."""
    history = np.log1p(panel[:, :year - FIRST])
    require(history.shape[1] == year - FIRST and year >= FIRST_TRAIN,
            f"Janela insuficiente para {year}")
    lags = impute_gaps(history, geo)[:, -1:-4:-1]
    return np.column_stack((lags, np.nanmedian(history, axis=1), np.nanmax(history, axis=1),
                            np.nanstd(history, axis=1, ddof=1)))


def encode_geography(train_geo, test_geo):
    encoder = OneHotEncoder(handle_unknown="error", sparse_output=False, dtype=np.float64)
    train_encoded = encoder.fit_transform(train_geo)
    return train_encoded, encoder.transform(test_geo), np.concatenate(encoder.categories_)


def matrices(panel, geo, year):
    require(year in FOLDS, f"Ano fora de E3: {year}")
    train_years = range(FIRST_TRAIN, year)
    train = np.concatenate([features(panel, geo, t) for t in train_years])
    labels = np.log1p(panel[:, FIRST_TRAIN - FIRST:year - FIRST]).T.ravel()
    observed = np.isfinite(labels)  # lacuna da fonte nunca é alvo de treino
    train, labels = train[observed], labels[observed]
    external = features(panel, geo, year)
    train_geo = np.tile(geo, (len(train_years), 1))[observed]
    train_g, test_g, categories = encode_geography(train_geo, geo)
    scaler = StandardScaler().fit(train)
    return {"numericos_treino": train, "numericos_externos": external, "rotulos": labels,
            "linhas_observadas": observed,
            "ridge_treino": np.column_stack((scaler.transform(train), train_g)),
            "ridge_externo": np.column_stack((scaler.transform(external), test_g)),
            "boost_treino": np.column_stack((train, train_g)),
            "boost_externo": np.column_stack((external, test_g)),
            "mediana_bruta": np.nanmedian(panel[:, :year - FIRST], axis=1),
            "centro": scaler.mean_, "escala": scaler.scale_,
            "categorias": categories}


def predict_fold(panel, geo, year):
    matrices_y = matrices(panel, geo, year)
    predictions = {"mediana": np.log1p(matrices_y["mediana_bruta"])}
    for model, prefix in ((Ridge(**RIDGE), "ridge"), (GradientBoostingRegressor(**BOOST), "boost")):
        model.fit(matrices_y[f"{prefix}_treino"], matrices_y["rotulos"])
        key = "ridge" if prefix == "ridge" else "gradient_boosting"
        predictions[key] = model.predict(matrices_y[f"{prefix}_externo"])
    return matrices_y, predictions


def level(value):
    return "baixa" if value < 100 else "media" if value < 300 else "alta"


def score(observed, raw):
    require(math.isfinite(observed) and observed >= 0 and math.isfinite(raw), "Valor não finito ou inválido")
    logged = math.log1p(observed)
    predicted = max(0.0, float(raw))
    residual = logged - predicted
    return (observed, logged, float(raw), predicted, math.expm1(predicted), residual,
            abs(residual), int(raw < 0))


def records(codes, geo, panel, year, histories, predictions, config_id):
    """Uma linha por município e modelo; lacuna da fonte no ano-alvo não é avaliada."""
    rows = []
    trained_rows = int(np.isfinite(panel[:, FIRST_TRAIN - FIRST:year - FIRST]).sum())
    for i, city in enumerate(codes):
        if not np.isfinite(panel[i, year - FIRST]):
            continue
        history = float(histories[i])
        for name in MODELS:
            trained = name != "mediana"
            values = (city, year, name, *geo[i], FIRST, year - 1,
                      FIRST_TRAIN if trained else "", year - 1 if trained else "",
                      trained_rows if trained else 0, history, level(history),
                      *score(float(panel[i, year - FIRST]), predictions[name][i]), REV, config_id)
            rows.append(dict(zip(FIELDS, values, strict=True)))
    return rows


def validate_rows(rows, codes, config_id, years=FOLDS, missing=frozenset()):
    """`missing`: pares (município, ano) de lacuna da fonte, fora da avaliação e do treino."""
    expected = [(city, year, model) for year in years for city in codes for model in MODELS
                if (city, year) not in missing]
    actual = [(r["codigo_ibge"], int(r["ano_alvo"]), r["modelo"]) for r in rows]
    require(actual == expected, "Chave, número ou ordem de linhas divergente")
    numeric = FIELDS[12:19]
    gaps = Counter(year for _, year in missing)
    for row in rows:
        require(list(row) == FIELDS and row["revisao_dados"] == REV
                and row["id_configuracao"] == config_id, "Contrato ou manifesto divergente")
        is_median = row["modelo"] == "mediana"
        year = int(row["ano_alvo"])
        require({k for k, v in row.items() if v == ""} ==
                ({"ano_inicio_treino_painel", "ano_fim_treino_painel"} if is_median else set()),
                "Nulabilidade inválida")
        require(int(row["ano_inicio_historico"]) == FIRST and int(row["ano_fim_historico"]) == year-1
                and int(row["n_treino_painel"]) == (0 if is_median else len(codes) * (year - FIRST_TRAIN)
                                                    - sum(n for y, n in gaps.items() if FIRST_TRAIN <= y < year))
                and (is_median or (int(row["ano_inicio_treino_painel"]) == FIRST_TRAIN
                                   and int(row["ano_fim_treino_painel"]) == year-1)),
                "Ano de treino inválido")
        history = float(row["mediana_hist_inc"])
        require(math.isfinite(history) and history >= 0 and row["nivel_historico"] == level(history),
                "Classificação D02 inválida")
        observed, raw = float(row["observado_inc"]), float(row["previsto_log_bruto"])
        recomputed = score(observed, raw)
        require(all(float(row[k]) == x for k, x in zip(numeric, recomputed[:7], strict=True))
                and int(row["truncado"]) == recomputed[-1], "Fórmulas ou truncamento divergentes")
        if is_median:
            require(raw == math.log1p(history) or math.isclose(raw, math.log1p(history),
                    rel_tol=0, abs_tol=1e-15), "Linha de base divergente")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def choose(rows, years=FOLDS):
    by_model = {m: [r for r in rows if r["modelo"] == m] for m in MODELS}
    keysets = {m: {(r["codigo_ibge"], int(r["ano_alvo"])) for r in batch}
               for m, batch in by_model.items()}
    require(all(len(keysets[m]) == len(batch) and keysets[m] == keysets[MODELS[0]]
                for m, batch in by_model.items()), "Candidatos sem os mesmos pares únicos")
    scores = {m: median(float(r["abs_erro_log"]) for r in batch) for m, batch in by_model.items()}
    best = min(scores.values())
    tied = [m for m in MODELS if scores[m] - best <= TOL]
    return {"candidato": tied[0], "medae_agrupado": scores,
            "medae_por_ano": {str(y): {m: median(float(r["abs_erro_log"]) for r in batch
                                                  if int(r["ano_alvo"]) == y)
                                       for m, batch in by_model.items()} for y in years},
            "pares_por_candidato": len(keysets[MODELS[0]]), "tol": TOL,
            "equivalentes_ao_minimo_em_ordem": tied,
            "truncamentos": {m: sum(int(r["truncado"]) for r in batch) for m, batch in by_model.items()}}


def perturb(panel, year):
    altered = panel.copy()
    altered[:, year - FIRST:] += 1e6 + 1000 * np.arange(panel.shape[1] - (year - FIRST))
    return altered


def verify_fold(panel, geo, year, bundle, baseline_predictions):
    """Sonda cada linha do código real e ajusta novamente a partir de duas entradas alteradas."""
    sizes = []
    controls = 0
    start = 0
    for k, t in enumerate(range(FIRST_TRAIN, year)):
        keep = bundle["linhas_observadas"][k * len(geo):(k + 1) * len(geo)]  # sem as lacunas da fonte
        size = int(keep.sum())
        altered = perturb(panel, t)
        block = bundle["numericos_treino"][start:start + size]
        np.testing.assert_array_equal(block, features(altered, geo, t)[keep])
        labels_altered = np.log1p(altered[keep, t - FIRST])
        require(np.all(labels_altered != bundle["rotulos"][start:start + size]),
                "Perturbação de linha não exercitou seu alvo")
        bad_history = np.nanmax(np.log1p(altered[:, :year - FIRST]), axis=1)
        bad_original = np.nanmax(np.log1p(panel[:, :year - FIRST]), axis=1)
        controls += int(np.count_nonzero((bad_history != bad_original)[keep]))
        sizes.append(size)
        start += size
    count = sum(sizes)
    require(controls == count == len(bundle["rotulos"]), "Controle negativo incompleto")
    error = {}
    for name, modified in (("perturbado", perturb(panel, year)),
                           ("sem_alvo_externo", panel[:, :year - FIRST])):
        result, predictions = predict_fold(modified, geo, year)
        for key in bundle:
            np.testing.assert_array_equal(bundle[key], result[key], err_msg=f"{year}/{name}/{key}")
        error[name] = {}
        for m in MODELS:
            delta = float(np.max(np.abs(predictions[m] - baseline_predictions[m])))
            require(delta <= 1e-12, f"Previsões mudaram: {year}/{name}/{m}")
            error[name][m] = delta
    return {"ano": year, "linhas_por_corte": count, "linhas_externas": len(geo),
            "controle_negativo_detectado": controls,
            "maior_diferenca_previsao_log": error}


def same_content(a, b, tol=1e-9):
    """Compara uma saída com sua reexecução: números com tolerância, o resto exato.

    A BLAS do sistema muda os últimos dígitos (~1e-11) entre máquinas. Hashes de bytes de ponto flutuante
    (chaves com "sha256" nos JSON) variam pelo mesmo motivo e ficam de fora; os números que eles selam são
    comparados diretamente.
    """
    def equal(x, y):
        if isinstance(x, dict):
            return x.keys() == y.keys() and all("sha256" in k or equal(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return len(x) == len(y) and all(map(equal, x, y))
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            return x == y
        return (math.isnan(fx) and math.isnan(fy)) or math.isclose(fx, fy, rel_tol=tol, abs_tol=tol)

    if a.suffix == ".csv":
        with a.open(encoding="utf-8", newline="") as fa, b.open(encoding="utf-8", newline="") as fb:
            ra, rb = list(csv.reader(fa)), list(csv.reader(fb))
        return len(ra) == len(rb) and all(len(x) == len(y) and all(map(equal, x, y)) for x, y in zip(ra, rb))
    if a.suffix == ".json":
        return equal(json.loads(a.read_text()), json.loads(b.read_text()))
    return a.read_bytes() == b.read_bytes()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    from diagnosticos import report_calibration

    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.saida.resolve()
    require(out.is_relative_to(HERE), "A saída deve estar na pasta exclusiva de E3")
    out.mkdir(parents=True, exist_ok=True)
    before = protected()
    cfg, config_id = config()
    versions = {line.split("==")[0]: line.split("==")[1]
                for line in (HERE / "requirements.lock").read_text().splitlines()}
    require(platform.python_version() == "3.12.16" and all(
        importlib.metadata.version(package) == version for package, version in versions.items()),
        "Ambiente divergente do congelado")
    codes, geo, panel, inputs, sizes = load_panel()
    rows, invariance = [], []
    with threadpool_limits(limits=1):
        libraries = threadpool_info()
        require(all(item["num_threads"] == 1 for item in libraries), "Biblioteca acima de um thread")
        for year in FOLDS:
            # Observados externos são anexados somente depois das previsões do fold.
            bundle, forecasts = predict_fold(panel[:, :year - FIRST], geo, year)
            invariance.append(verify_fold(panel, geo, year, bundle, forecasts))
            rows.extend(records(codes, geo, panel, year, bundle["mediana_bruta"], forecasts, config_id))
            print(f"OK {year}: {len(bundle['rotulos'])} linhas de treino e 319 previsões por candidato",
                  flush=True)

    path = out / "validacao_temporal.csv"
    csv_write(path, rows)
    rows = csv_read(path)
    gaps = {(codes[i], int(FIRST + j)) for i, j in zip(*np.nonzero(np.isnan(panel)))}
    validate_rows(rows, codes, config_id, missing=gaps)
    selected = choose(rows)
    dump(out / "selecao.json", selected)
    files = report_calibration(rows, out, csv_write)
    dump(out / "invariancia.json", invariance)
    after = protected()
    require(before == after, "A especificação ou os dados de referência mudaram durante E3")
    dump(out / "manifesto.json", {"id_configuracao": config_id, "configuracao": cfg,
          "ambiente": {"python": platform.python_version(), "sistema": platform.platform(),
                       "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
                       "dependencias": versions, "bibliotecas_detectadas": libraries,
                       "threads_configurados": {k: os.environ[k] for k in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")},
                       "numpy_blas_lapack": np.show_config(mode="dicts")["Build Dependencies"],
                       "scipy_build": scipy.show_config(mode="dicts")["Build Dependencies"],
                       "pythonhashseed": os.environ["PYTHONHASHSEED"]},
          "codigo_sha256": {name: sha((HERE / name).read_bytes()) for name in
                            ("e3.py", "diagnosticos.py", "test_e3.py", "conferir.py",
                             "requirements.lock", "rodar.sh")},
          "entradas": inputs, "quantidades": sizes, "lacunas_fonte": sorted(map(list, gaps)), "protegidos_antes": before, "protegidos_depois": after,
          "arquivos_sha256": {name: sha((out / name).read_bytes()) for name in
                              ["validacao_temporal.csv", "selecao.json", "invariancia.json", *files]}})
    print(json.dumps(selected, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
