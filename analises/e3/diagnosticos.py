"""Resumos e figuras vetoriais reproduzíveis a partir do CSV de E3."""
from collections import defaultdict
from html import escape
from statistics import mean, median

import numpy as np

MODELS = ("mediana", "ridge", "gradient_boosting")
LEVELS = ("baixa", "media", "alta")
YEARS = range(2019, 2024)
PALETTE = ("#0068a0", "#a64600", "#008363", "#963e93", "#5b6475")


def metrics(batch):
    n = len(batch)
    cities = len({r["codigo_ibge"] for r in batch})
    values = [float(r["erro_log"]) for r in batch]
    result = dict(n_pares=n, n_municipios=cities, celula_pequena=int(cities < 10),
                  mediana_erro="", media_erro="", q25_erro="", q75_erro="", medae="", fracao_erro_positivo="")
    if n:
        q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
        result.update(mediana_erro=median(values), media_erro=mean(values), q25_erro=float(q25),
                      q75_erro=float(q75), medae=median(map(abs, values)),
                      fracao_erro_positivo=sum(x > 0 for x in values) / n)
    return result


def calibration(rows):
    regions = sorted({r["regiao"] for r in rows})
    groups = [("geral", "", "")]
    groups += [("regiao", region, "") for region in regions]
    groups += [("nivel", "", level) for level in LEVELS]
    groups += [("regiao_nivel", region, level) for region in regions for level in LEVELS]
    cells = defaultdict(list)
    for row in rows:
        r, n, m, y = row["regiao"], row["nivel_historico"], row["modelo"], int(row["ano_alvo"])
        for group in (groups[0], ("regiao", r, ""), ("nivel", "", n), ("regiao_nivel", r, n)):
            for period in ("2019–2023", y):
                cells[m, period, group].append(row)
    result, alerts = [], []
    for model in MODELS:
        for group in groups:
            scope, region, level = group
            group_rows = []
            for period in ("2019–2023", *YEARS):
                cell = {"modelo": model, "periodo": period, "escopo": scope, "regiao": region,
                        "nivel": level, **metrics(cells[model, period, group])}
                result.append(cell)
                group_rows.append(cell)
            pooled, *annual = group_rows
            positive = [c["periodo"] for c in annual if c["n_municipios"] >= 10 and c["mediana_erro"] > 0]
            negative = [c["periodo"] for c in annual if c["n_municipios"] >= 10 and c["mediana_erro"] < 0]
            magnitude = pooled["mediana_erro"]
            alert = magnitude != "" and abs(magnitude) >= 0.25 and max(len(positive), len(negative)) >= 4
            alerts.append({"modelo": model, "escopo": scope, "regiao": region, "nivel": level,
                           "mediana_erro_agrupada": magnitude,
                           "anos_positivos_elegiveis": ",".join(map(str, positive)),
                           "anos_negativos_elegiveis": ",".join(map(str, negative)),
                           "alerta": int(alert)})
    return result, alerts


def svg(path, width, height, body):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                    f'viewBox="0 0 {width} {height}">\n<rect width="100%" height="100%" fill="white"/>'
                    '<g font-family="system-ui,sans-serif" font-size="12" fill="#222">\n'
                    + "\n".join(body) + "\n</g></svg>\n", encoding="utf-8")


def text(x, y, content, size=12):
    return f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(content))}</text>'


def line(x1, y1, x2, y2, color="#999"):
    return f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}"/>'


def plot_scatter(path, rows):
    upper = max(float(r[k]) for r in rows for k in ("observado_log", "previsto_log"))
    upper = int(upper) + 1
    step = max(1, upper // 5)
    body = [text(24, 30, "Observado e previsto por candidato, 2019–2023", 18)]
    for i, model in enumerate(MODELS):
        left, top, side = 58 + 335 * i, 84, 250
        xy = lambda x, y: (left + side*x/upper, top + side*(1-y/upper))
        body += [text(left, 66, model, 14), line(left, top, left, top+side),
                 line(left, top+side, left+side, top+side)]
        for tick in range(0, upper + 1, step):
            x, y = xy(tick, tick)
            body += [text(x-4, top+side+17, tick), text(left-24, y+4, tick),
                     line(x, top, x, top+side, "#e4e4e4"),
                     line(left, y, left+side, y, "#e4e4e4")]
        for row in rows:
            if row["modelo"] == model:
                x, y = xy(float(row["observado_log"]), float(row["previsto_log"]))
                body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="1.8" fill="#0068a0" opacity=".25"/>')
        body += [line(left, top+side, left+side, top, "#222"),
                 text(left, top+side+42, "Observado, log(1 + incidência)")]
    body += ['<text x="18" y="312" transform="rotate(-90 18 312)">Previsto, log(1 + incidência)</text>']
    svg(path, 1020, 400, body)


def plot_trends(path, cells):
    body = [text(22, 29, "Mediana anual do erro por grupo", 18),
            text(22, 49, "Observado menos previsto em log. Acima de zero indica subprevisão.")]
    categories = ("geral", "regiao", "nivel")
    usable = [r for r in cells if r["escopo"] in categories and isinstance(r["periodo"], int)]
    bound = max(0.5, max(abs(r["mediana_erro"]) for r in usable if r["n_pares"]))
    for j, scope in enumerate(categories):
        for i, model in enumerate(MODELS):
            left, top, width, height = 54 + 360*i, 106 + 215*j, 224, 115
            subset = [r for r in usable if r["escopo"] == scope and r["modelo"] == model]
            labels = sorted({r["regiao"] or r["nivel"] or "Total" for r in subset})
            point = lambda y, v: (left + width*(y-2019)/4, top + height*(1-v/bound)/2)
            body += [text(left, top-14, f"{model} · {scope}", 13),
                     line(left, top, left, top+height), line(left, top+height, left+width, top+height)]
            for value in (-bound, 0.0, bound):
                _, y = point(2019, value)
                body += [line(left, y, left+width, y, "#999" if value == 0 else "#eee"),
                         text(left-37, y+4, f"{value:.2f}", 10)]
            for year in YEARS:
                x, _ = point(year, 0)
                body.append(text(x-14, top+height+15, year, 10))
            for idx, label in enumerate(labels):
                color = PALETTE[idx]
                body.append(text(left+width+9, top+16*idx+5, label, 10))
                body.append(line(left+width+2, top+16*idx+2, left+width+7, top+16*idx+2, color))
                previous = None
                for row in subset:
                    if (row["regiao"] or row["nivel"] or "Total") != label:
                        continue
                    if not row["n_pares"]:
                        previous = None
                        continue
                    x, y = point(row["periodo"], row["mediana_erro"])
                    if previous:
                        body.append(line(*previous, x, y, color))
                    body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}"/>')
                    previous = (x, y)
    svg(path, 1090, 690, body)


def report_calibration(rows, out, csv_write):
    cells, alerts = calibration(rows)
    csv_write(out / "calibracao.csv", cells)
    csv_write(out / "alertas_calibracao.csv", alerts)
    plot_scatter(out / "observado_previsto.svg", rows)
    plot_trends(out / "erro_anual_por_grupo.svg", cells)
    return ["calibracao.csv", "alertas_calibracao.csv", "observado_previsto.svg", "erro_anual_por_grupo.svg"]
