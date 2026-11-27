"""Recálculo independente das fórmulas do CSV e reprodução em pasta isolada."""
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE.parent / "e3"))
from e3 import same_content  # noqa: E402


def close(a, b, tolerance=1e-12):
    return math.isclose(float(a), b, rel_tol=tolerance, abs_tol=tolerance)


def main():
    manifest = json.loads((BASE / "manifesto.json").read_text())
    evidence = json.loads((BASE / "validacoes.json").read_text())
    summary = json.loads((BASE / "resumo_descritivo.json").read_text())
    revision = manifest["revisao"]
    with (BASE / "tabela_2024.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    codes = [row["codigo_ibge"] for row in rows]
    assert len(rows) == len(set(codes)) == 319 and codes == sorted(codes)
    expected = ("codigo_ibge regiao uf ano pop2022 observado_notificacoes observado_inc observado_log "
                "ano_inicio_historico ano_fim_historico ano_inicio_treino_painel ano_fim_treino_painel "
                "n_treino_painel mediana_hist_inc nivel_historico maximo_hist_inc recorde_2024 modelo_principal "
                "revisao_dados id_configuracao_e3 id_execucao_e4").split()
    models = ("ridge", "mediana", "gradient_boosting")
    for model in models:
        expected.extend(f"{name}_{model}" for name in
                        ("previsto_log_bruto", "previsto_log", "previsto_inc",
                         "excesso_log", "truncado", "razao_1mais_inc"))
    assert list(rows[0]) == expected and b"\r" not in (BASE / "tabela_2024.csv").read_bytes()
    git_command = ["git", "show", f"{revision}:dados/processed/incidencia_anual.csv"]
    annual = subprocess.run(git_command, cwd=ROOT, capture_output=True, check=True)
    print("Comando Git de conferência:", *git_command, "| saída", annual.returncode)
    data = {}
    for row in csv.DictReader(io.StringIO(annual.stdout.decode())):
        year = int(row["ano_epi"])
        if 2010 <= year <= 2024:
            key = row["codigo_ibge"], year
            assert key not in data
            data[key] = row
    for row in rows:
        assert all(row.values()) and None not in row
        c = row["codigo_ibge"]
        assert c.isascii() and c.isdigit() and len(c) == 7
        assert (row["ano"], row["modelo_principal"], row["revisao_dados"]) == ("2024", "ridge", revision)
        assert row["id_configuracao_e3"] == manifest["id_configuracao_e3"]
        assert row["id_execucao_e4"] == manifest["id_execucao_e4"]
        assert tuple(row[k] for k in ("ano_inicio_historico", "ano_fim_historico",
                     "ano_inicio_treino_painel", "ano_fim_treino_painel", "n_treino_painel")) == (
                         "2010", "2023", "2013", "2023", "3500")
        baseline = data[c, 2024]
        assert row["pop2022"] == baseline["pop2022"] and row["observado_notificacoes"] == baseline["casos_anuais"]
        assert (row["uf"], row["regiao"]) == (baseline["uf"], baseline["regiao"])
        assert all(data[c, y]["pop2022"] == row["pop2022"] for y in range(2010, 2025))
        actual = float(baseline["incidencia_anual"])
        assert float(row["observado_inc"]) == actual and close(row["observado_log"], math.log1p(actual))
        assert close(actual, int(row["observado_notificacoes"]) / int(row["pop2022"])*100000, 5e-12)
        history = [float(data[c, y]["incidencia_anual"]) for y in range(2010, 2024)
                   if data[c, y]["lacuna_fonte"] != "True"]  # ES 2021: 13 anos observados
        med, peak = median(history), max(history)
        assert close(row["mediana_hist_inc"], med) and float(row["maximo_hist_inc"]) == peak
        assert row["nivel_historico"] == ("baixa" if med < 100 else "media" if med < 300 else "alta")
        assert int(row["recorde_2024"]) == (actual > peak)
        assert close(row["previsto_log_bruto_mediana"], math.log1p(med))
        for m in models:
            raw = float(row[f"previsto_log_bruto_{m}"])
            z = max(0, raw)
            pred = math.expm1(z)
            assert math.isfinite(raw) and close(row[f"previsto_log_{m}"], z)
            assert close(row[f"previsto_inc_{m}"], pred)
            assert close(row[f"excesso_log_{m}"], math.log1p(actual) - z)
            assert close(row[f"razao_1mais_inc_{m}"], (1 + actual)/(1 + pred))
            assert int(row[f"truncado_{m}"]) == (raw < 0)
    assert sum(int(r["recorde_2024"]) for r in rows) == summary["recordes_estritos"]
    for m in models:
        stat = summary["modelos"][m]
        vals = [float(r[f"excesso_log_{m}"]) for r in rows]
        assert median(vals) == stat["mediana_excesso_log"]
        assert sum(v > 0 for v in vals) == stat["excesso_positivo"]
        assert sum(int(r[f"truncado_{m}"]) for r in rows) == stat["truncamentos"]
    assert manifest["protegidos_antes"] == manifest["protegidos_depois"]
    for section in ("saidas_sha256", "codigo_sha256"):
        for name, digest in manifest[section].items():
            assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == digest, name
    proof = evidence["invariancia"]
    assert proof["matrizes_identicas"] and proof["linhas_treino_sondadas"] == 3500
    assert set(proof["excessos_alterados_pela_sondagem"].values()) == {319}
    assert all(max(x.values()) <= 1e-12 for x in proof["diferenca_maxima_previsao_log"].values())
    print("OK 319 chaves, 39 campos completos, população fixa, fórmulas, recortes, resumos e hashes.",
          flush=True)
    with tempfile.TemporaryDirectory(prefix=".reexecucao-", dir=BASE) as tmp:
        cmd = [sys.executable, "-B", str(BASE / "e4.py"), "--saida", tmp]
        run = subprocess.run(cmd, capture_output=True, text=True)
        print("Comando interno:", *cmd)
        print("Código de saída interno:", run.returncode, flush=True)
        if run.returncode:
            print(run.stdout, run.stderr)
        run.check_returncode()
        for name in manifest["saidas_sha256"]:
            assert same_content(BASE / name, Path(tmp) / name), name
        replay = json.loads((Path(tmp) / "manifesto.json").read_text())
        for key in ("revisao", "id_execucao_e4", "configuracao_e3", "entradas"):
            assert manifest[key] == replay[key], key
    print("OK reexecução isolada, três saídas iguais (números a 1e-9).", flush=True)


if __name__ == "__main__":
    main()
