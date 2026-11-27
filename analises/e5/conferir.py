"""Conferência por fórmulas independentes e reexecução isolada de E5."""
import csv
import math
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy import stats

from e5 import HERE, ROOT, sha


def load(path):
    with path.open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def close(x,y):
    return math.isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-9)


def main():
    config=json.loads((HERE/"congelamento.json").read_text())
    manifest=json.loads((HERE/"manifesto.json").read_text())
    base=load(ROOT/"analises/e4/tabela_2024.csv")
    results={r["id"]:r for r in load(HERE/"resultados.csv")}
    regional=[np.array([float(r["excesso_log_ridge"]) for r in base if r["regiao"]==reg]) for reg in config["regioes"]]
    x=[float(r["excesso_log_ridge"]) for r in base]
    pop=[int(r["pop2022"]) for r in base]
    w,p=stats.shapiro(x)
    assert close(results["H1_W"]["estatistica"],w) and close(results["H1_W"]["p_referencia"],p)
    assert close(results["H1_assimetria"]["efeito"],stats.skew(x,bias=False))
    assert close(results["H1_curtose_excesso"]["efeito"],stats.kurtosis(x,bias=False))
    h,p=stats.kruskal(*regional)
    assert close(results["H2_epsilon2"]["efeito"],h/318)
    assert close(results["H2_epsilon2"]["p_referencia"],p)
    num,den,var=0.,0.,0.
    for reg in config["regioes"]:
        a=[float(r["excesso_log_ridge"]) for r in base if r["regiao"]==reg and r["nivel_historico"]=="baixa"]
        b=[float(r["excesso_log_ridge"]) for r in base if r["regiao"]==reg and r["nivel_historico"]=="alta"]
        if min(len(a),len(b))<5:
            assert results[f"H3_delta_{reg}"]["efeito"]==""
            continue
        comparisons=[1 if i>j else 0 if i<j else .5 for i in a for j in b]
        n=len(a)+len(b)
        weight=1/(n+1)
        pairs=len(comparisons)
        num+=weight*(sum(comparisons)-pairs/2)
        den+=weight*pairs
        counts=Counter(a+b)
        var+=weight**2*pairs/12*(n+1-sum(k**3-k for k in counts.values())/(n*(n-1)))
    assert close(results["H3_delta_V"]["efeito"],2*num/den)
    assert close(results["H3_delta_V"]["p_referencia"],math.erfc(abs(num/math.sqrt(var))/math.sqrt(2)))
    rho,p=stats.spearmanr(pop,x)
    assert close(results["H4_rho"]["efeito"],rho) and close(results["H4_rho"]["p_referencia"],p)
    # Padronização por UF torna o Pearson combinado igual à média das correlações ponderada por n.
    d=load(HERE/"h4_intra_uf.csv")
    eligible=[r for r in d if r["elegivel"]=="True"]
    n=sum(int(r["n"]) for r in eligible)
    for r in eligible:
        block=[row for row in base if row["uf"]==r["uf"]]
        expected=stats.spearmanr([int(y["pop2022"]) for y in block],[float(y["excesso_log_ridge"]) for y in block]).statistic
        assert close(r["rho_uf"],expected) and close(r["peso_intra_uf"],len(block)/n)
    intrauf=sum(float(r["peso_intra_uf"])*float(r["rho_uf"]) for r in eligible)
    uf={r["id"]:r for r in load(HERE/"diagnosticos_uf.csv")}
    assert close(uf["H4_rho_intra_uf"]["efeito"],intrauf)
    table=[[sum(r["regiao"]==g and r["recorde_2024"]==outcome for r in base) for outcome in ("0","1")]
           for g in config["regioes"]]
    pearson=stats.chi2_contingency(table,correction=False)
    assert close(results["H5_V"]["efeito"],math.sqrt(pearson.statistic/319))
    perm=json.loads((HERE/"h5_permutacao.json").read_text())
    assert close(perm["p_pearson"],pearson.pvalue) and close(perm["min_esperado"],pearson.expected_freq.min())
    assert close(perm["p"],(1+perm["extremos"])/5001)
    for f,size in config["holm"].items():
        vals=[r for r in results.values() if r["familia"]==f]
        assert len(vals)==size
        valid=sorted((r for r in vals if r["p_referencia"]),key=lambda r:float(r["p_referencia"]))
        adjusted=0
        for j,row in enumerate(valid):
            adjusted=max(adjusted,min(1,(size-j)*float(row["p_referencia"])))
            assert close(row["p_holm"],adjusted)
        assert all(r["p_holm"]=="" for r in vals if not r["p_referencia"])
    for r in results.values():
        if r["ic95_inf"]:
            assert int(r["rep_validas"])>=math.ceil(4999*.95)
            assert int(r["G_min_componente"])>=3
            assert float(r["ic95_inf"])<=float(r["ic95_sup"])
            assert r["status_ic"].startswith("discretizado")==bool(int(r["G_menor_10"]))
    loo=load(HERE/"exclusao_uf.csv")
    assert len({r["uf_retirada"] for r in loo})==27
    assert len({(r["uf_retirada"],r["id"]) for r in loo})==len(loo)
    for name,digest in manifest["saidas_sha256"].items():
        assert sha(HERE/name)==digest
    for name in ("diagnosticos.svg","pressupostos.svg"):
        assert ElementTree.parse(HERE/name).getroot().tag=="{http://www.w3.org/2000/svg}svg"
    print("OK efeitos e testes primários, Holm, H4 intra-UF, critérios de IC, 27 exclusões, figuras e hashes.",flush=True)
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".reexecucao-") as tmp:
        command=[sys.executable,"-B",str(HERE/"e5.py"),"--saida",tmp]
        run=subprocess.run(command,text=True,capture_output=True)
        print("Comando interno:",*command,"| código de saída:",run.returncode,flush=True)
        if run.returncode:
            print(run.stdout,run.stderr,flush=True)
        run.check_returncode()
        another=json.loads((Path(tmp)/"manifesto.json").read_text())
        assert manifest["parametros_sha256"]==another["parametros_sha256"]
        assert manifest["insumos"]==another["insumos"]
        for name in manifest["saidas_sha256"]:
            assert (HERE/name).read_bytes()==(Path(tmp)/name).read_bytes(),name
    print(f"OK {len(manifest['saidas_sha256'])} saídas idênticas byte a byte.",flush=True)


if __name__=="__main__":
    main()
