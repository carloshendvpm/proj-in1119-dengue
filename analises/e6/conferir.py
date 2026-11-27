"""Recálculo separado das entradas e efeitos e reexecução isolada de E6."""
import csv
import io
import itertools
import json
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import numpy as np
from scipy import stats

from e6 import HERE, ROOT, sha


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-12)


def delta_from_pairs(a,b):
    return sum((x>y)-(x<y) for x,y in itertools.product(a,b))/(len(a)*len(b))


def main():
    freeze=json.loads((HERE/"congelamento.json").read_text())
    diag=json.loads((HERE/"diagnostico.json").read_text())
    manifest=json.loads((HERE/"manifesto.json").read_text())
    matrix=rows(HERE/"matriz.csv")
    conclusions=rows(HERE/"conclusoes.csv")
    effects={(r["cenario"],r["id"]):r for r in rows(HERE/"efeitos.csv")}
    allsc={i:rows(HERE/f"cenarios/{i}.csv") for i in freeze["ids"]}
    assert {i for i in allsc}=={0,1,2,3,4,6,10,11}
    assert len(matrix)==len({(r["hipotese"],r["cenario"]) for r in matrix})==5*8
    assert all(len({r["codigo_ibge"] for r in tab})==len(tab)==319 for tab in allsc.values())
    source={r["codigo_ibge"]:r for r in rows(ROOT/"analises/e4/tabela_2024.csv")}
    errors=defaultdict(list)
    for row in rows(ROOT/"analises/e3/validacao_temporal.csv"):
        if row["modelo"]=="ridge" and 2019<=int(row["ano_alvo"])<=2023:
            errors[row["codigo_ibge"]].append(float(row["abs_erro_log"]))
    hist=defaultdict(list)
    annual=subprocess.run(freeze["anual_git"]["comando"],cwd=ROOT,capture_output=True,check=True)
    print("Comando Git:",*annual.args,"| código:",annual.returncode)
    for row in csv.DictReader(io.StringIO(annual.stdout.decode())):
        if 2010<=int(row["ano_epi"])<=2023 and row["lacuna_fonte"]!="True":  # ES 2021 fora
            hist[row["codigo_ibge"]].append(float(row["incidencia_anual"]))
    gaps={c for c,_ in json.loads((ROOT/"analises/e3/manifesto.json").read_text())["lacunas_fonte"]}
    e5_freeze=json.loads((ROOT/"analises/e5/congelamento.json").read_text())
    clima=subprocess.run(e5_freeze["clima_git"]["comando"],cwd=ROOT,capture_output=True,check=True).stdout
    climate={r["codigo_ibge"]:r for r in csv.DictReader(io.StringIO(clima.decode()))}
    period={0:"temp_hist",10:"temp_2010_2015",11:"temp_2016_2019"}
    n_floor=0
    for i,tab in allsc.items():
        for row in tab:
            c=row["codigo_ibge"]
            raw=source[c]
            assert (row["regiao"],row["uf"],row["pop2022"])==(raw["regiao"],raw["uf"],raw["pop2022"])
            assert row["nivel_historico"]==(raw["nivel_historico"] if i!=4 else (
                "baixa" if median(hist[c])<diag["tercis"][0] else "media" if median(hist[c])<diag["tercis"][1] else "alta"))
            assert len(hist[c])==14-(c in gaps) and len(errors[c])==5-(c in gaps)
            expected_temp=climate[c][period.get(i,"temp_hist")] if climate[c]["clima_suficiente"]=="True" else ""
            assert (row["temp_hist"]=="" and expected_temp=="") or close(row["temp_hist"],expected_temp)
            column={1:"mediana",2:"gradient_boosting"}.get(i,"ridge")
            x=float(raw[f"excesso_log_{column}"])
            if i==3:
                error=median(errors[c])
                n_floor+=error<=.1
                assert close(row["divisor_erro_tipico_log"],max(.1,error))
                x/=max(.1,error)
            assert close(row["excesso"],x)
            threshold=sorted(hist[c],reverse=True)[1 if i==6 else 0]
            assert float(row["limiar_recorde_inc"])==threshold
            assert int(row["recorde"])==(float(raw["observado_inc"])>threshold)
    assert n_floor==diag["municipios_no_piso"]
    for tag,id_ in effects:
        item=effects[tag,id_]
        tab=allsc[int(tag.split("_")[0])]
        z=[float(r["excesso"]) for r in tab]
        regs=sorted({r["regiao"] for r in tab})
        e=item["efeito"]
        if id_=="H1_assimetria":
            assert close(e,stats.skew(z,bias=False))
        elif id_=="H1_curtose_excesso":
            assert close(e,stats.kurtosis(z,bias=False))
        elif id_=="H2_epsilon2":
            assert close(e,stats.kruskal(*[[x for x,r in zip(z,tab) if r["regiao"]==g] for g in regs]).statistic/318)
        elif id_=="H2_delta_Sul__demais":
            assert close(e,delta_from_pairs([x for x,r in zip(z,tab) if r["regiao"]=="Sul"],
                                             [x for x,r in zip(z,tab) if r["regiao"]!="Sul"]))
        elif id_=="H3_delta_V" and e:
            parts=[]
            for g in item["regioes_H3"].split("|"):
                a=[r for r in tab if r["regiao"]==g and r["nivel_historico"]=="baixa"]
                b=[r for r in tab if r["regiao"]==g and r["nivel_historico"]=="alta"]
                part_weight=len(a)*len(b)/(len(a)+len(b)+1)
                parts.append((part_weight,delta_from_pairs([float(r["excesso"]) for r in a],
                    [float(r["excesso"]) for r in b]),min(len({r["uf"] for r in a}),len({r["uf"] for r in b}))))
            assert close(e,sum(w*d for w,d,_ in parts)/sum(w for w,_,_ in parts))
            assert int(item["G_min_componente"])==min(g for _,_,g in parts)
        elif id_=="H4_rho":
            assert close(e,stats.spearmanr([int(r["pop2022"]) for r in tab],z).statistic)
        elif id_=="H4_rho_temp":
            pairs=[(float(r["temp_hist"]),x) for r,x in zip(tab,z) if r["temp_hist"]]
            assert len(pairs)==int(item["n"])==301
            assert close(e,stats.spearmanr(*zip(*pairs)).statistic)
        elif id_=="H5_V":
            contingency=[[sum(r["regiao"]==g and int(r["recorde"])==j for r in tab) for j in (0,1)] for g in regs]
            assert close(e,math.sqrt(stats.chi2_contingency(contingency,correction=False).statistic/319))
        if item["ic95_inf"]:
            assert int(item["rep_validas"])>=math.ceil(.95*4999) and int(item["G_min_componente"])>=3
        elif e:
            assert int(item["rep_validas"])<math.ceil(.95*4999) or int(item["G_min_componente"])<3
    for i in "0123":
        assert effects[i,"H3_delta_V"]["rep_validas"]=="4233"
        assert effects[i,"H3_delta_V"]["ic95_inf"]==""
        assert diag["replicas_pequenas_CO"][i]=={"n_CO_menor_5":28,"H2_validas_n_CO_menor_5":28,"H4_CO_indefinidas_n_CO_menor_5":28}
    comp=rows(HERE/"comparacoes.csv")
    assert all(r["hipotese"] in ("H2","H3","H4","H5") and "p_referencia" not in r for r in comp)
    for r in conclusions:
        states={x["classificacao"] for x in comp if x["hipotese"]==r["hipotese"]}
        expect=("sensível" if "sensível" in states else "indeterminada" if "indeterminada" in states
                else "estável no conjunto avaliado" if states else "diagnóstica")
        assert r["classificacao"]==expect
    for name,digest in manifest["saidas_sha256"].items():
        assert sha(HERE/name)==digest
    assert ElementTree.parse(HERE/"h1_qq.svg").getroot().tag.endswith("svg")
    print("OK chaves, transformações, efeitos, regra de IC, 40 células e classificações.",flush=True)
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".reexecucao-") as folder:
        cmd=[sys.executable,"-B",str(HERE/"e6.py"),"--saida",folder]
        run=subprocess.run(cmd,capture_output=True,text=True)
        print("Comando interno:",*cmd,"| código de saída:",run.returncode,flush=True)
        if run.returncode:
            print(run.stdout,run.stderr)
        run.check_returncode()
        replay=json.loads((Path(folder)/"manifesto.json").read_text())
        assert replay["insumos"]==manifest["insumos"] and replay["parametros_sha256"]==manifest["parametros_sha256"]
        for name in manifest["saidas_sha256"]:
            assert (Path(folder)/name).read_bytes()==(HERE/name).read_bytes(),name
    print(f"OK {len(manifest['saidas_sha256'])} saídas reproduzidas byte a byte.",flush=True)


if __name__=="__main__":
    main()
