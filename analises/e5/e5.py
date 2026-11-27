"""Executa o cenário principal de E5. Cenários de E6 estão fora deste runner."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from estatistica import (LEVELS, blocks, confirmacao_uf, eligible_h3, evaluate, h3_weights, h4_uf, holm,
                         permute_h5, rng, sample_blocks, spearman, van_elteren, vectorize)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE.parent / "e3/requirements.lock"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def protect():
    snapshot = {}
    for area in ("analises/e3", "analises/e4"):
        base = ROOT/area
        snapshot[area+"/SHA256SUMS"] = sha(base/"SHA256SUMS")
        for line in (base/"SHA256SUMS").read_text().splitlines():
            digest,name=line.split(maxsplit=1)
            require(sha(base/name)==digest,f"Insumo anterior alterado: {area}/{name}")
    snapshot["HEAD"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    return snapshot


def read_input(conf):
    for name,digest in conf["entradas_sha256"].items():
        require(sha(ROOT/name)==digest,f"Entrada divergente: {name}")
    with (ROOT/"analises/e4/tabela_2024.csv").open(newline="",encoding="utf-8") as file:
        rows=list(csv.DictReader(file))
    codes=[r["codigo_ibge"] for r in rows]
    require(len(codes)==len(set(codes))==conf["n"] and codes==sorted(codes)
            and all(len(c)==7 and c.isascii() and c.isdigit() for c in codes),"Chave municipal inválida")
    for row in rows:
        require(list(row.values()).count("")==0 and None not in row.values()
            and (row["revisao_dados"],row["id_execucao_e4"],row["modelo_principal"],int(row["ano"]))
            == (conf["revisao"],conf["e4"],conf["modelo"],conf["ano"]),"E4 fora do contrato congelado")
    data={"codigo":np.array(codes),"regiao":np.array([r["regiao"] for r in rows]),
          "uf":np.array([r["uf"] for r in rows]),"nivel":np.array([r["nivel_historico"] for r in rows]),
          "pop":np.array([int(r["pop2022"]) for r in rows]),
          "excesso":np.array([float(r["excesso_log_ridge"]) for r in rows]),
          "recorde":np.array([int(r["recorde_2024"]) for r in rows])}
    # Temperatura 2010–2022 da Parte 1, lida na revisão congelada (ausente onde o clima é insuficiente).
    raw=subprocess.run(conf["clima_git"]["comando"],cwd=ROOT,capture_output=True,check=True).stdout
    require(hashlib.sha256(raw).hexdigest()==conf["clima_git"]["sha256"],"Clima da Parte 1 divergente")
    climate={r["codigo_ibge"]:(float(r["temp_hist"]) if r["clima_suficiente"]=="True" else np.nan)
             for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))}
    data["temp"]=np.array([climate[c] for c in codes])
    hist=[float(r["mediana_hist_inc"]) for r in rows]
    require(list(data["nivel"])==["baixa" if h<100 else "media" if h<300 else "alta" for h in hist],
            "D02 divergente")
    require(np.all(data["pop"]>=100000) and np.all(np.isfinite(data["excesso"])) and
            set(data["recorde"])=={0,1} and set(data["regiao"])==set(conf["regioes"])
            and len(set(data["uf"]))==conf["ufs"],"Valores ou cobertura inválidos")
    require(all(len(set(data["regiao"][data["uf"]==uf]))==1 for uf in set(data["uf"])),
            "UF associada a mais de uma região")
    return data


def add_holm(rows,conf):
    for row in rows.values():
        row["p_holm"]=None
    for family, size in conf["holm"].items():
        members=[r for r in rows.values() if r["familia"]==family]
        require(len(members)==size, f"Família {family} não tem {size} membros")
        for row,value in zip(members,holm([r["p_referencia"] for r in members]),strict=True):
            row["p_holm"]=value


def bootstrap(data,conf,weights,rows):
    b=conf["bootstrap"]
    targets=[k for k,r in rows.items() if r["efeito"] is not None and k!="H1_W"]
    grouped=blocks(data,conf)
    generator=rng(conf,b["fluxo"])
    samples={k:[] for k in targets}
    for _ in range(b["B"]):
        values,_=evaluate(vectorize(data,sample_blocks(grouped,generator)),conf,weights)
        for k in targets:
            if values[k] is not None:
                samples[k].append(values[k])
    for key,row in rows.items():
        successes=samples.get(key,[])
        row.update(ic95_inf=None,ic95_sup=None,rep_validas=len(successes),B=b["B"] if key in samples else 0,
                   status_ic="não se aplica ao diagnóstico W" if key=="H1_W" else "efeito não estimável")
        if key not in samples:
            continue
        if row["G_min_componente"] < b["ufa_min"]:
            row["status_ic"]="inviável: menos de três UFs em componente"
        elif len(successes)/b["B"]<b["validas_min"]:
            row["status_ic"]="inviável: menos de 95% de réplicas válidas"
        else:
            lo,hi=np.quantile(successes,b["q"],method="linear")
            row.update(ic95_inf=float(lo),ic95_sup=float(hi),
                       status_ic="discretizado: G < 10 em componente" if row["G_menor_10"] else "calculado")


def uf_support(data,conf):
    uf,reg,x,y,p=(data[k] for k in ("uf","regiao","excesso","recorde","pop"))
    cities = []
    for state in sorted(set(uf)):
        m=uf==state
        temp=data["temp"][m] if "temp" in data else np.array([])
        temp=temp[np.isfinite(temp)]
        cities.append({"uf":state,"regiao":reg[m][0],"n":int(m.sum()),
                       "excesso_medio_log":float(x[m].mean()),"recorde_proporcao":float(y[m].mean()),
                       "populacao_media":float(p[m].mean()),"participacao_municipios":float(m.mean()),
                       "temperatura_media":float(temp.mean()) if len(temp) else None})
    strata=eligible_h3(data,conf,"uf")
    eligible={u:1/(a+b+1) for u,(a,b) in strata.items() if min(a,b)>=conf["minimos"]["H3_lado_uf"]}
    groups=[(x[(uf==u)&(data["nivel"]=="baixa")],x[(uf==u)&(data["nivel"]=="alta")]) for u in eligible]
    d,_=van_elteren(groups,list(eligible.values())) if len(groups)>=conf["minimos"]["H3_ufs"] else (None,None)
    r,n,g,info=h4_uf(data,conf)
    result=[dict(id="H3_delta_V_ufs",efeito=d,n=sum(len(a)+len(b) for a,b in groups),G=len(groups),
                 unidade="δ",motivo="" if d is not None else "UFs elegíveis insuficientes"),
            dict(id="H4_rho_intra_uf",efeito=r,n=n,G=g,unidade="ρ",motivo="" if r is not None else "UFs elegíveis insuficientes"),
            dict(id="H4_rho_medias_uf",efeito=spearman(np.array([c["populacao_media"] for c in cities]),
                 np.array([c["excesso_medio_log"] for c in cities])),n=len(x),G=len(cities),unidade="ρ",motivo="")]
    with_temp=[c for c in cities if c["temperatura_media"] is not None]
    result.append(dict(id="H4_rho_temp_medias_uf",
                       efeito=spearman(np.array([c["temperatura_media"] for c in with_temp]),
                                       np.array([c["excesso_medio_log"] for c in with_temp])) if with_temp else None,
                       n=sum(c["n"] for c in with_temp),G=len(with_temp),unidade="ρ",
                       motivo="" if with_temp else "sem clima"))
    for region in [*conf["regioes"],"Sul__demais"]:
        a=[c for c in cities if c["regiao"]==region]
        b=[]
        if region=="Sul__demais":
            a=[c for c in cities if c["regiao"]=="Sul"]
            b=[c for c in cities if c["regiao"]!="Sul"]
        valid=len(a)>=3 and (not b or len(b)>=3)
        for hypothesis,key,unit,scale in (("H2","excesso_medio_log","log",1),("H5","recorde_proporcao","pp",100)):
            val=(np.mean([c[key] for c in a])-(np.mean([c[key] for c in b]) if b else 0))*scale if valid else None
            result.append(dict(id=f"{hypothesis}_media_uf_{region}",efeito=float(val) if val is not None else None,
                               n=sum(c["n"] for c in a+b),G=len(a)+len(b),unidade=unit,
                               motivo="" if valid else "menos de três UFs por lado"))
    regional={r:[c for c in cities if c["regiao"]==r] for r in conf["regioes"]}
    from itertools import combinations
    for r,s in combinations(conf["regioes"],2):
        a,b=regional[r],regional[s]
        valid=min(len(a),len(b))>=3
        for hyp,key,unit,scale in (("H2","excesso_medio_log","log",1),("H5","recorde_proporcao","pp",100)):
            diff=scale*(np.mean([c[key] for c in a])-np.mean([c[key] for c in b])) if valid else None
            result.append(dict(id=f"{hyp}_media_uf_{r}__{s}",efeito=float(diff) if diff is not None else None,
                               n=sum(c["n"] for c in a+b),G=len(a)+len(b),unidade=unit,
                               motivo="" if valid else "menos de três UFs por lado"))
    return result,cities,info,strata


def grouped_diagnostics(data,conf,h3,strata,info,expected):
    output=[]
    for r in conf["regioes"]:
        reg = data["regiao"] == r
        for lev in ("todos",*LEVELS):
            mask=reg if lev=="todos" else reg&(data["nivel"]==lev)
            x=data["excesso"][mask]
            output.append({"regiao":r,"nivel":lev,"n":len(x),"G":len(set(data["uf"][mask])),
                           "media":float(x.mean()) if len(x) else None,
                           "dp":float(x.std(ddof=1)) if len(x)>1 else None,
                           "mediana":float(np.median(x)) if len(x) else None,
                           "diq":float(np.diff(np.quantile(x,[.25,.75]))[0]) if len(x) else None,
                           "min":float(min(x)) if len(x) else None,"max":float(max(x)) if len(x) else None,
                           "empates":len(x)-len(set(x)),"pop_distinta":len(set(data["pop"][mask])),
                           "recordes":int(data["recorde"][mask].sum())})
    for lev in LEVELS:
        mask=data["nivel"]==lev
        x=data["excesso"][mask]
        output.append({"regiao":"todas","nivel":lev,"n":len(x),"G":len(set(data["uf"][mask])),
                       "media":float(x.mean()) if len(x) else None,"dp":float(x.std(ddof=1)) if len(x)>1 else None,
                       "mediana":float(np.median(x)) if len(x) else None,
                       "diq":float(np.diff(np.quantile(x,[.25,.75]))[0]) if len(x) else None,
                       "min":float(min(x)) if len(x) else None,"max":float(max(x)) if len(x) else None,
                       "empates":len(x)-len(set(x)),"pop_distinta":len(set(data["pop"][mask])),
                       "recordes":int(data["recorde"][mask].sum())})
    exclusions=[]
    for group, counts, minimum, hypothesis in (("regiao",eligible_h3(data,conf),conf["minimos"]["H3_lado_regiao"],"H3"),
                                                ("uf",strata,conf["minimos"]["H3_lado_uf"],"H3")):
        for label,(a,b) in counts.items():
            exclusions.append(dict(hipotese=hypothesis,estrato=group,grupo=label,n=int((data[group]==label).sum()),
                                   baixa=a,alta=b,elegivel=int(min(a,b)>=minimum),
                                   motivo="" if min(a,b)>=minimum else f"menos de {minimum} em baixa ou alta"))
    exclusions += [dict(hipotese="H4",estrato="uf",grupo=r["uf"],n=r["n"],baixa=None,alta=None,
                        elegivel=int(r["elegivel"]),motivo=r["motivo"]) for r in info]
    return output,exclusions


DECISOES=(  # hipótese, efeito, teste e hipótese nula, na ordem do relatório
    ("H1","H1_W","Shapiro–Wilk","o excesso segue distribuição normal"),
    ("H2","H2_epsilon2","Kruskal–Wallis, 5 regiões","o excesso tem a mesma distribuição nas regiões"),
    ("H2","H2_welch","ANOVA de Welch (concordância)","o excesso tem a mesma média nas regiões"),
    ("H2","H2_kw_medias_uf","Kruskal–Wallis nas médias das 27 UFs (permutação)","idem, com a UF como unidade"),
    ("H3","H3_delta_V","Van Elteren bilateral, baixa × alta dentro da região","o excesso é igual entre baixa e alta"),
    ("H3","H3_delta_global","Mann–Whitney unilateral, baixa > alta","o excesso é igual entre baixa e alta"),
    ("H3","H3_epsilon2_tres_niveis","Kruskal–Wallis, 3 níveis","o excesso tem a mesma distribuição nos níveis"),
    ("H3","H3_welch","ANOVA de Welch (concordância)","o excesso tem a mesma média nos níveis"),
    ("H4","H4_rho","Spearman, população","correlação nula com a população"),
    ("H4","H4_rho_temp","Spearman, temperatura 2010–2022","correlação nula com a temperatura"),
    ("H4","H4_rho_medias_uf","Spearman nas médias das UFs, população","idem, com a UF como unidade"),
    ("H4","H4_rho_temp_medias_uf","Spearman nas médias das UFs, temperatura","idem, com a UF como unidade"),
    ("H5","H5_V","Qui-quadrado região × recorde","a proporção de recordes é igual nas regiões"))


def decisions(rows,support,alpha):
    """Decisão a alfa com o p que vale para cada teste: Holm na família, permutação nas UFs, bruto nos demais."""
    pool={**{r["id"]:r for r in support},**rows}
    out=[]
    for hypothesis,key,test,null in DECISOES:
        r=pool[key]
        p,kind=((r["p_holm"],"Holm") if r.get("p_holm") is not None else
                (r["p_permutacao"],"permutação") if r.get("p_permutacao") is not None else (r["p_referencia"],"bruto"))
        out.append(dict(hipotese=hypothesis,id=key,teste=test,h0=null,estatistica=r.get("estatistica"),p=p,p_tipo=kind,
                        efeito=r.get("efeito"),ic95_inf=r.get("ic95_inf"),ic95_sup=r.get("ic95_sup"),
                        n=r.get("n"),G=r.get("G"),
                        decisao=None if p is None else "rejeita H0" if p<alpha else "não rejeita H0"))
    return out


def analysis(data,conf,out):
    weights=h3_weights(data,conf)
    rows,expected=evaluate(data,conf,weights,tests=True)
    index=np.array([conf["regioes"].index(r) for r in data["regiao"]])
    h5=permute_h5(index,data["recorde"],conf["permutacao_H5"]["B"],rng(conf,conf["permutacao_H5"]["fluxo"]))
    if h5 is not None and rows["H5_V"]["efeito"] is not None:
        h5.update(min_esperado=float(expected.min()),frequencias_esperadas=expected.tolist(),
                  p_pearson=rows["H5_V"]["p_referencia"])
        h5["p_da_familia_P"]="permutação" if expected.min()<conf["permutacao_H5"]["min_esperado"] else "Pearson"
        if h5["p_da_familia_P"]=="permutação":
            rows["H5_V"]["p_referencia"]=h5["p"]
    add_holm(rows,conf)
    print("OK estatísticas de referência e famílias congeladas",flush=True)
    bootstrap(data,conf,weights,rows)
    print(f"OK bootstrap de {conf['bootstrap']['B']} réplicas por UF",flush=True)
    support,cities,info,strata=uf_support(data,conf)
    confirmed={r["id"]:r for r in confirmacao_uf(cities,conf["regioes"],conf["permutacao_H2_uf"]["B"],
                                                    rng(conf,conf["permutacao_H2_uf"]["fluxo"]))}
    support.insert(0,dict(id="H2_kw_medias_uf",efeito=confirmed["H2_kw_medias_uf"]["efeito"],n=len(data["excesso"]),
                          G=len(cities),unidade="ε²",motivo=""))
    for row in support:  # p só para os testes de confirmação; os demais são efeitos descritivos
        c=confirmed.get(row["id"],{})
        row.update(estatistica=c.get("estatistica"),p_referencia=c.get("p_referencia"),p_permutacao=c.get("p_permutacao"))
    groups,exclusions=grouped_diagnostics(data,conf,weights,strata,info,expected)
    leave=[]
    for uf in sorted(set(data["uf"])):
        remaining=vectorize(data,data["uf"]!=uf)
        w=h3_weights(remaining,conf)
        effects,_=evaluate(remaining,conf,w)
        uf_effects,*_=uf_support(remaining,conf)
        for k,val in effects.items():
            if k!="H1_W":
                leave.append(dict(uf_retirada=uf,id=k,efeito=val,regioes_H3="|".join(w) if k=="H3_delta_V" else "",
                                  motivo="" if val is not None else "sem suporte ou variação"))
        for rec in uf_effects:
            leave.append(dict(uf_retirada=uf,id=rec["id"],efeito=rec["efeito"],regioes_H3="",motivo=rec["motivo"]))
    amplitudes=[]
    for base in [*rows.values(),*support]:
        k=base["id"]
        nums=[r["efeito"] for r in leave if r["id"]==k and r["efeito"] is not None]
        amplitudes.append(dict(id=k,n_exclusoes_validas=len(nums),min=min(nums) if nums else None,
                               max=max(nums) if nums else None))
    outputs={"resultados.csv":list(rows.values()),"grupos.csv":groups,"estratos.csv":exclusions,
             "diagnosticos_uf.csv":support,"ufs.csv":cities,"h4_intra_uf.csv":info,
             "exclusao_uf.csv":leave,"amplitude_exclusao_uf.csv":amplitudes,
             "decisoes.csv":decisions(rows,support,conf["alpha_referencia"])}
    for f,tab in outputs.items():
        csv_write(out/f,tab)
    dump(out/"h5_permutacao.json",h5)
    return rows, list(outputs)+["h5_permutacao.json"]


def main():
    from figuras import render
    parser=argparse.ArgumentParser()
    parser.add_argument("--saida",type=Path,default=HERE)
    out=parser.parse_args().saida.resolve()
    require(out.is_relative_to(HERE),"Somente pasta de E5")
    out.mkdir(parents=True,exist_ok=True)
    before=protect()
    freeze_path=HERE/"congelamento.json"
    approved=HERE/"codigo_antes.sha256"
    for line in approved.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(HERE/name)==digest,f"Código congelado alterado: {name}")
    conf=json.loads(freeze_path.read_text())
    versions=dict(line.split("==") for line in LOCK.read_text().splitlines())
    require(platform.python_version()=="3.12.16" and all(importlib.metadata.version(n)==v for n,v in versions.items()),
            "Ambiente divergente")
    data=read_input(conf)
    with threadpool_limits(limits=1):
        libraries=threadpool_info()
        require(all(lib["num_threads"]==1 for lib in libraries) and os.environ.get("PYTHONHASHSEED")=="221119",
                "Threads ou hash de Python divergentes")
        rows,files=analysis(data,conf,out)
        files+=render(data,conf,out)
    after=protect()
    changed=[k for k in before if before[k]!=after[k]]
    require(not changed,"Arquivo protegido mudou durante execução")
    dump(out/"manifesto.json",{"parametros_sha256":sha(freeze_path),"freeze_codigo_sha256":sha(approved),
         "insumos":conf["entradas_sha256"],"revisao":conf["revisao"],"python":platform.python_version(),
         "dependencias":versions,"runtime":libraries,"estado_antes":before,"estado_depois":after,
         "mudancas_externas":changed,"saidas_sha256":{name:sha(out/name) for name in files}})
    for k in ("H1_W","H2_epsilon2","H3_delta_V","H4_rho","H4_rho_temp","H5_V"):
        print(json.dumps(rows[k],ensure_ascii=False))
    print("OK somente E5 cenário 0",flush=True)


if __name__=="__main__":
    main()
