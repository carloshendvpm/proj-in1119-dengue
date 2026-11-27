"""Executa somente o núcleo de E6 aprovado em D09."""
import argparse
import csv
import io
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
E5 = HERE.parent / "e5"
sys.path.insert(0, str(E5))
from e5 import ROOT, csv_write, dump, protect, read_input, require, sha, uf_support
from estatistica import (blocks, chi_table, dominance, h3_weights, kw, moments, rng,
                         sample_blocks, spearman, van_elteren, vectorize)

NAMES = {0: "Ridge · E5", 1: "Mediana histórica", 2: "Gradient boosting",
         3: "Ridge / erro típico", 4: "Tercis históricos", 6: "Segundo maior ano",
         10: "Temperatura 2010–2015", 11: "Temperatura 2016–2019"}
PRIMARY = {"H1":"H1_assimetria","H2":"H2_epsilon2","H3":"H3_delta_V","H4":"H4_rho","H5":"H5_V"}
MUNICIPAL = {"H2_delta_Sul__demais":"H2_media_uf_Sul__demais",
             "H3_delta_V":"H3_delta_V_ufs","H4_rho":"H4_rho_intra_uf",
             "H4_rho_temp":"H4_rho_temp_medias_uf",
             "H5_diff_pp_Sul__demais":"H5_media_uf_Sul__demais"}
SECONDARY = {"H2":"H2_delta_Sul__demais","H4":"H4_rho_temp","H5":"H5_diff_pp_Sul__demais"}


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def snapshots():
    protected=protect()
    protected["E5/SHA256SUMS"]=sha(E5/"SHA256SUMS")
    for line in (E5/"SHA256SUMS").read_text().splitlines():
        checksum,name=line.split(maxsplit=1)
        require(sha(E5/name)==checksum,f"E5 alterada: {name}")
    return protected


def errors_from_e3(codes, rows, years, floor, gaps=frozenset()):
    """Erro típico do Ridge fora do treino; lacunas da fonte (ver manifesto de E3) não têm erro."""
    expected={(c,y) for c in codes for y in years}-set(gaps)
    errors={}
    for row in rows:
        if row["modelo"]!="ridge":
            continue
        key=(row["codigo_ibge"],int(row["ano_alvo"]))
        value=float(row["abs_erro_log"])
        require(key in expected and key not in errors and math.isfinite(value) and value>=0,
                f"Erro pré-2024 inválido: {key}")
        errors[key]=value
    require(set(errors)==expected,"Falta erro Ridge fora do treino: cenário 3 incompleto")
    raw=np.array([np.median([errors[c,y] for y in years if (c,y) in errors]) for c in codes])
    return raw,np.maximum(floor,raw)


def history_thresholds(codes, rows, bounds):
    years=range(bounds[0],bounds[1]+1)
    expected={(c,y) for c in codes for y in years}
    hist={}
    for row in rows:
        y=int(row["ano_epi"])
        if y not in years:
            continue
        if row.get("lacuna_fonte")=="True":  # ES 2021: fora do histórico, como em E4 e no notebook
            expected.discard((row["codigo_ibge"],y))
            continue
        key=(row["codigo_ibge"],y)
        value=float(row["incidencia_anual"])
        require(key in expected and key not in hist and math.isfinite(value) and value>=0
                and row["ano_completo"]=="True",f"Histórico inválido: {key}")
        hist[key]=value
    require(set(hist)==expected,"Histórico não completo")
    values=[np.sort([hist[c,y] for y in years if (c,y) in hist]) for c in codes]
    return (np.array([v[-1] for v in values]),np.array([v[-2] for v in values]),
            np.array([np.median(v) for v in values]))


def tercile_groups(values, quantiles):
    cut=np.quantile(values,quantiles,method="linear")
    if cut[0]==cut[1]:
        return cut,None
    return cut,np.where(values<cut[0],"baixa",np.where(values<cut[1],"media","alta"))


def data_cases(freeze,cfg):
    base=read_input(cfg)
    rows=read_csv(ROOT/"analises/e4/tabela_2024.csv")
    codes=list(base["codigo"])
    gaps={tuple(g) for g in json.loads((ROOT/"analises/e3/manifesto.json").read_text())["lacunas_fonte"]}
    raw,error=errors_from_e3(codes,read_csv(ROOT/"analises/e3/validacao_temporal.csv"),
                            freeze["anos_erro"],freeze["piso_log"],gaps)
    # Subperíodos da temperatura (Parte 1), na mesma amostra de clima suficiente; só para a H4.
    clima=subprocess.run(cfg["clima_git"]["comando"],cwd=ROOT,capture_output=True,check=True).stdout
    import hashlib
    require(hashlib.sha256(clima).hexdigest()==cfg["clima_git"]["sha256"],"Clima da Parte 1 divergente")
    climate={r["codigo_ibge"]:r for r in csv.DictReader(io.StringIO(clima.decode("utf-8")))}
    periods={int(i):np.array([float(climate[c][col]) if climate[c][col] else np.nan for c in codes])
             for i,col in cfg["e6_reservado"]["clima_subperiodos"].items()}
    git_cmd=freeze["anual_git"]["comando"]
    annual=subprocess.run(git_cmd,cwd=ROOT,capture_output=True,check=True)
    require(hashlib.sha256(annual.stdout).hexdigest()==freeze["anual_git"]["sha256"],"Git anual divergente")
    print("Comando:",*git_cmd,"| código de saída:",annual.returncode,flush=True)
    maximum,second,hist_median=history_thresholds(codes,csv.DictReader(io.StringIO(
        annual.stdout.decode("utf-8"))),freeze["historico"])
    observed=np.array([float(r["observado_inc"]) for r in rows])
    require(np.array_equal(maximum,[float(r["maximo_hist_inc"]) for r in rows])
            and np.array_equal(hist_median,[float(r["mediana_hist_inc"]) for r in rows])
            and np.array_equal(observed>maximum,base["recorde"]), "Reconciliação de recordes ou histórico falhou")
    cuts,levels=tercile_groups(hist_median,freeze["tercis"])
    cases={0:base,1:{**base,"excesso":np.array([float(r["excesso_log_mediana"]) for r in rows])},
           2:{**base,"excesso":np.array([float(r["excesso_log_gradient_boosting"]) for r in rows])},
           3:{**base,"excesso":base["excesso"]/error},
           4:None if levels is None else {**base,"nivel":levels},
           6:{**base,"recorde":(observed>second).astype(int)},
           **{i:{**base,"temp":t} for i,t in periods.items()}}
    extra={"observado":observed,"mediana_historica":hist_median,"maximo":maximum,"segundo":second,
           "erro_sem_piso":raw,"erro_tipico":error}
    indicators={"tercis":cuts.tolist(),"piso_log":freeze["piso_log"],
                "municipios_no_piso":int(np.count_nonzero(raw<=freeze["piso_log"])),
                "cadastros_mudaram_tercis":int(np.count_nonzero(levels!=base["nivel"])) if levels is not None else None,
                "contagem_recorde_0":int(base["recorde"].sum()),"contagem_segundo_maior":int(cases[6]["recorde"].sum())}
    return cases,extra,indicators


def effect(data,cfg,weights,kind):
    x,y,r,n=data["excesso"],data["recorde"],data["regiao"],data["nivel"]
    parts=[r==g for g in cfg["regioes"]]
    if kind=="H1":
        skew,kurt=moments(x)
        return {"H1_assimetria":skew,"H1_curtose_excesso":kurt,
                "H1_mediana":float(np.median(x)),"H1_diq":float(np.diff(np.quantile(x,[.25,.75]))[0])}
    if kind=="H2":
        value=kw([x[m] for m in parts])
        south=r=="Sul"
        return {"H2_epsilon2":value/(len(x)-1) if value is not None else None,
                "H2_delta_Sul__demais":dominance(x[south],x[~south])}
    if kind=="H3":
        pair=[(x[(r==g)&(n=="baixa")],x[(r==g)&(n=="alta")]) for g in weights]
        value,_=van_elteren(pair,list(weights.values())) if len(weights)>=cfg["minimos"]["H3_regioes"] else (None,None)
        return {"H3_delta_V":value}
    if kind=="H4":
        ok=np.isfinite(data["temp"])  # clima só onde a temperatura 2010–2022 é suficiente
        return {"H4_rho":spearman(data["pop"],x),"H4_rho_Centro-Oeste":
                spearman(data["pop"][parts[0]],x[parts[0]]),"H4_rho_temp":spearman(data["temp"][ok],x[ok])}
    if kind=="H5":
        chi,_=chi_table([m.sum() for m in parts],[y[m].sum() for m in parts])
        south=r=="Sul"
        groups={f"H5_prop_{g}":float(y[m].mean()) if m.any() else None for g,m in zip(cfg["regioes"],parts)}
        return {"H5_V":math.sqrt(chi/len(y)) if chi is not None else None,
                "H5_diff_pp_Sul__demais":float(100*(y[south].mean()-y[~south].mean())) if south.any() and (~south).any() else None,**groups}
    raise ValueError(kind)


def support_masks(data,cfg,weights,identifier):
    reg=data["regiao"]
    regions=[reg==r for r in cfg["regioes"]]
    all_rows=np.ones(len(reg),dtype=bool)
    if identifier=="H3_delta_V":
        parts=[(reg==r)&(data["nivel"]==level) for r in weights for level in ("baixa","alta")]
        return np.logical_or.reduce(parts) if parts else ~all_rows,parts
    if identifier.endswith("Sul__demais"):
        sul=reg=="Sul"
        return all_rows,[sul,~sul]
    if identifier in ("H2_epsilon2","H5_V"):
        return all_rows,regions
    if identifier=="H4_rho_temp":
        ok=np.isfinite(data["temp"])
        return ok,[ok]
    if identifier=="H4_rho_Centro-Oeste":
        return regions[0],regions[:1]
    if identifier.startswith("H5_prop_"):
        mask=reg==identifier.removeprefix("H5_prop_")
        return mask,[mask]
    return all_rows,[all_rows]


def interval(values,g_min,value,boot):
    if value is None:
        return None,None,"efeito não estimável"
    limits=[]
    if g_min<boot["ufa_min"]:
        limits.append("G mínimo <3")
    if len(values)/boot["B"]<boot["validas_min"]:
        limits.append("réplicas válidas <95%")
    if limits:
        return None,None,"; ".join(limits)
    a,b=np.quantile(values,boot["q"],method="linear")
    return float(a),float(b),"discretizado (G <10)" if g_min<boot["alerta_G_menor_que"] else "calculado"


def effect_row(data,cfg,weights,identifier,value,samples,tag,boot):
    selected,parts=support_masks(data,cfg,weights,identifier)
    g=len(set(data["uf"][selected]))
    g_min=min((len(set(data["uf"][p])) for p in parts),default=0)
    lo,hi,status=interval(samples,g_min,value,boot)
    return {"cenario":tag,"id":identifier,"efeito":value,"n":int(selected.sum()),"G":g,
            "G_min_componente":g_min,"G_menor_10":int(g<10 or g_min<10),"rep_validas":len(samples),
            "B":boot["B"],"ic95_inf":lo,"ic95_sup":hi,"status_ic":status,
            "regioes_H3":"|".join(weights) if identifier=="H3_delta_V" else ""}


def run_effects(cases,cfg,freeze,ids_by_case):
    boot=freeze["bootstrap"]
    weights={i:h3_weights(d,cfg) for i,d in cases.items() if d is not None}
    common=[r for r in weights[0] if r in weights.get(4,{})]
    tasks={str(i):(i,weights[i],kinds) for i,kinds in ids_by_case.items() if i in weights}
    if 4 in weights and set(weights[0])!=set(weights[4]) and len(common)>=cfg["minimos"]["H3_regioes"]:
        for i in (0,4):
            tasks[f"{i}_comum"]=(i,{r:weights[i][r] for r in common},["H3"])
    result={}
    small={}
    for tag,(i,ws,kinds) in tasks.items():
        data=cases[i]
        point={k:v for kind in kinds for k,v in effect(data,cfg,ws,kind).items()}
        samples={k:[] for k in point}
        b=blocks(data,cfg)
        generator=rng({**cfg,"cenario":freeze["fluxo_cenario_compartilhado"]},boot["fluxo"])
        co_small=co_kw=co_rho_missing=0
        for _ in range(boot["B"]):
            replica=vectorize(data,sample_blocks(b,generator))
            values={k:v for kind in kinds for k,v in effect(replica,cfg,ws,kind).items()}
            for k,v in values.items():
                if v is not None:
                    samples[k].append(v)
            if int(np.sum(replica["regiao"]=="Centro-Oeste"))<5:
                co_small+=1
                co_kw+=values.get("H2_epsilon2") is not None
                co_rho_missing+=("H4_rho_Centro-Oeste" in values and values["H4_rho_Centro-Oeste"] is None)
        small[tag]={"n_CO_menor_5":co_small,"H2_validas_n_CO_menor_5":co_kw if "H2" in kinds else None,
                    "H4_CO_indefinidas_n_CO_menor_5":co_rho_missing if "H4" in kinds else None}
        result[tag]={k:effect_row(data,cfg,ws,k,v,samples[k],tag,boot) for k,v in point.items()}
        print(f"OK cenário {tag}: {boot['B']} réplicas e {len(point)} efeitos",flush=True)
    return result,weights,common,small


def classify_value(value,group,margins):
    if value is None:
        return None
    if group=="omnibus":
        a,b=margins["bandas_omnibus"]
        return "faixa baixa" if value<a else "faixa intermediária" if value<b else "faixa alta"
    zone=margins["zona_pp"] if group=="pp" else margins["zona_delta_rho"]
    return direction(value,zone)


def direction(value,zone):
    return None if value is None else ("positiva" if value>zone else "negativa" if value< -zone else "neutra")


def opposed(a,b):
    return {a,b}=={"positiva","negativa"}


def comparison(a,b,group,margins,municipal=None,uf_base=None,uf_case=None,uf_required=False):
    margin=margins[{"pp":"margem_pp","ordem":"margem_delta_rho","omnibus":"margem_omnibus"}[group]]
    ca,cb=classify_value(a,group,margins),classify_value(b,group,margins)
    delta=b-a if a is not None and b is not None else None
    reasons=[]
    if delta is not None:
        if ca!=cb:
            reasons.append("mudança de classe/faixa")
        if abs(delta)>margin:
            reasons.append("diferença acima da margem")
    if uf_required and (opposed(uf_base,uf_case) or opposed(municipal,uf_case)):
        reasons.append("inversão de orientação no apoio por UF")
    absent=delta is None or (uf_required and (uf_base is None or uf_case is None))
    status="sensível" if reasons else "indeterminada" if absent else "estável"
    return {"efeito_comparavel_base":a,"efeito_comparavel_cenario":b,"diferenca":delta,
            "classe_base":ca,"classe_cenario":cb,"margem":margin,"apoio_base":uf_base,
            "apoio_cenario":uf_case,"classificacao":status,
            "motivo":"; ".join(reasons) if reasons else ("efeito ou apoio por UF indisponível" if absent else "")}


def comparisons(result,weights,common,support,freeze):
    margins=freeze["margens"]
    by_hyp={h:[] for h in PRIMARY}
    for h,key in PRIMARY.items():
        if h=="H1":
            continue
        for identifier in (key,SECONDARY.get(h)):
            if identifier is None:
                continue
            group="omnibus" if identifier in ("H5_V","H2_epsilon2") else "pp" if identifier.startswith("H5_diff_") else "ordem"
            for i in freeze["aplicabilidade"][h]:
                s=str(i)
                a=result["0"][identifier]["efeito"]
                b=result.get(s,{}).get(identifier,{}).get("efeito")
                comparability="integral"
                if h=="H3" and set(weights.get(i,{}))!=set(weights[0]):
                    if f"{s}_comum" in result:
                        a=result["0_comum"][identifier]["efeito"]
                        b=result[f"{s}_comum"][identifier]["efeito"]
                        comparability="regiões comuns: "+"|".join(common)
                    else:
                        a=b=None
                        comparability="menos de duas regiões comuns"
                uf_key=MUNICIPAL.get(identifier)
                uf_a=support[0].get(uf_key,{}).get("efeito")
                uf_b=support.get(i,{}).get(uf_key,{}).get("efeito")
                zone=(margins["zona_H2_UF_log"] if h=="H2" else
                      margins["zona_pp"] if h=="H5" else margins["zona_delta_rho"])
                if h=="H3" and comparability.startswith("regiões comuns"):
                    # Apoio usa as UFs do mesmo conjunto de macrorregiões.
                    uf_a=support["0_comum"].get(uf_key,{}).get("efeito")
                    uf_b=support[f"{s}_comum"].get(uf_key,{}).get("efeito")
                row=comparison(a,b,group,margins,classify_value(b,group,margins),
                               direction(uf_a,zone),direction(uf_b,0 if h=="H2" and i==3 else zone),
                               uf_required=uf_key is not None)
                by_hyp[h].append({"hipotese":h,"id":identifier,"cenario":i,"comparacao":comparability,
                                  "efeito_integral_base":result["0"][identifier]["efeito"],
                                  "efeito_integral_cenario":result.get(s,{}).get(identifier,{}).get("efeito"),
                                  "apoio_uf_base_valor":uf_a,"apoio_uf_cenario_valor":uf_b,**row})
    summary=[]
    for h,rows in by_hyp.items():
        for ident in dict.fromkeys(r["id"] for r in rows):
            effects=[r for r in rows if r["id"]==ident]
            states=[r["classificacao"] for r in effects]
            summary.append({"hipotese":h,"id":ident,"classificacao":combine_status(states),
                            "obrigatorios":len(states),"estaveis":states.count("estável"),
                            "sensiveis":states.count("sensível"),"indeterminados":states.count("indeterminada")})
    hypothesis=[{"hipotese":h,"classificacao":combine_status([r["classificacao"] for r in rows]),
                 "cenarios_autorizados":"|".join(map(str,freeze["aplicabilidade"][h])),
                 "criterio":"efeito principal e contraste Sul quando aplicável" if h!="H1" else "momentos e Q–Q; sem rótulo de estabilidade"}
                for h,rows in by_hyp.items()]
    return by_hyp,summary,hypothesis


def combine_status(states):
    if "sensível" in states:
        return "sensível"
    if "indeterminada" in states:
        return "indeterminada"
    return "estável no conjunto avaliado" if states else "diagnóstica"


def export_scenarios(out, cases, extra):
    scenario_folder=out/"cenarios"
    scenario_folder.mkdir(exist_ok=True)
    for tag,data in cases.items():
        if data is None:
            continue
        csv_write(scenario_folder/f"{tag}.csv",[
            {"codigo_ibge":c,"uf":data["uf"][i],"regiao":data["regiao"][i],
             "pop2022":int(data["pop"][i]),"nivel_historico":data["nivel"][i],
             "mediana_hist_inc":extra["mediana_historica"][i],"excesso":data["excesso"][i],
             "escala_excesso":"adimensional" if tag==3 else "log",
             "erro_mediano_pre2024_log":extra["erro_sem_piso"][i] if tag==3 else None,
             "divisor_erro_tipico_log":extra["erro_tipico"][i] if tag==3 else None,
             "temp_hist":None if np.isnan(data["temp"][i]) else data["temp"][i],
             "observado_inc":extra["observado"][i],"limiar_recorde_inc":(
                 extra["segundo"][i] if tag==6 else extra["maximo"][i]),
             "recorde":int(data["recorde"][i])}
            for i,c in enumerate(data["codigo"])])


def cover(cases,cfg,weights,app):
    coverage=[]
    for case,data in cases.items():
        for region in cfg["regioes"]:
            for lev in ("todos","baixa","media","alta"):
                scope=(data["regiao"]==region if lev=="todos" else
                       (data["regiao"]==region)&(data["nivel"]==lev)) if data is not None else None
                coverage.append({"cenario":case,"regiao":region,"nivel":lev,
                  "n":int(scope.sum()) if scope is not None else 0,
                  "G":len(set(data["uf"][scope])) if scope is not None else 0,
                  "usa_H3":int(region in weights.get(case,{}) and lev in ("baixa","alta")) if "H3" in app[case] else "",
                  "peso_H3":weights.get(case,{}).get(region) if lev in ("baixa","alta") and "H3" in app[case] else None})
    return coverage


def support_and_leave(cases,cfg,app,common,weights):
    supports, uf_table, leave={},{},[]
    for i,case in cases.items():
        supports[i]={}
        if case is None:
            continue
        raw,uf_table[i],_,_=uf_support(case,cfg)
        supports[i]={row["id"]:row for row in raw if row["id"][0:2] in app[i]}
        for uf in sorted(set(case["uf"])):
            smaller=vectorize(case,case["uf"]!=uf)
            ws=h3_weights(smaller,cfg)
            for h in app[i]:
                effects=effect(smaller,cfg,ws,h)
                for key,value in effects.items():
                    leave.append({"cenario":i,"uf_retirada":uf,"id":key,"efeito":value,
                                  "regioes_H3":"|".join(ws) if h=="H3" else "",
                                  "motivo":"sem suporte ou variação" if value is None else ""})
    if len(common)>=cfg["minimos"]["H3_regioes"] and set(weights.get(4,{}))!=set(weights[0]):
        for i in (0,4):
            reduced=vectorize(cases[i],np.isin(cases[i]["regiao"],common))
            raw,*_=uf_support(reduced,cfg)
            supports[f"{i}_comum"]={row["id"]:row for row in raw if row["id"]=="H3_delta_V_ufs"}
    return supports,uf_table,leave


def matrix(result,by_hyp,freeze):
    tab=[]
    for h,key in PRIMARY.items():
        for i in freeze["ids"]:
            r=result.get(str(i),{}).get(key,{})
            base=r if i==0 else result["0"][key]
            selected=i==0 or i in freeze["aplicabilidade"][h]
            relevant=[x for x in by_hyp[h] if x["cenario"]==i]
            status=("base" if i==0 else "não aplicável" if not selected else
                    "diagnóstica" if h=="H1" else combine_status([x["classificacao"] for x in relevant]))
            main=next((x for x in relevant if x["id"]==key),{})
            kurt=result.get(str(i),{}).get("H1_curtose_excesso",{}).get("efeito") if h=="H1" else None
            tab.append({"hipotese":h,"cenario":i,"rotulo":NAMES[i],"id_efeito_primario":key,
                        "efeito_base":base["efeito"],"efeito_cenario":r.get("efeito"),"curtose_H1":kurt,
                        "n":r.get("n"),"G":r.get("G"),"G_min_componente":r.get("G_min_componente"),
                        "IC95_inf":r.get("ic95_inf"),"IC95_sup":r.get("ic95_sup"),"IC_status":r.get("status_ic"),
                        "rep_validas":r.get("rep_validas"),"comparacao":main.get("comparacao"),
                        "delta_para_classificar":main.get("diferenca"),"margem":main.get("margem"),
                        "classificacao":status,
                        "motivo":" | ".join(f"{x['id']}: {x['motivo']}" for x in relevant if x["motivo"])})
    return tab


def h1_figure(cases,out):
    from figuras import qq,save,text
    body=[text(20,25,"E6 · H1 diagnóstica, Q–Q por cenário",19)]
    for j,i in enumerate((0,1,2,3)):
        qq(body,cases[i]["excesso"],f"{i} · {NAMES[i]}",60+(j%2)*395,64+(j//2)*210,320,148)
    body.append(text(30,458,"Cenário 3 em escala adimensional. Demais cenários em log. Cada painel tem escala própria."))
    save(out/"h1_qq.svg",body,860,477)


def uf_tables_for_export(supports, summaries):
    """Rotula a escala na exportação. Mantém os valores e os campos de cálculo."""
    support_rows = []
    for scenario, effects in supports.items():
        for row in effects.values():
            exported = {"cenario": scenario, **row}
            if scenario == 3 and row["id"].startswith("H2_media_uf_"):
                exported["unidade"] = "adimensional"
            support_rows.append(exported)

    summary_rows = []
    for scenario, states in summaries.items():
        for row in states:
            exported = {"cenario": scenario}
            exported.update({
                ("excesso_medio" if key == "excesso_medio_log" else key): value
                for key, value in row.items()
            })
            exported["unidade_excesso"] = "adimensional" if scenario == 3 else "log"
            summary_rows.append(exported)
    return support_rows, summary_rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--saida",type=Path,default=HERE)
    out=parser.parse_args().saida.resolve()
    require(out.is_relative_to(HERE),"Saída fora de E6")
    out.mkdir(exist_ok=True,parents=True)
    for line in (HERE/"codigo_antes.sha256").read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(HERE/name)==digest,f"Código congelado divergente: {name}")
    freeze=json.loads((HERE/"congelamento.json").read_text())
    cfg=json.loads((E5/"congelamento.json").read_text())
    e5_manifest=json.loads((E5/"manifesto.json").read_text())
    before=snapshots()
    for name,digest in freeze["insumos"].items():
        require(sha(ROOT/name)==digest,f"Insumo alterado: {name}")
    require(cfg["bootstrap"]==freeze["bootstrap"] and cfg["semente"]==freeze["semente"]
            and cfg["revisao"]==freeze["revisao"] and cfg["e6_reservado"]["margens"]==freeze["margens"]
            and freeze["ids"]==[0,*cfg["e6_reservado"]["ids"]],"E6 não coincide com congelamento E5")
    import importlib.metadata
    versions=e5_manifest["dependencias"]
    require(platform.python_version()=="3.12.16" and all(importlib.metadata.version(n)==v for n,v in versions.items()),
            "Ambiente divergente")
    thread_names=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                  "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS")
    thread_env={k:os.environ.get(k) for k in thread_names}
    require(set(thread_env.values())=={"1"} and os.environ.get("PYTHONHASHSEED")=="221119","Threads/semente divergentes")

    cases,extra,indicators=data_cases(freeze,cfg)
    app={i:[h for h,indices in freeze["aplicabilidade"].items() if i==0 or i in indices] for i in cases}
    with threadpool_limits(limits=1):
        runtime=threadpool_info()
        require(all(lib["num_threads"]==1 for lib in runtime),"Limite interno divergente")
        result,weights,common,small=run_effects(cases,cfg,freeze,app)
        supports,uf_tables,leave=support_and_leave(cases,cfg,app,common,weights)
    preserved={r["id"]:r for r in read_csv(E5/"resultados.csv")}
    for name,row in result["0"].items():
        if name in preserved and row["efeito"] is not None:
            require(math.isclose(row["efeito"],float(preserved[name]["efeito"]),rel_tol=0,abs_tol=1e-12),
                    f"Cenário-base mudou: {name}")
            require(row["rep_validas"]==int(preserved[name]["rep_validas"]),
                    f"Réplicas da base divergiram: {name}")
    by_hyp,claims,conclusions=comparisons(result,weights,common,supports,freeze)
    support_rows, summary_rows = uf_tables_for_export(supports, uf_tables)
    tables={"matriz.csv":matrix(result,by_hyp,freeze),"comparacoes.csv":[r for rr in by_hyp.values() for r in rr],
            "conclusoes.csv":conclusions,"conclusoes_efeitos.csv":claims,
            "efeitos.csv":[r for case in result.values() for r in case.values()],
            "cobertura.csv":cover(cases,cfg,weights,app),"exclusao_uf.csv":leave,
            "apoio_uf.csv":support_rows,"resumo_ufs.csv":summary_rows}
    for name,rows in tables.items():
        csv_write(out/name,rows)
    export_scenarios(out, cases, extra)
    h1_figure(cases,out)
    indicators.update({"regioes_estratos_h3":{str(i):list(w) for i,w in weights.items()},
                       "regioes_comuns_0_4":common,"replicas_pequenas_CO":small})
    dump(out/"diagnostico.json",indicators)
    after=snapshots()
    changed=[k for k in before if before[k]!=after[k]]
    require(not changed,"Arquivo protegido mudou durante E6")
    files=[*tables,"h1_qq.svg","diagnostico.json"]
    files += [str(p.relative_to(out)) for p in sorted((out/"cenarios").iterdir())]
    dump(out/"manifesto.json",{"revisao":freeze["revisao"],"threads_configurados":thread_env,
         "runtime_reportado":runtime,"python":platform.python_version(),"dependencias":versions,
         "insumos":freeze["insumos"],"anual_git":freeze["anual_git"],
         "codigo_congelado_sha256":sha(HERE/"codigo_antes.sha256"),"parametros_sha256":sha(HERE/"congelamento.json"),
         "protegidos_antes":before,"protegidos_depois":after,"mudancas_externas":changed,
         "saidas_sha256":{name:sha(out/name) for name in files}})
    print(json.dumps(conclusions,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
