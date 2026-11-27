"""Estatísticas do protocolo E5; recebe vetores já validados."""
from collections import Counter
from itertools import combinations
from math import erf, erfc, sqrt

import numpy as np
from scipy import stats

LEVELS = ("baixa", "media", "alta")


def rng(config, stream):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([config["semente"], config["cenario"], stream])))


def holm(values):
    if any(p is not None and (not np.isfinite(p) or not 0 <= p <= 1) for p in values):
        raise ValueError("p inválido")
    order = sorted(range(len(values)), key=lambda i: (values[i] is None, values[i] if values[i] is not None else 1))
    adjusted = [None] * len(values)
    running = 0.0
    for j, i in enumerate(order):
        if values[i] is not None:
            running = max(running, min(1, (len(values) - j) * values[i]))
            adjusted[i] = running
    return adjusted


def rank_groups(groups):
    sizes = np.array([len(g) for g in groups])
    vector = np.concatenate(groups)
    ranks = stats.rankdata(vector, method="average")
    _, counts = np.unique(vector, return_counts=True)
    tie = float(np.sum(counts.astype(float)**3 - counts))
    avg = np.add.reduceat(ranks, np.r_[0, sizes.cumsum()[:-1]]) / sizes
    return len(vector), sizes, avg, tie


def kw(groups):
    if any(len(g) == 0 for g in groups):
        return None
    n, sizes, avg, tie = rank_groups(groups)
    corrected = 1 - tie / (n**3 - n)
    return max(0., float(12 * np.sum(sizes * (avg - (n+1)/2)**2) / (n*(n+1)) / corrected)) if corrected > 0 else None


def dunn(groups):
    n, sizes, avg, tie = rank_groups(groups)
    variance = (n*(n+1) - tie/(n-1)) / 12
    return [((avg[i]-avg[j])/sqrt(variance*(1/sizes[i]+1/sizes[j])) if variance > 0 else None)
            for i, j in combinations(range(len(groups)), 2)]


def u_and_var(a, b):
    n, sizes, avg, tie = rank_groups((a, b))
    u = avg[0]*sizes[0] - sizes[0]*(sizes[0]+1)/2
    pairs = len(a)*len(b)
    return u, pairs, max(0., pairs/12 * (n+1-tie/(n*(n-1))))


def dominance(a, b):
    if not len(a) or not len(b):
        return None
    x, y = np.unique(np.sort(b), return_counts=True)
    cumulative = np.r_[0, np.cumsum(y)]
    lo = np.searchsorted(x, a, side="left")
    hi = np.searchsorted(x, a, side="right")
    return float((np.sum(cumulative[lo]) + np.sum(cumulative[hi])) / (len(a)*len(b)) - 1)


def van_elteren(groups, weights):
    if not groups or any(not len(a) or not len(b) for a, b in groups):
        return None, None
    terms = [u_and_var(a,b) for a,b in groups]
    numerator = sum(w*(u-pairs/2) for w, (u,pairs,_) in zip(weights,terms))
    denominator = sum(w*pairs for w, (_,pairs,_) in zip(weights,terms))
    variance = sum(w*w*v for w, (_,_,v) in zip(weights,terms))
    return float(2*numerator/denominator), float(numerator/sqrt(variance)) if variance > 0 else None


def pearson(a,b):
    x = a - np.mean(a)
    y = b - np.mean(b)
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.clip(np.dot(x,y)/scale, -1, 1)) if scale > 0 else None


def spearman(x,y):
    return pearson(stats.rankdata(x), stats.rankdata(y)) if len(x) >= 3 else None


def spearman_p(r,n):
    if r is None:
        return None
    return float(2*stats.t.sf(abs(r)*sqrt((n-2)/(1-r*r)), n-2)) if abs(r)<1 else 0.


def standardized_ranks(x):
    ranks = stats.rankdata(x, method="average")
    sd = ranks.std(ddof=0)
    return (ranks-ranks.mean())/sd if sd > 0 else None


def h4_uf(data, cfg):
    x,y,ufs = data["pop"],data["excesso"],data["uf"]
    packed, details = [], []
    for uf in sorted(set(ufs)):
        mask = ufs == uf
        xx, yy = x[mask], y[mask]
        rx, ry = standardized_ranks(xx), standardized_ranks(yy)
        reasons = []
        if len(xx) < cfg["minimos"]["H4_uf"]:
            reasons.append("n abaixo do mínimo")
        if rx is None:
            reasons.append("população sem variância")
        if ry is None:
            reasons.append("excesso sem variância")
        if not reasons:
            packed.append((rx,ry))
        details.append({"uf":uf,"regiao":data["regiao"][mask][0],"n":len(xx),"elegivel":not reasons,
                        "motivo":"; ".join(reasons),"empates_pop":len(xx)-len(set(xx)),
                        "empates_excesso":len(yy)-len(set(yy)),
                        "rho_uf":pearson(rx,ry) if not reasons else None})
    n = sum(len(a) for a,_ in packed)
    for row in details:
        row["peso_intra_uf"] = row["n"]/n if row["elegivel"] and n else None
    effect = pearson(np.concatenate([a for a,_ in packed]),np.concatenate([b for _,b in packed])) if len(packed)>=cfg["minimos"]["H4_ufs"] else None
    return effect,n,len(packed),details


def chi_table(counts, yes):
    counts, yes = np.asarray(counts), np.asarray(yes)
    table = np.column_stack([counts-yes,yes])
    if not np.all(table.sum(axis=0)>0) or np.any(counts==0):
        return None,None
    expected = np.outer(counts, table.sum(axis=0))/counts.sum()
    return float(np.sum((table-expected)**2/expected)),expected


def permute_h5(region_index, outcome, draws, generator):
    counts = np.bincount(region_index)
    observed = np.bincount(region_index, weights=outcome)
    statistic, expected = chi_table(counts, observed)
    if statistic is None:
        return None
    extreme = 0
    for _ in range(draws):
        yes = np.bincount(region_index, weights=generator.permutation(outcome), minlength=len(counts))
        if not (yes.sum()==outcome.sum() and np.all(yes<=counts)):
            raise AssertionError("Margem permutada inválida")
        table = np.column_stack([counts-yes,yes])
        extreme += np.sum((table-expected)**2/expected) >= statistic-1e-12
    return {"p":(1+int(extreme))/(draws+1),"extremos":int(extreme),"B":draws,
            "margens_regionais":counts.tolist(),"recordes_fixos":int(outcome.sum())}


def moments(x):
    n = len(x)
    c = x-np.mean(x)
    m2 = np.mean(c*c)
    if m2 == 0 or n < 4:
        return None,None
    skew = sqrt(n*(n-1))/(n-2)*np.mean(c**3)/m2**1.5
    kurt = (n-1)/((n-2)*(n-3))*((n+1)*(np.mean(c**4)/m2**2-3)+6)
    return float(skew),float(kurt)


def vectorize(data, index):
    return {k:v[index] for k,v in data.items()}


def blocks(data, conf):
    grouped = []
    for region in conf["regioes"]:
        mask = data["regiao"]==region
        grouped.append([np.flatnonzero(mask & (data["uf"]==uf)) for uf in sorted(set(data["uf"][mask]))])
    return grouped


def sample_blocks(grouped, generator):
    return np.concatenate([group[i] for group in grouped if group
                           for i in generator.integers(0,len(group),size=len(group))])


def eligible_h3(data, cfg, group="regiao"):
    key = "H3_lado_regiao" if group=="regiao" else "H3_lado_uf"
    return {g: (int(np.sum((data[group]==g)&(data["nivel"]=="baixa"))),
                int(np.sum((data[group]==g)&(data["nivel"]=="alta"))))
            for g in sorted(set(data[group])) if np.any(data[group]==g)}


def h3_weights(data, conf):
    return {r:1/(a+b+1) for r,(a,b) in eligible_h3(data,conf).items()
            if min(a,b)>=conf["minimos"]["H3_lado_regiao"]}


def evaluate(data, conf, weights, tests=False):
    """Efeitos por município. No bootstrap, os pesos e estratos de H3 vêm da base."""
    x,p,y = data["excesso"],data["pop"],data["recorde"]
    reg,levels = data["regiao"],data["nivel"]
    order = conf["regioes"]
    all_mask = np.ones(len(x),dtype=bool)
    masks = [reg==r for r in order]
    lows,highs = levels=="baixa",levels=="alta"
    output = {}
    h3_min = conf["minimos"]["H3_lado_regiao"]

    def put(id, effect, select=all_mask, parts=(), stat=None, raw=None, fam="", reason="", units=""):
        if effect is not None:
            effect=float(effect)
        if not tests:
            output[id]=effect
            return
        ufs = data["uf"]
        g = len(set(ufs[select]))
        g_min = min([len(set(ufs[m])) for m in parts],default=g)
        output[id] = dict(id=id,efeito=effect,estatistica=stat,p_referencia=raw,familia=fam,
                          n=int(select.sum()),G=g,G_min_componente=g_min,
                          G_menor_10=int(g<10 or g_min<10),unidade=units,
                          motivo=reason or ("efeito indefinido" if effect is None else ""))

    asym,kurt = moments(x)
    sw = stats.shapiro(x) if tests and len(x) >= 3 and np.ptp(x)>0 else None
    put("H1_W",float(sw.statistic) if sw else None,stat=float(sw.statistic) if sw else None,
        raw=float(sw.pvalue) if sw else None)
    put("H1_assimetria",asym)
    put("H1_curtose_excesso",kurt)
    put("H1_mediana",np.median(x),units="log")
    put("H1_diq",np.diff(np.quantile(x,[.25,.75]))[0],units="log")

    region_groups = [x[m] for m in masks]
    H = kw(region_groups)
    if tests and min(map(len,region_groups))<conf["minimos"]["H2"]:
        H = None
    put("H2_epsilon2",H/(len(x)-1) if H is not None else None,parts=masks,stat=H,
        raw=float(stats.chi2.sf(H,len(order)-1)) if tests and H is not None else None,fam="P")
    dunn_z = dunn(region_groups) if tests and H is not None else [None]*10
    for k,(i,j) in enumerate(combinations(range(len(order)),2)):
        a,b = region_groups[i],region_groups[j]
        suffix=f"{order[i]}__{order[j]}"
        z=dunn_z[k]
        put("H2_delta_"+suffix,dominance(a,b),masks[i]|masks[j],(masks[i],masks[j]),
            float(z) if z is not None else None,erfc(abs(z)/sqrt(2)) if z is not None else None,"S2")
        put("H2_diff_mediana_"+suffix,np.median(a)-np.median(b) if len(a)*len(b) else None,
            masks[i]|masks[j],(masks[i],masks[j]),units="log")
    south = reg=="Sul"
    put("H2_delta_Sul__demais",dominance(x[south],x[~south]),parts=(south,~south))
    if tests:  # Welch: concordância paramétrica da proposta, já que H1 não rejeitou a normalidade
        welch=stats.f_oneway(*region_groups,equal_var=False)
        put("H2_welch",None,parts=masks,stat=float(welch.statistic),raw=float(welch.pvalue),
            reason="concordância paramétrica; sem tamanho de efeito")

    strata = tuple(weights)
    selected=np.isin(reg,strata)&(lows|highs)
    h3_groups=[(x[(reg==r)&lows],x[(reg==r)&highs]) for r in strata]
    delta,z = van_elteren(h3_groups,list(weights.values())) if len(strata)>=conf["minimos"]["H3_regioes"] else (None,None)
    put("H3_delta_V",delta,selected,(selected&lows,selected&highs),z,
        erfc(abs(z)/sqrt(2)) if tests and z is not None else None,"P",
        "regiões elegíveis abaixo do mínimo" if len(strata)<conf["minimos"]["H3_regioes"] else "")
    a,b=x[lows],x[highs]
    # Pré-registrado como unilateral: excesso maior onde a transmissão histórica era baixa.
    mw=stats.mannwhitneyu(a,b,alternative="greater",method="asymptotic",use_continuity=False) if tests and len(a)*len(b) and np.ptp(np.r_[a,b])>0 else None
    put("H3_delta_global",dominance(a,b),lows|highs,(lows,highs),
        float(mw.statistic) if mw else None,float(mw.pvalue) if mw else None,"S3m")
    put("H3_Hodges_Lehmann",np.median(a[:,None]-b) if len(a)*len(b) else None,lows|highs,(lows,highs),units="log")
    lg=[levels==l for l in LEVELS]
    ht=kw([x[g] for g in lg])
    put("H3_epsilon2_tres_niveis",ht/(len(x)-1) if ht is not None else None,parts=lg,stat=ht,
        raw=float(stats.chi2.sf(ht,2)) if tests and ht is not None else None,fam="S3m")
    level_groups=[x[g] for g in lg]
    dunn_levels=dunn(level_groups) if tests and ht is not None else [None]*3
    for k,(i,j) in enumerate(combinations(range(len(LEVELS)),2)):
        z=dunn_levels[k]
        put(f"H3_dunn_{LEVELS[i]}__{LEVELS[j]}",dominance(level_groups[i],level_groups[j]),lg[i]|lg[j],(lg[i],lg[j]),
            float(z) if z is not None else None,erfc(abs(z)/sqrt(2)) if z is not None else None,"S3d")
    if tests:
        welch=stats.f_oneway(*level_groups,equal_var=False)
        put("H3_welch",None,parts=lg,stat=float(welch.statistic),raw=float(welch.pvalue),
            reason="concordância paramétrica; sem tamanho de efeito")
    for r,group in zip(order,masks):
        lo,hi=group&lows,group&highs
        a,b=x[lo],x[hi]
        valid=r in weights and min(len(a),len(b))>0
        mw=stats.mannwhitneyu(a,b,alternative="two-sided",method="asymptotic",use_continuity=False) if tests and valid and np.ptp(np.r_[a,b])>0 else None
        put(f"H3_delta_{r}",dominance(a,b) if valid else None,lo|hi,(group,lo,hi),
            float(mw.statistic) if mw else None,float(mw.pvalue) if mw else None,"S3r",
            f"mínimo de {h3_min} por lado não atendido na base" if not valid else "")

    rho=spearman(p,x)
    put("H4_rho",rho,stat=rho,raw=spearman_p(rho,len(x)) if tests else None,fam="P")
    for r,group in zip(order,masks):
        n=int(group.sum())
        rho=spearman(p[group],x[group]) if (not tests or n>=conf["minimos"]["H4_regiao"]) else None
        put(f"H4_rho_{r}",rho,group,stat=rho,raw=spearman_p(rho,n) if tests else None,fam="S4r",
            reason="n regional insuficiente" if tests and n<conf["minimos"]["H4_regiao"] else "")

    temp=data.get("temp")
    if temp is not None:  # H4, clima: só municípios com temperatura 2010–2022 suficiente
        ok=np.isfinite(temp)
        rho=spearman(temp[ok],x[ok])
        put("H4_rho_temp",rho,ok,stat=rho,raw=spearman_p(rho,int(ok.sum())) if tests else None,fam="P")
        for r,group in zip(order,masks):
            g=group&ok
            n=int(g.sum())
            rho=spearman(temp[g],x[g]) if (not tests or n>=conf["minimos"]["H4_regiao"]) else None
            put(f"H4_rho_temp_{r}",rho,g,stat=rho,raw=spearman_p(rho,n) if tests else None,fam="S4r_temp",
                reason="n regional insuficiente" if tests and n<conf["minimos"]["H4_regiao"] else "")

    counts=np.array([m.sum() for m in masks])
    yes=np.array([y[m].sum() for m in masks])
    chi,expected=chi_table(counts,yes)
    eligible=chi is not None and (not tests or min(counts)>=conf["minimos"]["H5"])
    pchi=float(stats.chi2.sf(chi,len(order)-1)) if tests and eligible else None
    put("H5_V",sqrt(chi/len(y)) if eligible else None,parts=masks,stat=chi,raw=pchi,fam="P",
        reason="margem vazia ou região insuficiente" if not eligible else "")
    for r,m,n,k in zip(order,masks,counts,yes):
        put("H5_prop_"+r,k/n if n else None,m,units="proporção")
    for i,j in combinations(range(len(order)),2):
        a,b=masks[i],masks[j]
        put(f"H5_diff_pp_{order[i]}__{order[j]}",100*(y[a].mean()-y[b].mean()) if counts[i]*counts[j] else None,
            a|b,(a,b),units="pp")
    put("H5_diff_pp_Sul__demais",100*(y[south].mean()-y[~south].mean()) if south.any() and (~south).any() else None,
        parts=(south,~south),units="pp")
    return output,expected


def confirmacao_uf(cities, regions, draws, generator):
    """Confirmação com médias por UF (proposta, 7.1): KW de H2 com p assintótico e por permutação
    das regiões entre UFs, e Spearman de H4 (população e temperatura; UF sem clima fica de fora)."""
    x=np.array([c["excesso_medio_log"] for c in cities])
    reg=np.array([c["regiao"] for c in cities])
    H=kw([x[reg==r] for r in regions])
    extreme=0
    for _ in range(draws):
        shuffled=generator.permutation(reg)
        extreme+=kw([x[shuffled==r] for r in regions])>=H-1e-12
    rows=[dict(id="H2_kw_medias_uf",efeito=H/(len(x)-1),estatistica=H,p_referencia=float(stats.chi2.sf(H,len(regions)-1)),
               p_permutacao=(1+int(extreme))/(draws+1),B=draws,G=len(x),unidade="ε²")]
    for key,identifier in (("populacao_media","H4_rho_medias_uf"),("temperatura_media","H4_rho_temp_medias_uf")):
        v=np.array([np.nan if c.get(key) is None else c[key] for c in cities],dtype=float)
        ok=np.isfinite(v)
        rho=spearman(v[ok],x[ok])
        rows.append(dict(id=identifier,efeito=rho,estatistica=rho,p_referencia=spearman_p(rho,int(ok.sum())),
                         p_permutacao=None,B=0,G=int(ok.sum()),unidade="ρ"))
    return rows
