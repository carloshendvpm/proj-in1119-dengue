import itertools
import json
import tempfile
import unittest

import numpy as np
from scipy import stats

from e5 import HERE, analysis, csv, require
from estatistica import (blocks, confirmacao_uf, dominance, dunn, evaluate, h3_weights, h4_uf, holm, kw, permute_h5, rng,
                         sample_blocks, standardized_ranks, u_and_var, van_elteren)

CFG=json.loads((HERE/"congelamento.json").read_text())


def sintetico():
    """75 municípios, 15 por região, 15 UFs; excesso com médias e variâncias diferentes por grupo."""
    regions=np.repeat(CFG["regioes"],15)
    n=len(regions)
    return dict(codigo=np.array([f"{i:07}" for i in range(n)]),regiao=regions,
                uf=np.repeat([f"X{i:02}" for i in range(15)],5),
                nivel=np.tile(["baixa","alta","media"],25),pop=np.arange(n)+100000,
                excesso=np.sin(np.arange(n)/8)+np.arange(n)/20,recorde=np.tile([0,1,0],25),
                temp=np.r_[[np.nan]*7,30-np.arange(7,n)/10])  # UF X00 inteira e 2 municípios sem clima


def welch_livro(groups):
    """ANOVA de Welch pela fórmula de livro (Welch, 1951)."""
    k=len(groups)
    n=np.array([len(g) for g in groups]); m=np.array([np.mean(g) for g in groups])
    w=n/np.array([np.var(g,ddof=1) for g in groups])
    center=np.sum(w*m)/np.sum(w)
    a=np.sum(w*(m-center)**2)/(k-1)
    tmp=np.sum((1-w/np.sum(w))**2/(n-1))
    f=a/(1+2*(k-2)/(k**2-1)*tmp)
    return f,stats.f.sf(f,k-1,(k**2-1)/(3*tmp))


class E5Tests(unittest.TestCase):
    def test_h3_unilateral_welch_e_dunn_dos_niveis(self):
        data=sintetico()
        rows,_=evaluate(data,CFG,h3_weights(data,CFG),tests=True)
        x,lv,reg=data["excesso"],data["nivel"],data["regiao"]
        # H3 pré-registrada: baixa > alta, unilateral.
        mw=stats.mannwhitneyu(x[lv=="baixa"],x[lv=="alta"],alternative="greater",method="asymptotic",
                              use_continuity=False)
        self.assertAlmostEqual(rows["H3_delta_global"]["p_referencia"],mw.pvalue)
        for key,groups in (("H2_welch",[x[reg==r] for r in CFG["regioes"]]),
                           ("H3_welch",[x[lv==v] for v in ("baixa","media","alta")])):
            f,p=welch_livro(groups)
            self.assertAlmostEqual(rows[key]["estatistica"],f)
            self.assertAlmostEqual(rows[key]["p_referencia"],p)
            self.assertEqual(rows[key]["familia"],"")
        dunn_rows=[r for r in rows.values() if r["familia"]=="S3d"]
        self.assertEqual([r["id"] for r in dunn_rows],
                         ["H3_dunn_baixa__media","H3_dunn_baixa__alta","H3_dunn_media__alta"])

    def test_h4_temperatura_so_com_clima(self):
        data=sintetico()
        rows,_=evaluate(data,CFG,h3_weights(data,CFG),tests=True)
        ok=np.isfinite(data["temp"])
        rho,p=stats.spearmanr(data["temp"][ok],data["excesso"][ok])
        row=rows["H4_rho_temp"]
        self.assertAlmostEqual(row["efeito"],rho)
        self.assertAlmostEqual(row["p_referencia"],p)
        self.assertEqual((row["n"],row["G"],row["familia"]),(68,14,"P"))
        # Os 7 sem clima são do Centro-Oeste: sobram 8 de 15.
        self.assertEqual((rows["H4_rho_temp_Centro-Oeste"]["n"],rows["H4_rho_temp_Centro-Oeste"]["familia"]),
                         (8,"S4r_temp"))

    def test_confirmacao_por_medias_de_uf(self):
        # 15 UFs, 3 por região; regiões bem separadas no excesso; uma UF sem clima.
        regs=np.repeat(CFG["regioes"],3)
        excess=np.repeat([0.,1.,2.,3.,4.],3)+np.tile([0,.1,.2],5)
        pop=np.arange(15.)[::-1]
        temp=np.r_[np.nan,np.arange(14.)]
        cities=[dict(uf=f"U{i:02}",regiao=r,excesso_medio_log=e,populacao_media=q,temperatura_media=t)
                for i,(r,e,q,t) in enumerate(zip(regs,excess,pop,temp))]
        out={r["id"]:r for r in confirmacao_uf(cities,CFG["regioes"],2000,rng(CFG,3))}
        h,p=stats.kruskal(*[excess[regs==r] for r in CFG["regioes"]])
        kw_row=out["H2_kw_medias_uf"]
        self.assertAlmostEqual(kw_row["estatistica"],h)
        self.assertAlmostEqual(kw_row["p_referencia"],p)
        self.assertAlmostEqual(kw_row["efeito"],h/14)
        self.assertLess(kw_row["p_permutacao"],0.01)
        self.assertEqual(kw_row["p_permutacao"],confirmacao_uf(cities,CFG["regioes"],2000,rng(CFG,3))[0]["p_permutacao"])
        rho,p=stats.spearmanr(temp[1:],excess[1:])
        self.assertAlmostEqual(out["H4_rho_temp_medias_uf"]["efeito"],rho)
        self.assertAlmostEqual(out["H4_rho_temp_medias_uf"]["p_referencia"],p)
        self.assertEqual(out["H4_rho_temp_medias_uf"]["G"],14)
        rho,p=stats.spearmanr(pop,excess)
        self.assertAlmostEqual(out["H4_rho_medias_uf"]["p_referencia"],p)

    def test_dunn_empates_e_kw_referencia(self):
        groups=[np.array(v) for v in ([1,1,2],[2,3,3],[4,4,4])]
        ranks=np.array([1.5,1.5,3.5,3.5,5.5,5.5,8.,8.,8.])
        expected=(ranks[:3].mean()-ranks[3:6].mean())/np.sqrt(np.var(ranks,ddof=1)*(2/3))
        self.assertAlmostEqual(dunn(groups)[0],expected)
        self.assertAlmostEqual(kw(groups),stats.kruskal(*groups).statistic)

    def test_ve_empates_e_direcao(self):
        x=np.array([0,0,2,3,3])
        values=[]
        for ix in itertools.combinations(range(5),2):
            m=np.isin(np.arange(5),ix)
            values.append(u_and_var(x[m],x[~m])[0])
        u,p,var=u_and_var(x[:2],x[2:])
        self.assertAlmostEqual(np.var(values),var)
        self.assertEqual((u,p),(0,6))
        self.assertAlmostEqual(van_elteren([(x[2:],x[:2])],[1/6])[0],1)
        self.assertEqual(dominance(np.array([2]),np.array([2])),0)

    def test_holm_none_e_um(self):
        self.assertEqual(holm([None,1.0,0.01,0.03]),[None,1.0,0.04,0.09])

    def test_maj1_empates_e_constantes(self):
        a=standardized_ranks([1,1,3,4,5])
        self.assertEqual(a[0],a[1])
        self.assertAlmostEqual(a.std(ddof=0),1)
        self.assertIsNone(standardized_ranks([4]*5))
        sizes=(5,7,10,5)
        uf=np.repeat(["A","B","C","D"],sizes)
        x=np.r_[np.arange(5),np.arange(7),np.arange(10),np.ones(5)]
        y=np.r_[np.arange(5),-np.arange(7),np.arange(10),np.arange(5)]
        result,n,g,rows=h4_uf(dict(uf=uf,regiao=np.repeat("Sul",len(uf)),pop=x,excesso=y),CFG)
        self.assertEqual((n,g),(22,3))
        self.assertAlmostEqual(result,(5-7+10)/22)
        self.assertIn("sem variância",rows[-1]["motivo"])
        self.assertAlmostEqual(rows[2]["peso_intra_uf"],10/22)

    def test_rng_bootstrap_e_permutacao_condicional(self):
        group=[[np.array([0,1]),np.array([2])],[np.array([3,4])]]
        first=rng(CFG,1); second=rng(CFG,1)
        for _ in range(12):
            a,b=sample_blocks(group,first),sample_blocks(group,second)
            np.testing.assert_array_equal(a,b)
            self.assertEqual((sum(a==0),sum(a==1),sum(a==3),sum(a==4)),(sum(a==1),sum(a==0),1,1))
        region=np.repeat(np.arange(5),3)
        y=np.array([0,0,1,0,1,1,0,0,0,0,0,1,1,1,1])
        a=permute_h5(region,y,81,rng(CFG,2))
        self.assertEqual(a,permute_h5(region,y,81,rng(CFG,2)))
        self.assertEqual((a["margens_regionais"],a["recordes_fixos"]),([3]*5,int(y.sum())))
        self.assertGreater(a["p"],0)

    def test_pipeline_sintetico_ponta_a_ponta(self):
        cfg={**CFG,"bootstrap":{**CFG["bootstrap"],"B":9},"permutacao_H5":{**CFG["permutacao_H5"],"B":19},
             "permutacao_H2_uf":{**CFG["permutacao_H2_uf"],"B":19}}
        data=sintetico()  # com municípios sem clima: o bootstrap e as exclusões não podem quebrar
        with tempfile.TemporaryDirectory(dir=HERE,prefix=".teste-") as folder:
            from pathlib import Path
            out=Path(folder)
            rows,paths=analysis(data,cfg,out)
            self.assertEqual(len(paths),10)
            self.assertEqual({r["familia"] for r in rows.values() if r["familia"]},set(cfg["holm"]))
            self.assertEqual(rows["H1_W"]["p_holm"],None)
            self.assertEqual(rows["H2_epsilon2"]["B"],9)
            self.assertTrue(rows["H2_epsilon2"]["G_menor_10"])
            with (out/"exclusao_uf.csv").open() as file:
                self.assertEqual(len({r["uf_retirada"] for r in csv.DictReader(file)}),15)
            with (out/"decisoes.csv").open(encoding="utf-8") as file:
                decisions=list(csv.DictReader(file))
            self.assertEqual({d["hipotese"] for d in decisions},{"H1","H2","H3","H4","H5"})
            self.assertIn("H2_kw_medias_uf",{d["id"] for d in decisions})
            for d in decisions:  # decisão a 5% com o p da linha (Holm, permutação ou bruto, conforme o teste)
                self.assertEqual(d["decisao"],"rejeita H0" if float(d["p"])<0.05 else "não rejeita H0")
            p_kw=next(d for d in decisions if d["id"]=="H2_kw_medias_uf")
            self.assertEqual(p_kw["p_tipo"],"permutação")


if __name__=="__main__":
    unittest.main(verbosity=2)
