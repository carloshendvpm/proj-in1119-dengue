import itertools
import json
import tempfile
import unittest

import numpy as np
from scipy import stats

from e5 import HERE, analysis, csv, require
from estatistica import (blocks, dominance, dunn, h4_uf, holm, kw, permute_h5, rng, sample_blocks,
                         standardized_ranks, u_and_var, van_elteren)

CFG=json.loads((HERE/"congelamento.json").read_text())


class E5Tests(unittest.TestCase):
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
        cfg={**CFG,"bootstrap":{**CFG["bootstrap"],"B":9},"permutacao_H5":{**CFG["permutacao_H5"],"B":19}}
        regions=np.repeat(cfg["regioes"],15)
        n=len(regions)
        data=dict(codigo=np.array([f"{i:07}" for i in range(n)]),regiao=regions,
                  uf=np.repeat([f"X{i:02}" for i in range(15)],5),
                  nivel=np.tile(["baixa","alta","media"],25),pop=np.arange(n)+100000,
                  excesso=np.sin(np.arange(n)/8)+np.arange(n)/20,recorde=np.tile([0,1,0],25))
        with tempfile.TemporaryDirectory(dir=HERE,prefix=".teste-") as folder:
            from pathlib import Path
            out=Path(folder)
            rows,paths=analysis(data,cfg,out)
            self.assertEqual(len(paths),9)
            self.assertEqual({r["familia"] for r in rows.values() if r["familia"]},set(cfg["holm"]))
            self.assertEqual(rows["H1_W"]["p_holm"],None)
            self.assertEqual(rows["H2_epsilon2"]["B"],9)
            self.assertTrue(rows["H2_epsilon2"]["G_menor_10"])
            with (out/"exclusao_uf.csv").open() as file:
                self.assertEqual(len({r["uf_retirada"] for r in csv.DictReader(file)}),15)


if __name__=="__main__":
    unittest.main(verbosity=2)
