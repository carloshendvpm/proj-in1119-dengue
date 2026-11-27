import csv
import json
import math
import unittest

import numpy as np

from scipy import stats

from e6 import (E5, HERE, classify_value, combine_status, comparison, direction, effect, errors_from_e3,
                history_thresholds, interval, support_masks, tercile_groups)
CFG=json.loads((E5/"congelamento.json").read_text())
F=json.loads((HERE/"congelamento.json").read_text())


class E6Tests(unittest.TestCase):
    def test_lacuna_da_fonte_no_historico_e_no_erro(self):
        # Município x sem 2021 (lacuna da fonte): erro típico com 4 anos, limiares com os anos observados.
        row=lambda c,y,v: dict(codigo_ibge=c,modelo="ridge",ano_alvo=y,abs_erro_log=v)
        years=F["anos_erro"]
        rows=[row("x",y,v) for y,v in zip([2019,2020,2022,2023],[.2,.4,.6,.8])]+[row("y",y,.3) for y in years]
        raw,_=errors_from_e3(["x","y"],rows,years,.1,gaps={("x",2021)})
        self.assertAlmostEqual(raw[0],.5)
        with self.assertRaisesRegex(ValueError,"Falta erro"):
            errors_from_e3(["x","y"],rows,years,.1)
        annual=[dict(codigo_ibge="x",ano_epi=y,ano_completo="True",lacuna_fonte="False",incidencia_anual=v)
                for y,v in ((2010,5),(2012,9),(2013,7))]
        annual.append(dict(codigo_ibge="x",ano_epi=2011,ano_completo="False",lacuna_fonte="True",incidencia_anual=""))
        peak,second,middle=history_thresholds(["x"],annual,[2010,2013])
        self.assertEqual((peak[0],second[0],middle[0]),(9,7,7))

    def test_h4_temperatura_so_com_clima(self):
        n=12
        data={"excesso":np.linspace(0,2,n)**2,"pop":np.arange(n)+1e5,"recorde":np.zeros(n,int),
              "regiao":np.repeat(["Centro-Oeste","Sul"],6),"nivel":np.repeat("alta",n),
              "uf":np.repeat(["A","B","C","D"],3),"temp":np.r_[np.nan,np.nan,np.nan,np.cos(np.arange(9.))]}
        ok=np.isfinite(data["temp"])
        rho=stats.spearmanr(data["temp"][ok],data["excesso"][ok]).statistic
        self.assertAlmostEqual(effect(data,CFG,{},"H4")["H4_rho_temp"],rho)
        mask,parts=support_masks(data,CFG,{},"H4_rho_temp")
        self.assertEqual((int(mask.sum()),len(set(data["uf"][mask]))),(9,3))  # UF A inteira sem clima
        self.assertEqual(len(parts),1)

    def test_ridge_fora_do_treino_e_piso(self):
        row=lambda m,y,v: dict(codigo_ibge="x",modelo=m,ano_alvo=y,abs_erro_log=v)
        years=F["anos_erro"]
        rows=[row("ridge",y,v) for y,v in zip(years,[.001,.02,.03,.8,1.2])]
        rows.append(row("mediana",2019,100))
        raw,sc=errors_from_e3(["x"],rows,years,.1)
        self.assertEqual((raw[0],sc[0]),(.03,.1))
        with self.assertRaisesRegex(ValueError,"Falta erro"):
            errors_from_e3(["x"],rows[1:],years,.1)

    def test_recorde_estrito_com_empates(self):
        rows=[dict(codigo_ibge="x",ano_epi=y,ano_completo="True",incidencia_anual=v)
              for y,v in zip(range(2010,2014),[5,8,8,7])]
        peak,second,_=history_thresholds(["x"],rows,[2010,2013])
        self.assertEqual((peak[0],second[0]),(8,8))
        self.assertFalse(8>second[0])
        self.assertTrue(9>second[0])

    def test_tercis_com_empates(self):
        cuts,g=tercile_groups([0,5,5,7,8,10],[1/3,2/3])
        self.assertEqual(g[1],g[2])
        self.assertTrue(cuts[0]<cuts[1])
        self.assertIsNone(tercile_groups([1,1,1],[1/3,2/3])[1])

    def test_G_por_estrato_lado_e_limite_bootstrap(self):
        x={"regiao":np.array(["Norte","Norte","Sul","Sul","Sul","Sul"]),
           "uf":np.array(["A","B","C","D","E","F"]),
           "nivel":np.array(["baixa","alta","baixa","baixa","alta","alta"])}
        mask,parts=support_masks(x,CFG,{"Norte":.5,"Sul":.5},"H3_delta_V")
        self.assertEqual((int(mask.sum()),min(len(set(x["uf"][p])) for p in parts)),(6,1))
        boot=F["bootstrap"]
        self.assertIsNone(interval([.2]*4749,6,.2,boot)[0])
        self.assertEqual(interval([.2]*4750,6,.2,boot)[:2],(.2,.2))
        self.assertIsNone(interval([.2]*4999,2,.2,boot)[0])

    def test_classificacao_e_direcao_adimensional(self):
        m=F["margens"]
        self.assertEqual(classify_value(.05,"ordem",m),"neutra")
        self.assertEqual(classify_value(.05,"omnibus",m),"faixa intermediária")
        self.assertEqual(direction(-.01,0),"negativa")
        self.assertEqual(direction(-.01,.10),"neutra")
        self.assertEqual(comparison(.2,.21,"ordem",m,"positiva","positiva","negativa",True)["classificacao"],"sensível")
        self.assertEqual(comparison(.2,None,"ordem",m)["classificacao"],"indeterminada")
        self.assertEqual(comparison(.2,.21,"ordem",m,"positiva","positiva",None,True)["classificacao"],"indeterminada")
        self.assertEqual(combine_status(["sensível","indeterminada"]),"sensível")


if __name__=="__main__":
    unittest.main(verbosity=2)
