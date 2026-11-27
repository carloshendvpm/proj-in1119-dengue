"""Testa casos limítrofes pelos mesmos caminhos usados na execução real."""
import csv
import io
import math
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from e4 import FIELDS, assemble, checks_after_join, fit_approved, forecast_2024, strict_record
import e3  # caminho inserido por e4


class TestE4(unittest.TestCase):
    def test_recorde_estrito(self):
        self.assertEqual(strict_record(100, 100), 0)
        self.assertEqual(strict_record(100, 100.0000001), 0)
        self.assertEqual(strict_record(100.0000001, 100), 1)

    def test_truncamento_e_razao_deslocada(self):
        code = "9000001"
        predictions = {"ridge": [-3], "mediana": [math.log1p(100)], "gradient_boosting": [5]}
        bundle = {"mediana_bruta": [100], "maximo_bruto": [300], "rotulos": [0] * 11}
        row, = assemble([code], [["Norte", "AM"]], {code: (100000, 300, 300.0)},
                        bundle, predictions, "config", "exec")
        self.assertEqual(list(row), FIELDS)
        self.assertEqual((row["previsto_log_bruto_ridge"], row["previsto_log_ridge"],
                          row["previsto_inc_ridge"], row["truncado_ridge"]), (-3, 0, 0, 1))
        self.assertEqual(row["excesso_log_ridge"], math.log1p(300))
        self.assertAlmostEqual(row["razao_1mais_inc_mediana"], 301 / 101)
        self.assertEqual(row["recorde_2024"], 0)

    def test_chave_ausente_ou_repetida_rejeitada(self):
        for codes, observed in ((["a"], {}), (["a", "a"], {"a": ()}), (["a"], {"a": (), "b": ()})):
            with self.assertRaisesRegex(ValueError, "Chave observada"):
                assemble(codes, [], observed, {}, {}, "config", "exec")

    def test_painel_real_coincide_com_a_parte_1(self):
        """Histórico de 2024 com a lacuna do ES: 13 anos observados, como no notebook da Parte 1."""
        codes, geo, history, _, _ = e3.load_panel()
        with threadpool_limits(limits=1):
            bundle, _ = forecast_2024(history, geo)
        self.assertEqual(len(bundle["rotulos"]), 319 * 11 - 9)
        raw = e3.git("show", f"{e3.REV}:dados/processed/municipios_caracteristicas.csv").decode("utf-8")
        parte1 = {r["codigo_ibge"]: r for r in csv.DictReader(io.StringIO(raw))}
        self.assertEqual([e3.level(m) for m in bundle["mediana_bruta"]],
                         [parte1[c]["nivel_transmissao"] for c in codes])
        np.testing.assert_allclose(bundle["mediana_bruta"], [float(parte1[c]["inc_hist_mediana"]) for c in codes],
                                   rtol=1e-9)
        np.testing.assert_allclose(bundle["maximo_bruto"], [float(parte1[c]["inc_hist_max"]) for c in codes],
                                   rtol=1e-9)

    def test_perturbacao_com_modelos_ajustados(self):
        rng = np.random.default_rng(221119)
        history = rng.integers(1, 250, (12, 14)).astype(float)
        codes = list(map(str, range(len(history))))
        geo = np.array([["Norte", "AM"]] * len(codes))
        observed = {c: (100000, 200, 200.0) for c in codes}
        with threadpool_limits(limits=1):
            bundle, predictions = forecast_2024(history, geo)
            proof = checks_after_join(codes, geo, history, observed, bundle, predictions, "config", "exec")
        self.assertEqual(proof["linhas_treino_sondadas"], 132)
        self.assertEqual(set(proof["excessos_alterados_pela_sondagem"].values()), {12})
        self.assertEqual(set(d for m in proof["diferenca_maxima_previsao_log"].values() for d in m.values()), {0})
        with self.assertRaisesRegex(ValueError, "anos anteriores"):
            fit_approved(np.column_stack((history, np.ones(len(codes)))), geo, 2024)


if __name__ == "__main__":
    unittest.main()
