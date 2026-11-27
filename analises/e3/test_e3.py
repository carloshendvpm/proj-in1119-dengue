"""Testes do mesmo código usado na execução, incluindo ajustes sintéticos."""
import csv
import io
import math
import unittest
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from diagnosticos import calibration
from e3 import (FIELDS, FIRST, MODELS, TOL, choose, encode_geography, level, predict_fold,
                records, score, validate_rows, verify_fold)


def roundtrip(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return list(csv.DictReader(io.StringIO(output.getvalue())))


class TestsE3(unittest.TestCase):
    def test_rejeita_regiao_e_uf_externas(self):
        fit = np.array([["Norte", "AM"], ["Sul", "PR"]])
        for region, state in (("Nova", "AM"), ("Sul", "ZZ")):
            with self.subTest(categoria=(region, state)):
                with self.assertRaisesRegex(ValueError, "unknown categories"):
                    encode_geography(fit, np.array([[region, state]]))
        train, test, categories = encode_geography(fit, fit[::-1])
        np.testing.assert_array_equal(train[::-1], test)
        np.testing.assert_array_equal(categories, ["Norte", "Sul", "AM", "PR"])

    def test_invariancia_do_ajuste_sintetico_e_mediana_par(self):
        year = 2020
        size = 25
        rng = np.random.default_rng(221119)
        panel = rng.integers(0, 2200, (size, 2023 - FIRST + 1)).astype(float)
        panel[0, :10] = [0] * 5 + [300] * 5
        geo = np.array([["Sul", "PR"] if i % 2 else ["Norte", "AM"] for i in range(size)])
        with threadpool_limits(limits=1):
            fitted, predictions = predict_fold(panel[:, :year - FIRST], geo, year)
            check = verify_fold(panel, geo, year, fitted, predictions)
        self.assertEqual(check["linhas_por_corte"], 175)
        self.assertEqual(check["controle_negativo_detectado"], 175)
        self.assertEqual(set(predictions), set(MODELS))
        self.assertTrue(all(vector.shape == (size,) for vector in predictions.values()))
        self.assertGreater(np.ptp(predictions["gradient_boosting"]), 0)
        self.assertGreater(np.ptp(predictions["ridge"]), 0)
        self.assertAlmostEqual(predictions["mediana"][0], math.log1p(150))
        self.assertGreater(predictions["mediana"][0], np.median(np.log1p(panel[0, :10])))

    def fixture(self, tolerance):
        codes = ["9000000", "9000001", "9000002"]
        geo = np.array([["Norte", "AM"], ["Sul", "PR"], ["Sul", "PR"]])
        panel = np.zeros((3, 12))
        predictions = {"mediana": [1 + tolerance, 0.1, 4],
                       "ridge": [1, -5, 4], "gradient_boosting": [2, 0.2, 6]}
        raw_medians = np.expm1(predictions["mediana"])
        return codes, roundtrip(records(codes, geo, panel, 2019, raw_medians, predictions, "teste"))

    def test_medAE_desempate_truncamento_e_nulabilidade_ponta_a_ponta(self):
        for deviation, winner in ((TOL / 2, "mediana"), (2 * TOL, "ridge")):
            with self.subTest(winner=winner):
                codes, rows = self.fixture(deviation)
                validate_rows(rows, codes, "teste", years=(2019,))
                selected = choose(rows, years=(2019,))
                self.assertEqual(selected["candidato"], winner)
                self.assertEqual(selected["medae_agrupado"]["ridge"], 1)
                self.assertEqual(selected["medae_agrupado"]["gradient_boosting"], 2)
                self.assertEqual(selected["truncamentos"], dict(mediana=0, ridge=1, gradient_boosting=0))
                clipped = next(row for row in rows if row["truncado"] == "1")
                self.assertEqual((float(clipped["previsto_log_bruto"]), float(clipped["previsto_log"]),
                                  float(clipped["abs_erro_log"])), (-5, 0, 0))
                self.assertEqual(Counter(row["ano_inicio_treino_painel"] for row in rows),
                                 Counter({"": 3, "2013": 6}))

    def test_medAE_agrupado_nao_e_mediana_dos_anos(self):
        _, one = self.fixture(0)
        _, two = self.fixture(0)
        for model in MODELS:
            a = iter((0, 1, 2))
            b = iter((3, 100, 101))
            for rows, day, values in ((one, "2019", a), (two, "2020", b)):
                for row in rows:
                    if row["modelo"] == model:
                        row["ano_alvo"] = day
                        row["abs_erro_log"] = str(next(values))
        result = choose(one + two, years=(2019, 2020))
        self.assertEqual(result["medae_agrupado"], dict.fromkeys(MODELS, 2.5))
        self.assertEqual(result["medae_por_ano"]["2019"]["ridge"], 1)
        self.assertEqual(result["medae_por_ano"]["2020"]["ridge"], 100)

    def test_rejeita_chave_duplicada_e_nulo_em_local_invalido(self):
        codes, rows = self.fixture(0)
        with self.assertRaisesRegex(ValueError, "Chave"):
            validate_rows(rows + rows[:1], codes, "teste", years=(2019,))
        rows[0]["nivel_historico"] = ""
        with self.assertRaisesRegex(ValueError, "Nulabilidade"):
            validate_rows(rows, codes, "teste", years=(2019,))
        rows[0]["nivel_historico"] = "baixa"
        rows[1]["ano_inicio_treino_painel"] = ""
        with self.assertRaisesRegex(ValueError, "Nulabilidade"):
            validate_rows(rows, codes, "teste", years=(2019,))

    def test_faixas_recorte_e_valor_nao_finito(self):
        self.assertEqual([level(v) for v in (0, 99.999, 100, 299.999, 300)],
                         ["baixa", "baixa", "media", "media", "alta"])
        for observed, raw in ((-1, 2), (1, float("inf")), (float("nan"), 2)):
            with self.assertRaises(ValueError):
                score(observed, raw)
        with self.assertRaisesRegex(ValueError, "fora de E3"):
            predict_fold(None, None, 2024)

    def test_calibracao_exibe_estratos_vazios(self):
        _, rows = self.fixture(0)
        cells, alerts = calibration(rows)
        empty = next(row for row in cells if row["periodo"] == 2023 and row["escopo"] == "regiao_nivel")
        self.assertEqual((empty["n_pares"], empty["n_municipios"], empty["medae"]), (0, 0, ""))
        self.assertTrue(all(row["alerta"] == 0 for row in alerts))


if __name__ == "__main__":
    unittest.main()
