import unittest

from e6 import uf_tables_for_export


class RotulosTests(unittest.TestCase):
    def test_so_h2_do_cenario_3_muda_no_apoio(self):
        h2 = {"id": "H2_media_uf_Sul", "efeito": 2.5, "unidade": "log"}
        h3 = {"id": "H3_delta_V_ufs", "efeito": .2, "unidade": "δ"}
        h4 = {"id": "H4_rho_intra_uf", "efeito": -.3, "unidade": "ρ"}
        h5 = {"id": "H5_media_uf_Sul", "efeito": 35., "unidade": "pp"}
        out, _ = uf_tables_for_export({0: {"h2": h2}, 3: dict(h2=h2, h3=h3, h4=h4), 6: {"h5": h5}}, {})
        self.assertEqual([r["unidade"] for r in out], ["log", "adimensional", "δ", "ρ", "pp"])
        self.assertEqual([r["efeito"] for r in out], [2.5, 2.5, .2, -.3, 35.])
        self.assertEqual(h2["unidade"], "log")

    def test_resumo_explicita_unidade_em_todos_os_cenarios(self):
        uf = {"uf": "PE", "excesso_medio_log": 1.2, "recorde_proporcao": .3}
        _, out = uf_tables_for_export({}, {i: [uf] for i in (0, 1, 2, 3, 4, 6)})
        self.assertEqual([r["unidade_excesso"] for r in out], ["log", "log", "log", "adimensional", "log", "log"])
        self.assertTrue(all(r["excesso_medio"] == 1.2 and r["recorde_proporcao"] == .3 for r in out))
        self.assertTrue(all("excesso_medio_log" not in r for r in out))
        self.assertIn("excesso_medio_log", uf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
