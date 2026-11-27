"""Testes de analises/figuras.py: figuras 13–18 dos resultados de E3–E6."""
import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("figuras_resultados", RAIZ / "analises/figuras.py")
figuras = importlib.util.module_from_spec(spec)


def carregar():
    spec.loader.exec_module(figuras)
    return figuras


def test_qq_normal_sem_scipy():
    f = carregar()
    teoricos, amostra = f.qq_normal([3, 1, 2])
    # Posições de plotagem (i − 0,5)/n: quantis normais de 1/6, 1/2 e 5/6.
    assert amostra == [1, 2, 3]
    assert teoricos == pytest.approx([-0.9674215661, 0.0, 0.9674215661])


def test_figuras_13_a_18_em_png_e_pdf(tmp_path):
    f = carregar()
    f.main(tmp_path)
    nomes = {p.stem for p in tmp_path.glob("*.png")}
    assert nomes == {"13_validacao", "14_h1_distribuicao", "15_h2_regioes", "16_h3_transmissao",
                     "17_h4_clima_populacao", "18_robustez"}
    assert {p.stem for p in (tmp_path / "pdf").glob("*.pdf")} == nomes
