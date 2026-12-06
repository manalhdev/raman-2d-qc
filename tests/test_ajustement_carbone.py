"""Les deux copies de l'ajustement de Tasnim doivent rester identiques.

scripts/ajustement_pics_carbone.py est l'original (Tasnim) ; src/raman_qc/ajustement_carbone.py est la copie
utilisée par predire(). Si ce test échoue, recopier le script dans le package (voir l'en-tête de la copie).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from raman_qc import ajustement_carbone as copie
from raman_qc.lecture import lire_spectre

RACINE = Path(__file__).resolve().parents[1]
SCRIPT = RACINE / "scripts" / "ajustement_pics_carbone.py"
MARQUEUR = "# ---- copie de scripts/ajustement_pics_carbone.py ----\n"


def _charger_script():
    spec = importlib.util.spec_from_file_location("ajustement_pics_carbone_original", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_meme_code_que_le_script():
    texte_copie = Path(copie.__file__).read_text(encoding="utf-8")
    assert MARQUEUR in texte_copie, "en-tête de la copie modifié"
    assert texte_copie.split(MARQUEUR, 1)[1] == SCRIPT.read_text(encoding="utf-8")


def _spectre_graphene(defauts=0.3):
    x = np.linspace(1100, 3000, 1900)

    def lor(c, w, h):
        return h / (1 + ((x - c) / (w / 2)) ** 2)

    y = lor(1350, 30, defauts) + lor(1585, 15, 1.0) + lor(1620, 10, 0.1 * defauts) + lor(2685, 30, 2.5)
    return x, y + np.random.default_rng(0).normal(0, 0.01, x.size)


def _spectres():
    yield "graphene synthetique", *_spectre_graphene()
    fichier = RACINE / "data" / "sources" / "rruff" / "R120025_graphite_532nm_raw.txt"
    if fichier.exists():
        sp = lire_spectre(fichier)
        yield "graphite RRUFF R120025", sp.x, sp.y


@pytest.mark.parametrize("materiau", [None, "graphène", "graphite"])
def test_memes_sorties_que_le_script(materiau):
    original = _charger_script()
    for nom, x, y in _spectres():
        a = original.ajuster_spectre(x, y, 532.0, materiau=materiau)
        b = copie.ajuster_spectre(x, y, 532.0, materiau=materiau)
        cles = [k for k in a if not k.startswith("_")]
        assert cles == [k for k in b if not k.startswith("_")], nom
        for k in cles:
            va, vb = a[k], b[k]
            if isinstance(va, float):
                assert (np.isnan(va) and np.isnan(vb)) or va == pytest.approx(vb, rel=1e-9), f"{nom} : {k}"
            else:
                assert va == vb, f"{nom} : {k}"
