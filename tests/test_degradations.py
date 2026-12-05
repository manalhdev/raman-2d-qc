import numpy as np
import pytest

from raman_qc import predire
from raman_qc.degradations import DEGRADATIONS, NIVEAUX, bruit, decalage, elargissement, fond, intensite

MOS2_1L = [(384.5, 4, 1.0), (403.5, 5, 1.1), (520.7, 4, 2.0)]


def test_decalage_deplace_x_sans_toucher_y(axe):
    y = np.sin(axe / 100)
    x2, y2 = decalage(axe, y, 10.0)
    np.testing.assert_allclose(x2, axe + 10.0)
    np.testing.assert_allclose(y2, y)


def test_intensite_mise_a_lechelle_exacte(axe):
    y = np.ones_like(axe)
    _, y2 = intensite(axe, y, 2.5)
    np.testing.assert_allclose(y2, 2.5 * y)


def test_bruit_augmente_avec_rsb_plus_faible(axe):
    y = 5.0 + np.sin(axe / 50)  # variance non nulle : nécessaire, le bruit est relatif à y.std()
    _, y_fort_rsb = bruit(axe, y, 40.0, np.random.default_rng(0))
    _, y_faible_rsb = bruit(axe, y, 5.0, np.random.default_rng(0))
    assert (y_faible_rsb - y).std() > (y_fort_rsb - y).std()


def test_fond_niveau_zero_ninchange_rien(axe):
    y = np.sin(axe / 50)
    _, y2 = fond(axe, y, 0.0)
    np.testing.assert_allclose(y2, y)


def test_fond_ajoute_une_decroissance_depuis_le_bord_bleu(axe):
    y = np.sin(axe / 50)  # variance non nulle : nécessaire, l'amplitude du fond est relative à y.std()
    _, y2 = fond(axe, y, 1.0)
    assert (y2 - y)[0] > (y2 - y)[-1] > 0  # décroissance depuis x.min() (bord bleu)


def test_elargissement_niveau_zero_ninchange_rien(axe):
    y = np.sin(axe / 50)
    _, y2 = elargissement(axe, y, 0.0)
    np.testing.assert_allclose(y2, y)


def test_elargissement_reduit_la_hauteur_du_pic(axe, synthetique):
    x, y = synthetique(MOS2_1L, bruit=0)
    _, y2 = elargissement(x, y, 20.0)
    assert y2.max() < y.max()


@pytest.mark.parametrize("nom", list(DEGRADATIONS))
def test_niveau_neutre_present_pour_chaque_degradation(nom):
    """Chaque dégradation a un niveau "neutre" dans NIVEAUX pour lire la courbe par
    rapport à la performance de référence (0 pour fond/élargissement, 1.0 pour intensité)."""
    assert nom in NIVEAUX and len(NIVEAUX[nom]) >= 2


@pytest.mark.parametrize("nom", list(DEGRADATIONS))
def test_degradation_compatible_avec_predire(synthetique, nom):
    """Le spectre dégradé reste un tableau (x, y) valide pour predire() (format commun,
    tâche 4) : c'est le point d'intégration explicite de docs/backend_predire.md."""
    x, y = synthetique(MOS2_1L)
    xd, yd = DEGRADATIONS[nom](x, y, NIVEAUX[nom][0], np.random.default_rng(0))
    r = predire(xd, yd, methode="regle")
    assert r["methode"] == "regle"
    assert isinstance(r["pics"], list)
