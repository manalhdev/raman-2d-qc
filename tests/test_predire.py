import json

import numpy as np
import pytest

from raman_qc import predire
from raman_qc.identification import Reseau

CLES = {"famille", "materiau", "couches", "qualite", "purete", "confiance", "decision", "avis_reseau",
        "methode", "pics", "avertissements", "version"}
METHODES = ["regle", "hybride"]

MOS2_1L = [(384.5, 4, 1.0), (403.5, 5, 1.1), (520.7, 4, 2.0)]
GRAPHENE = [(1582, 15, 1.0), (2680, 30, 2.5)]
HBN = [(1366, 10, 1.0)]
SILICIUM = [(520.7, 4, 1.0)]


@pytest.mark.parametrize("methode", METHODES)
def test_format_commun(synthetique, methode):
    r = predire(*synthetique(MOS2_1L), methode=methode)
    assert set(r) == CLES
    assert isinstance(r["pics"], list) and {"position", "hauteur", "largeur"} <= set(r["pics"][0])
    json.dumps(r)  # la sortie doit être sérialisable telle quelle


def test_reseau_livre_avec_le_package():
    assert Reseau.disponible(), "le fichier de poids du réseau doit être inclus dans le package"


@pytest.mark.parametrize("methode", METHODES)
def test_mos2_monocouche(synthetique, methode):
    r = predire(*synthetique(MOS2_1L), methode=methode)
    assert (r["famille"], r["materiau"], r["couches"]) == ("TMD", "MoS2", "1L")
    assert r["qualite"] is None and r["purete"] is None


@pytest.mark.parametrize("methode", METHODES)
def test_graphene(synthetique, methode):
    r = predire(*synthetique(GRAPHENE), methode=methode)
    assert (r["famille"], r["materiau"]) == ("carbone", "graphene")
    assert r["qualite"]["verdict"] == "bonne" and r["qualite"]["largeur_G"] == pytest.approx(15, abs=2)


def test_carbone_avec_defauts(synthetique):
    r = predire(*synthetique([(1350, 30, 0.6), (1585, 25, 1.0), (2685, 40, 0.8)]), methode="regle")
    assert r["famille"] == "carbone"
    assert r["qualite"]["verdict"] == "defauts moderes" and r["qualite"]["ID_IG"] == pytest.approx(0.6, abs=0.05)


@pytest.mark.parametrize("methode", METHODES)
def test_hbn(synthetique, methode):
    r = predire(*synthetique(HBN), methode=methode)
    assert (r["famille"], r["materiau"]) == ("h-BN", "h-BN")


@pytest.mark.parametrize("methode", METHODES)
def test_substrat_seul(synthetique, methode):
    r = predire(*synthetique(SILICIUM), methode=methode)
    assert r["famille"] == "substrat seul" and r["materiau"] == "inconnu"


def test_silicium_absent_ne_recale_pas(synthetique):
    """Sans pic du silicium, le bruit entre 505 et 535 cm⁻¹ ne doit pas décaler l'axe."""
    for graine in range(20):
        r = predire(*synthetique(MOS2_1L[:2], graine=graine), methode="regle")
        assert not any("recalé" in a for a in r["avertissements"])


def test_fichier_et_tableaux_identiques(rruff):
    from raman_qc.lecture import lire_spectre
    f = rruff / "R050209_MoS2_532nm_raw.txt"
    s = lire_spectre(f)
    a, b = predire(f), predire(s.x, s.y, laser_nm=532)
    for k in ("famille", "materiau", "couches", "confiance", "pics"):
        assert a[k] == b[k]


@pytest.mark.parametrize("fichier,famille,materiau", [
    ("R050209_MoS2_532nm_raw.txt", "TMD", "MoS2"),
    ("R070616_WS2_532nm_raw.txt", "TMD", "WS2"),
    ("R120025_graphite_532nm_raw.txt", "carbone", "graphite"),
    ("R050503_graphite_532nm_raw.txt", "carbone", "graphite"),
    ("R090047_graphite_532nm_raw.txt", "carbone", "graphite"),
])
def test_spectres_rruff_regle(rruff, fichier, famille, materiau):
    r = predire(rruff / fichier, methode="regle")
    assert (r["famille"], r["materiau"]) == (famille, materiau)


def test_laser_different_signale(synthetique):
    r = predire(*synthetique(MOS2_1L), laser_nm=785)
    assert any("785" in a for a in r["avertissements"])


def test_details_pour_graphique(synthetique):
    r = predire(*synthetique(MOS2_1L), details=True)
    assert len(r["spectre"]["grille"]) == len(r["spectre"]["intensite"])


def test_methode_inconnue(synthetique):
    with pytest.raises(ValueError):
        predire(*synthetique(MOS2_1L), methode="cnn")


def test_poids_absents_repli_sur_la_regle(synthetique, tmp_path):
    r = predire(*synthetique(MOS2_1L), poids_reseau=tmp_path / "absent.npz")
    assert r["methode"] == "regle" and any("poids" in a for a in r["avertissements"])
