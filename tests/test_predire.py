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
    assert (r["famille"], r["materiau"], r["couches"]) == ("carbone", "graphene", "1L")
    q = r["qualite"]
    assert q["methode"] == "ajustement" and q["verdict"] == "bonne"
    assert q["largeur_G"] == pytest.approx(15, abs=1) and q["I2D_IG"] == pytest.approx(2.5, abs=0.2)
    assert r["purete"] == {"verdict": "aucune impurete detectee"}


def test_carbone_avec_defauts(synthetique):
    r = predire(*synthetique([(1350, 30, 0.6), (1585, 25, 1.0), (2685, 32, 2.0)]), methode="regle")
    q = r["qualite"]
    assert (r["materiau"], r["couches"]) == ("graphene", "1L") and q["verdict"] == "defauts moderes"
    assert q["ID_IG"] == pytest.approx(0.6, abs=0.03) and q["largeur_G"] == pytest.approx(25, abs=1.5)
    assert q["distance_defauts_nm"] == pytest.approx((1.8e-9 * 532 ** 4 / q["ID_IG"]) ** 0.5, rel=0.01)


def test_carbone_tres_desordonne(synthetique):
    """D très large et haut, G large, pas de 2D : profil d'un oxyde de graphène."""
    r = predire(*synthetique([(1345, 120, 1.2), (1590, 60, 1.0)]), methode="regle")
    assert r["famille"] == "carbone" and r["qualite"]["verdict"] == "tres desordonne"
    assert r["purete"]["verdict"] in ("oxyde de graphene", "carbone tres desordonne (oxyde ou amorphe)")


def test_graphite_rruff_qualite(rruff):
    """Mêmes valeurs que le tableau de Tasnim (PR #13) pour RRUFF R120025."""
    r = predire(rruff / "R120025_graphite_532nm_raw.txt", methode="regle")
    q = r["qualite"]
    assert r["couches"] == "massif"
    assert q["ID_IG"] == pytest.approx(0.409, abs=0.005) and q["largeur_G"] == pytest.approx(18.3, abs=0.2)
    assert q["taille_cristallites_nm"] == pytest.approx(47.0, abs=0.5) and "distance_defauts_nm" not in q


def test_graphene_a_bande_2d_de_graphite_signale(rruff):
    r = predire(rruff / "R050503_graphite_532nm_raw.txt", methode="hybride")
    if r["materiau"] == "graphene":  # l'hybride se trompe ici (voir docs/backend_predire.md)
        assert any("plusieurs couches" in a for a in r["avertissements"])
    assert r["couches"] in (">=2L", "massif")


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


def test_laser_inconnu_signale_pour_ld(synthetique):
    """Sans longueur d'onde, LD est calculée pour 532 nm : il faut le dire."""
    r = predire(*synthetique([(1350, 30, 0.6), (1585, 25, 1.0), (2685, 32, 2.0)]), methode="regle")
    assert r["qualite"]["distance_defauts_nm"] is not None
    assert any("calculées pour 532 nm" in a for a in r["avertissements"])
    r = predire(*synthetique([(1350, 30, 0.6), (1585, 25, 1.0), (2685, 32, 2.0)]), methode="regle", laser_nm=532)
    assert not any("calculées pour 532 nm" in a for a in r["avertissements"])


def test_echec_ajustement_signale(synthetique, monkeypatch):
    """Si l'ajustement plante, on revient à la règle et on le signale."""
    import raman_qc.ajustement_carbone as ac

    def plante(*a, **k):
        raise RuntimeError("fit impossible")

    monkeypatch.setattr(ac, "ajuster_spectre", plante)
    r = predire(*synthetique(GRAPHENE), methode="regle")
    assert r["qualite"]["methode"] == "regle"
    assert any("ajustement des pics" in a for a in r["avertissements"])


def test_decalage_silicium_irrealiste_non_applique(rruff):
    """R120025 n'a pas de silicium : le faux recalage (+12,7) ne doit pas décaler le G de l'ajustement."""
    r = predire(rruff / "R120025_graphite_532nm_raw.txt", methode="regle")
    assert r["qualite"]["position_G"] == pytest.approx(1581.3, abs=0.5)
    assert any("peu réaliste" in a for a in r["avertissements"])
