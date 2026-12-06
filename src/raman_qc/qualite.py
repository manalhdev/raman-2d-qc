"""Qualité et pureté du carbone (tâche 2, Tasnim).

Quand le spectre est fourni, ``mesurer_qualite`` ajuste les pics D, G, D′ et 2D par des lorentziennes
(``ajustement_carbone.ajuster_spectre``, méthode et seuils de la fiche de Tasnim) : I(D)/I(G), largeur du G,
I(2D)/I(G), distance entre défauts (Cançado 2011) pour le graphène, taille des cristallites (Cançado 2006)
pour le graphite, type de défaut (Eckmann 2012) quand c'est valable.
Sans spectre, on retombe sur la règle de Samia (``regles.regle_qualite_carbone``).

Le champ ``verdict`` garde le vocabulaire du format commun : « bonne », « defauts moderes »,
« tres desordonne » (ou None si aucun pic G n'est détecté).
"""
from __future__ import annotations

import warnings

import numpy as np

from .regles import _pic_max_zone, regle_qualite_carbone

ZONE_D, ZONE_G = (1330, 1385), (1560, 1615)
LASER_DEFAUT = 532.0


def _nombre(v, n=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, n)


def ajuster_carbone(x, y, laser_nm=None, materiau=None, decalage=0.0) -> dict | None:
    """Ajustement de Tasnim sur l'axe recalé sur le silicium ; None si l'ajustement échoue.

    ``materiau`` (graphene / graphite) choisit la bonne formule : distance entre défauts pour le
    graphène, taille des cristallites pour le graphite. Laser inconnu : 532 nm.
    """
    from .ajustement_carbone import ajuster_spectre
    x, y = np.asarray(x, float) + float(decalage), np.asarray(y, float)
    mat = materiau if materiau in ("graphene", "graphite") else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ajuster_spectre(x, y, laser_nm or LASER_DEFAUT, materiau=mat)
        except Exception:
            return None


def _verdict(diagnostic: str) -> str | None:
    if diagnostic.startswith("stade 2"):
        return "tres desordonne"
    if diagnostic.startswith("défectueux"):
        return "defauts moderes"
    if diagnostic.startswith("peu défectueux"):
        return "bonne"
    return None


def mesurer_qualite(famille: str, pics: list, ajustement: dict | None = None,
                    materiau: str | None = None) -> dict | None:
    """Pour le carbone : verdict et grandeurs physiques ; None pour les autres familles."""
    if famille != "carbone":
        return None
    if ajustement is None or "modele_zone1" not in ajustement:
        g, d = _pic_max_zone(pics, ZONE_G), _pic_max_zone(pics, ZONE_D)
        id_ig = round(d["hauteur"] / g["hauteur"], 3) if (d and g and g["hauteur"] > 0) else None
        return {"verdict": regle_qualite_carbone(pics), "ID_IG": id_ig,
                "largeur_G": round(g["largeur"], 1) if g else None, "methode": "regle"}

    a = ajustement
    q = {
        "verdict": _verdict(a.get("diagnostic", "")),
        "diagnostic": a.get("diagnostic"),
        "ID_IG": _nombre(a.get("ID_IG")),
        "largeur_G": _nombre(a.get("FWHM_G"), 1),
        "position_G": _nombre(a.get("POS_G"), 1),
        "I2D_IG": _nombre(a.get("I2D_IG")),
        "largeur_2D": _nombre(a.get("FWHM_2D"), 1) if a.get("2D_detecte") else None,
        "type_defaut": a.get("type_defaut_Eckmann") or None,
        "methode": "ajustement",
    }
    # formules de la littérature, chacune pour le matériau où elle est valable
    if materiau == "graphite":
        q["taille_cristallites_nm"] = _nombre(a.get("La_nm"), 1)
    else:
        q["distance_defauts_nm"] = _nombre(a.get("LD_nm"), 1)
    return q


def mesurer_purete(famille: str, materiau: str, ajustement: dict | None = None) -> dict | None:
    """Pour le carbone : oxyde de graphène, carbone très désordonné ou résidus de PMMA suspectés."""
    if famille != "carbone":
        return None
    if materiau == "oxyde de graphene":
        return {"verdict": "oxyde de graphene"}
    if ajustement is None or "modele_zone1" not in ajustement:
        return {"verdict": None}
    if ajustement.get("modele_zone1") == "désordonné" and not ajustement.get("2D_detecte", False):
        return {"verdict": "carbone tres desordonne (oxyde ou amorphe)"}
    if ajustement.get("suspicion_PMMA"):
        return {"verdict": "residus de PMMA suspectes"}
    return {"verdict": "aucune impurete detectee"}
