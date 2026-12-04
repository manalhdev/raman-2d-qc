"""Qualité et pureté du carbone.

Version actuelle : la règle de Samia sur I(D)/I(G) (``regles.regle_qualite_carbone``) et la détection
de l'oxyde de graphène par la règle d'identification. La tâche 2 (qualité et pureté) ajoutera
l'ajustement des pics D, G, D′, 2D et les seuils de la littérature, sans changer les signatures.
"""
from __future__ import annotations

from .regles import _pic_max_zone, regle_qualite_carbone

ZONE_D, ZONE_G = (1330, 1385), (1560, 1615)


def mesurer_qualite(famille: str, pics: list) -> dict | None:
    """Pour le carbone : {"verdict", "ID_IG", "largeur_G"} ; None pour les autres familles."""
    if famille != "carbone":
        return None
    g = _pic_max_zone(pics, ZONE_G)
    d = _pic_max_zone(pics, ZONE_D)
    id_ig = round(d["hauteur"] / g["hauteur"], 3) if (d and g and g["hauteur"] > 0) else None
    return {
        "verdict": regle_qualite_carbone(pics),          # « bonne », « defauts moderes », « tres desordonne »
        "ID_IG": id_ig,
        "largeur_G": round(g["largeur"], 1) if g else None,
    }


def mesurer_purete(famille: str, materiau: str) -> dict | None:
    """Pour le carbone : signale l'oxyde de graphène ; le reste (amorphe, PMMA) viendra de la tâche 2."""
    if famille != "carbone":
        return None
    if materiau == "oxyde de graphene":
        return {"verdict": "oxyde de graphene"}
    return {"verdict": None}
