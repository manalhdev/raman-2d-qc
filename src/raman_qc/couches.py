"""Nombre de couches.

Version actuelle : la règle de Samia (``regles.regle_couches``), seuils de la littérature à 532 nm :
écart A₁g − E¹₂g pour le MoS₂, rapport des pics pour le WS₂, pics secondaires pour MoSe₂ et WSe₂.
La tâche 1 (identification et couches) remplacera ``estimer_couches`` sans changer sa signature.
"""
from __future__ import annotations

from .regles import regle_couches

# Valeurs de la règle qui veulent dire « on ne sait pas »
NON_DETERMINE = {"indetermine", "incertain", "n/a", None}


def estimer_couches(famille: str, materiau: str, pics: list) -> str | None:
    """Renvoie « 1L », « 2L », « 3-4L », « >=2L », « massif »… ou None si la règle ne peut pas conclure."""
    if famille not in ("TMD", "h-BN"):
        return None   # graphène : à ajouter par la tâche 1 (largeur de la bande 2D, I(2D)/I(G))
    c = regle_couches(famille, materiau, pics)
    return None if c in NON_DETERMINE else c
