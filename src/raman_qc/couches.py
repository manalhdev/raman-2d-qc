"""Nombre de couches.

- TMD et h-BN : la règle de Samia (``regles.regle_couches``), seuils de la littérature à 532 nm (écart
  A₁g − E¹₂g pour le MoS₂, rapport des pics pour le WS₂, pics secondaires pour MoSe₂ et WSe₂).
- Graphène et graphite : forme de la bande 2D d'après l'ajustement de Tasnim (une lorentzienne fine
  → monocouche ; bande large ou en deux composantes → plusieurs couches).
La tâche 1 peut remplacer ``estimer_couches`` sans changer sa signature.
"""
from __future__ import annotations

from .regles import regle_couches

# Valeurs de la règle qui veulent dire « on ne sait pas »
NON_DETERMINE = {"indetermine", "incertain", "n/a", None}


def estimer_couches(famille: str, materiau: str, pics: list, ajustement: dict | None = None) -> str | None:
    """Renvoie « 1L », « 2L », « 3-4L », « >=2L », « massif »… ou None si on ne peut pas conclure."""
    if famille == "carbone":
        if materiau == "graphite":
            return "massif"
        if materiau != "graphene" or not ajustement:
            return None
        diag = ajustement.get("diagnostic", "")
        if "monocouche" in diag:
            return "1L"
        if "multicouche" in diag:
            return ">=2L"
        return None
    if famille not in ("TMD", "h-BN"):
        return None
    c = regle_couches(famille, materiau, pics)
    return None if c in NON_DETERMINE else c
