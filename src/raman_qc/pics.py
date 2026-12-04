"""Préparation du spectre et détection des pics, pour la règle et le réseau.

Reprend la chaîne de la règle de Samia (``regles.preparer_spectre``) : interpolation sur une grille
commune de 50 à 3 200 cm⁻¹ au pas de 1, retrait des rayons cosmiques, fond par minimum glissant,
recalage sur le pic du silicium (520,7 cm⁻¹) et détection des pics (hauteur > 5 σ du bruit et > 5 % du
pic le plus haut).

Une seule différence, activée par défaut (``recalage_strict=True``) : le pic attribué au silicium doit
lui aussi dépasser 5 σ du bruit. Sans cela, un pic de bruit entre 505 et 535 cm⁻¹ décale tout l'axe
(jusqu'à ±15 cm⁻¹) et peut changer le matériau prédit. Sur data/stage, les prédictions sont identiques
avec et sans cette condition (scripts/evaluer_predire.py) ; sur des spectres synthétiques bruités, le
WSe₂ est reconnu 90 fois sur 100 au lieu de 56, le MoS₂ 97 fois au lieu de 84.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import regles as R
from .variables import GRILLE_COMMUNE, interpoler

__all__ = ["SpectrePrepare", "preparer", "GRILLE_COMMUNE", "ZONE_SILICIUM"]

ZONE_SILICIUM = (500.0, 540.0)


@dataclass
class SpectrePrepare:
    grille: np.ndarray          # axe recalé sur le silicium (cm⁻¹)
    corrige: np.ndarray         # intensité interpolée moins le fond (NaN hors de la plage mesurée)
    masque_valide: np.ndarray   # points mesurés
    pics: list                  # [{"position", "hauteur", "largeur"}], triés par position
    fond: np.ndarray
    hauteur_silicium: float
    decalage_silicium: float    # cm⁻¹ ajoutés à l'axe (0 si pas de pic du silicium)

    @property
    def pics_hors_silicium(self) -> list:
        return [p for p in self.pics if not (ZONE_SILICIUM[0] <= p["position"] <= ZONE_SILICIUM[1])]

    @property
    def substrat_seul(self) -> bool:
        """Aucun pic en dehors de la zone du silicium : le point de mesure est à côté du flocon."""
        return len(self.pics_hors_silicium) == 0


def _recaler_silicium(grille, s, sigma_bruit, strict):
    decalage, hauteur = R.recaler_silicium(grille, s)
    if strict and hauteur <= 5 * sigma_bruit:
        return 0.0, 0.0
    return decalage, hauteur


def preparer(x, y, recalage_strict: bool = True) -> SpectrePrepare:
    """Interpole le spectre sur la grille commune et applique la préparation de la règle (P1 à P4)."""
    s = interpoler(np.asarray(x, float), np.asarray(y, float), GRILLE_COMMUNE)
    grille = GRILLE_COMMUNE
    masque = np.isfinite(s)
    fond = np.full(len(s), np.nan)
    if masque.sum() < 20:
        return SpectrePrepare(grille=grille, corrige=s * np.nan, masque_valide=masque, pics=[], fond=fond,
                              hauteur_silicium=0.0, decalage_silicium=0.0)
    c = s.copy()
    c[masque] = R.retirer_rayons_cosmiques(s[masque])                      # P1
    fond[masque] = R.calculer_fond(c[masque], grille[masque])               # P2
    c[masque] = c[masque] - fond[masque]
    sigma = R._mad_sigma(np.diff(c[masque])) / np.sqrt(2) if masque.sum() > 10 else 0.0
    decalage, h_si = _recaler_silicium(grille, c, sigma, recalage_strict)   # P4
    g = grille + decalage
    pics, _ = R.detecter_pics(c, g, sigma)                                  # P3
    pics = sorted(pics, key=lambda p: p["position"])
    return SpectrePrepare(grille=g, corrige=c, masque_valide=masque, pics=pics, fond=fond,
                          hauteur_silicium=float(h_si), decalage_silicium=float(decalage))
