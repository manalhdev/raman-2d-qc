"""Dégradations contrôlées d'un spectre Raman brut (x, y), pour mesurer la robustesse de
predire() face à des conditions de mesure dégradées (tâche 3, rapport V6 p.15-16) :

- decalage : décalage de l'axe en cm⁻¹ (laser mal calibré, dérive thermique) ;
- bruit : bruit gaussien additif, paramétré par le rapport signal/bruit (dB) ;
- intensite : mise à l'échelle de l'intensité (sous/sur-exposition, temps d'intégration) ;
- fond : fond de fluorescence (décroissance exponentielle depuis le bord bleu) ;
- elargissement : élargissement des pics (perte de résolution instrumentale).

Chaque fonction a la signature ``degrader(x, y, niveau, rng) -> (x, y)`` pour être appelée
de façon uniforme par le banc d'évaluation (``scripts/banc_robustesse.py``).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = ["decalage", "bruit", "intensite", "fond", "elargissement", "DEGRADATIONS", "NIVEAUX"]


def decalage(x, y, niveau: float, rng=None):
    """Décale l'axe des nombres d'onde de ``niveau`` cm⁻¹ (−15 à +15 cm⁻¹, Q29/Q33)."""
    return np.asarray(x, float) + niveau, np.asarray(y, float)


def bruit(x, y, niveau: float, rng=None):
    """Ajoute un bruit gaussien additif pour atteindre un rapport signal/bruit de
    ``niveau`` dB (signal = écart-type de y ; niveau élevé = peu de bruit)."""
    rng = rng or np.random.default_rng()
    y = np.asarray(y, float)
    signal = y.std()
    sigma_bruit = signal / (10 ** (niveau / 20)) if signal > 0 else 0.0
    return np.asarray(x, float), y + rng.normal(0, sigma_bruit, size=y.shape)


def intensite(x, y, niveau: float, rng=None):
    """Multiplie l'intensité par ``niveau`` (sous-exposition si < 1, sur-exposition si > 1)."""
    return np.asarray(x, float), np.asarray(y, float) * niveau


def fond(x, y, niveau: float, rng=None):
    """Ajoute un fond de fluorescence : décroissance exponentielle depuis le bord bleu du
    spectre, d'amplitude ``niveau`` fois l'écart-type du signal (0 = pas de fond)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    amplitude = niveau * y.std()
    echelle = (x.max() - x.min()) / 3 if x.max() > x.min() else 1.0
    return x, y + amplitude * np.exp(-(x - x.min()) / echelle)


def elargissement(x, y, niveau: float, rng=None):
    """Élargit les pics d'un FWHM supplémentaire de ``niveau`` cm⁻¹ (lissage gaussien ;
    0 = spectre inchangé) en tenant compte du pas de la grille."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if niveau <= 0:
        return x, y
    pas = np.median(np.diff(np.sort(x))) or 1.0
    sigma_points = (niveau / 2.3548) / pas  # FWHM -> sigma, en points de grille
    return x, gaussian_filter1d(y, sigma=max(sigma_points, 1e-6))


DEGRADATIONS = {
    "decalage": decalage,
    "bruit": bruit,
    "intensite": intensite,
    "fond": fond,
    "elargissement": elargissement,
}

# Niveaux par défaut pour le banc d'évaluation ; le niveau "neutre" (spectre quasi inchangé)
# est inclus dans chaque liste pour lire la courbe par rapport à la performance de référence.
NIVEAUX = {
    "decalage": [-15, -10, -5, 0, 5, 10, 15],
    "bruit": [40, 30, 20, 10, 5, 2],
    "intensite": [0.1, 0.3, 0.5, 1.0, 2.0, 5.0],
    "fond": [0.0, 0.1, 0.3, 0.5, 1.0, 2.0],
    "elargissement": [0.0, 2.0, 5.0, 10.0, 20.0, 40.0],
}
