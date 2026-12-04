"""Identification de la famille et du matériau : règle, réseau et hybride.

- ``identifier_par_regle`` : la règle de Samia, exactement comme dans scripts/hybride_regles_reseau.py ;
- ``Reseau`` : le réseau de Samia (24 variables physiques → 64 → 32, deux sorties), exécuté en numpy
  à partir des poids exportés par ``raman_qc.reseau`` (torch n'est pas nécessaire pour prédire) ;
- ``combiner`` : l'hybride testé le 02/12 — la règle si elle annonce un matériau rare, sinon le réseau
  s'il est sûr (probabilité ≥ 0,9) ou si la règle ne répond pas, sinon la règle.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np

from .regles import regle_famille, regle_materiau_carbone, regle_materiau_tmd
from .variables import COLONNES_MINIMALES, construire_features_depuis_pics

MATERIAUX = ["MoS2", "WS2", "MoSe2", "WSe2", "graphene", "graphite", "oxyde de graphene", "h-BN"]
FAMILLE_DE = {"MoS2": "TMD", "WS2": "TMD", "MoSe2": "TMD", "WSe2": "TMD",
              "graphene": "carbone", "graphite": "carbone", "oxyde de graphene": "carbone", "h-BN": "h-BN"}
RARES = {"WS2", "WSe2", "MoSe2", "oxyde de graphene"}
SEUIL_RESEAU = 0.9
FICHIER_POIDS = "reseau_reel.npz"


# ----------------------------------------------------------------------------- règle

def identifier_par_regle(prep) -> dict:
    """Famille et matériau selon la règle. ``prep`` vient de ``pics.preparer``."""
    famille, ambigu = regle_famille(prep.pics, prep.grille, prep.masque_valide)
    if famille == "TMD":
        materiau, _ = regle_materiau_tmd(prep.pics)
    elif famille == "carbone":
        materiau = regle_materiau_carbone(prep.pics, prep.masque_valide, prep.grille)
    elif famille == "h-BN":
        materiau = "h-BN"
    else:
        materiau = "inconnu"
    brut = materiau
    if materiau not in MATERIAUX:
        materiau = "inconnu"
    return {"famille": famille, "materiau": materiau, "ambigu": bool(ambigu), "materiau_brut": brut}


# ----------------------------------------------------------------------------- réseau

def variables_reseau(prep, laser_nm=None) -> np.ndarray:
    f = construire_features_depuis_pics(prep.pics, prep.grille, prep.masque_valide, prep.fond,
                                        prep.hauteur_silicium, np.nan if laser_nm is None else laser_nm)
    return np.array([f[c] for c in COLONNES_MINIMALES], dtype=np.float32)


class Reseau:
    """Réseau entraîné sur les spectres réels, poids chargés depuis un fichier .npz."""

    def __init__(self, chemin: str | Path | None = None):
        chemin = Path(chemin) if chemin is not None else _fichier_defaut()
        with resources.as_file(chemin) as p:
            d = np.load(p, allow_pickle=False)
            self.W = {k: d[k] for k in d.files if not k.startswith("_")}
            self.materiaux = [str(m) for m in d["_materiaux"]]
            self.familles = [str(f) for f in d["_familles"]]
            self.colonnes = [str(c) for c in d["_colonnes"]]
        if self.colonnes != COLONNES_MINIMALES:
            raise ValueError("les variables du fichier de poids ne correspondent pas à COLONNES_MINIMALES")

    @staticmethod
    def disponible(chemin=None) -> bool:
        return Path(chemin).is_file() if chemin is not None else _fichier_defaut().is_file()

    def probabilites(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Renvoie (probabilités par famille, probabilités par matériau)."""
        X = np.atleast_2d(np.asarray(X, np.float32))
        z = (X - self.W["mu"]) / self.W["sigma"]
        z = np.maximum(z @ self.W["w1"].T + self.W["b1"], 0)
        z = np.maximum(z @ self.W["w2"].T + self.W["b2"], 0)
        return _softmax(z @ self.W["wf"].T + self.W["bf"]), _softmax(z @ self.W["wm"].T + self.W["bm"])


def _fichier_defaut():
    return resources.files("raman_qc").joinpath("modeles_entraines", FICHIER_POIDS)


def _softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------- hybride

def combiner(materiau_regle: str, materiau_reseau: str, proba_reseau: float) -> tuple[str, str]:
    """Renvoie (matériau final, qui a décidé : « regle » ou « reseau »)."""
    if materiau_regle in RARES:
        return materiau_regle, "regle"
    if proba_reseau >= SEUIL_RESEAU or materiau_regle == "inconnu":
        return materiau_reseau, "reseau"
    return materiau_regle, "regle"
