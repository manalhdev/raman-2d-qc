"""Charge data/stage (1713 vrais spectres, grilles non uniformes), interpole sur une
grille commune, applique le pipeline physique de regles_decision.py (retrait rayons
cosmiques, fond, recalage silicium, détection de pics) et construit un vecteur de
features par spectre (mêmes zones que l'arbre de décision).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from regles_decision import preparer_spectre, _pic_max_zone, ZONES_IGNOREES

GRILLE_COMMUNE = np.arange(50.0, 3200.0 + 1, 1.0)

ZONES_FEATURES = {
    "tmd": (150.0, 460.0),
    "bande_d": (1300.0, 1400.0),
    "bande_g": (1550.0, 1620.0),
    "bande_2d": (2600.0, 2770.0),
}


def interpoler(x, y, grille):
    ordre = np.argsort(x)
    x, y = np.asarray(x)[ordre], np.asarray(y)[ordre]
    _, idx_uniq = np.unique(x, return_index=True)
    x, y = x[idx_uniq], y[idx_uniq]
    out = np.full(len(grille), np.nan)
    masque = (grille >= x.min()) & (grille <= x.max())
    out[masque] = np.interp(grille[masque], x, y)
    return out


def charger_spectre_brut(dossier_stage, source, spectre_id):
    p = Path(dossier_stage) / "spectres" / source / f"{spectre_id}.csv"
    df = pd.read_csv(p)
    return df["shift_cm1"].to_numpy(), df["intensite"].to_numpy()


def construire_features_depuis_pics(pics, grille, masque_valide):
    f = {}
    f["n_pics_total"] = len(pics)
    principal = max(pics, key=lambda p: p["hauteur"], default=None)
    f["pic_principal_position"] = principal["position"] if principal else -1.0
    f["pic_principal_hauteur"] = principal["hauteur"] if principal else 0.0
    f["pic_principal_largeur"] = principal["largeur"] if principal else -1.0

    hauteurs = {}
    for nom, (a, b) in ZONES_FEATURES.items():
        m = (grille >= a) & (grille <= b)
        f[f"{nom}_mesuree"] = int(m.sum() > 0 and masque_valide[m].mean() >= 0.8)
        pic = _pic_max_zone(pics, (a, b))
        f[f"{nom}_position"] = pic["position"] if pic else -1.0
        f[f"{nom}_hauteur"] = pic["hauteur"] if pic else 0.0
        f[f"{nom}_largeur"] = pic["largeur"] if pic else -1.0
        hauteurs[nom] = f[f"{nom}_hauteur"]

    def ratio(a, b):
        if hauteurs[a] <= 0 or hauteurs[b] <= 0:
            return -1.0
        return hauteurs[a] / hauteurs[b]

    f["ratio_2d_g"] = ratio("bande_2d", "bande_g")
    f["ratio_d_g"] = ratio("bande_d", "bande_g")
    f["fraction_mesuree"] = float(masque_valide.mean())
    return f


def generer_hbn_synthetique(n, feats_reference, rng):
    """Features h-BN synthetiques, fondees UNIQUEMENT sur les seuils de la fiche
    (pic 1330-1385, Gamma<20, sans G ni 2D) -- jamais sur le vrai echantillon h-BN,
    pour que le test sur celui-ci reste un vrai test de generalisation.

    feats_reference : features reelles (TMD/carbone, PAS h-BN) utilisees seulement
    pour caler l'echelle d'intensite (unites arbitraires, variables d'une source a l'autre).
    """
    echelle = feats_reference.loc[feats_reference["pic_principal_hauteur"] > 0, "pic_principal_hauteur"].to_numpy()
    lignes = []
    for _ in range(n):
        position = rng.uniform(1335.0, 1380.0)
        largeur = rng.uniform(4.0, 19.0)
        hauteur = float(rng.choice(echelle)) * rng.uniform(0.6, 1.4)
        n_pics = rng.integers(1, 4)
        f = {
            "n_pics_total": int(n_pics),
            "pic_principal_position": position, "pic_principal_hauteur": hauteur, "pic_principal_largeur": largeur,
            "tmd_mesuree": 1, "tmd_position": -1.0, "tmd_hauteur": 0.0, "tmd_largeur": -1.0,
            "bande_d_mesuree": 1, "bande_d_position": position, "bande_d_hauteur": hauteur, "bande_d_largeur": largeur,
            "bande_g_mesuree": 1, "bande_g_position": -1.0, "bande_g_hauteur": 0.0, "bande_g_largeur": -1.0,
            "bande_2d_mesuree": 1, "bande_2d_position": -1.0, "bande_2d_hauteur": 0.0, "bande_2d_largeur": -1.0,
            "ratio_2d_g": -1.0, "ratio_d_g": -1.0, "fraction_mesuree": 1.0,
        }
        lignes.append(f)
    return pd.DataFrame(lignes)


def charger_data_stage(dossier_stage="data/stage", retirer_substrat_seul=True):
    meta = pd.read_csv(f"{dossier_stage}/metadata.csv")
    meta = meta[meta.famille.isin(["TMD", "carbone", "h-BN"])].reset_index(drop=True)

    lignes_features = []
    gardees = []
    for i, row in meta.iterrows():
        try:
            x, y = charger_spectre_brut(dossier_stage, row.source, row.spectre_id)
        except FileNotFoundError:
            continue
        s = interpoler(x, y, GRILLE_COMMUNE)
        pics, g, masque_valide, _ = preparer_spectre(s, GRILLE_COMMUNE)

        if retirer_substrat_seul:
            # substrat seul : aucun pic en dehors de la zone du silicium (512-530) et son voisinage immediat
            pics_hors_si = [p for p in pics if not (500 <= p["position"] <= 540)]
            if len(pics_hors_si) == 0:
                continue

        feats = construire_features_depuis_pics(pics, g, masque_valide)
        lignes_features.append(feats)
        gardees.append(i)

    feats_df = pd.DataFrame(lignes_features)
    meta_gardee = meta.loc[gardees].reset_index(drop=True)
    return feats_df, meta_gardee


if __name__ == "__main__":
    feats, meta = charger_data_stage()
    print(f"{len(meta)} spectres gardes sur {1713} (apres retrait substrat seul)")
    print(meta["famille"].value_counts())
    print(f"echantillons distincts : {meta['echantillon'].nunique()}")
    print(meta.groupby("famille")["echantillon"].nunique())
