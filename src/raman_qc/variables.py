"""Variables physiques pour le réseau (Samia) -- reprises de scripts/features_reelles.py (branche samia)."""
"""Charge data/stage (1713 vrais spectres, grilles non uniformes), interpole sur une
grille commune, applique le pipeline physique de regles_decision.py (retrait rayons
cosmiques, fond, recalage silicium, détection de pics) et construit un vecteur de
features par spectre (mêmes zones que l'arbre de décision), enrichi d'après la fiche
physique (Q8/Q13/Q17/Q18/Q23/Q46, checklist) :

- deuxième pic de zone (TMD et bande 2D) avec un ÉCART MINIMAL requis (sinon ce n'est
  pas un vrai second mode mais le même pic coupé en deux par le bruit) -- corrige le cas
  WSe2 dont les deux modes (E', A1') sont physiquement confondus (~250 cm-1) : lui
  imposer un "deuxième pic" n'y détecte que du bruit ;
- booléens "pic trouvé" explicites (la checklist déconseille une position à 0/-1 seule) ;
- hauteur du pic du silicium (indicateur d'épaisseur, Q8/Q18/Q46) ;
- longueur d'onde du laser en entrée (les bandes du 2nd ordre -- D, 2D -- se déplacent
  avec le laser, Q23/Q29/Q33/Q46) ;
- hauteurs de zone normalisées par le pic principal, en plus des hauteurs brutes
  (Q43/Q46 : les hauteurs brutes ne sont pas comparables d'un appareil à l'autre).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .regles import preparer_spectre, _pic_max_zone, ZONES_IGNOREES, regle_famille

GRILLE_COMMUNE = np.arange(50.0, 3200.0 + 1, 1.0)

ZONES_FEATURES = {
    "tmd": (150.0, 460.0),
    "bande_d": (1300.0, 1400.0),
    "bande_g": (1550.0, 1620.0),
    "bande_2d": (2600.0, 2770.0),
}
ZONES_AVEC_DEUXIEME_PIC = ("tmd", "bande_2d")  # TMD : E'/A1' ; bande 2D : doublet du graphite (Q13)
ECART_MIN_DEUXIEME_PIC = 8.0  # cm-1 ; en dessous, c'est le meme pic coupe en 2 par le bruit (cas WSe2, Q17)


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


def _deuxieme_pic_zone(pics, zone, exclure, ecart_min=ECART_MIN_DEUXIEME_PIC):
    """Pic le plus proeminent de la zone apres le principal, a condition qu'il en soit
    distant d'au moins ecart_min -- sinon ce n'est pas un second mode physique."""
    if exclure is None:
        return None
    candidats = [p for p in pics if zone[0] <= p["position"] <= zone[1]
                 and p is not exclure and abs(p["position"] - exclure["position"]) >= ecart_min]
    if not candidats:
        return None
    return max(candidats, key=lambda p: p["hauteur"])


def _features_fond(fond, grille, masque_valide, echelle):
    """Pente et niveau du fond retire, normalises par l'echelle du pic principal
    (le fond est en unites arbitraires, variables d'une source a l'autre)."""
    g, f = grille[masque_valide], fond[masque_valide]
    if len(f) < 10 or echelle <= 0:
        return -1.0, -1.0, -1.0
    pente_brute = np.polyfit(g, f, 1)[0]
    etendue = g.max() - g.min()
    pente = (pente_brute * etendue) / echelle  # variation totale du fond sur la plage mesuree, relative au pic principal
    niveau_debut = f[np.argmin(g)] / echelle
    niveau_fin = f[np.argmax(g)] / echelle
    return float(pente), float(niveau_debut), float(niveau_fin)


COLONNES_MINIMALES = [
    "n_pics_total", "pic_principal_position", "pic_principal_hauteur", "pic_principal_largeur",
    "tmd_mesuree", "tmd_position", "tmd_hauteur", "tmd_largeur",
    "bande_d_mesuree", "bande_d_position", "bande_d_hauteur", "bande_d_largeur",
    "bande_g_mesuree", "bande_g_position", "bande_g_hauteur", "bande_g_largeur",
    "bande_2d_mesuree", "bande_2d_position", "bande_2d_hauteur", "bande_2d_largeur",
    "ratio_2d_g", "ratio_d_g", "fraction_mesuree",
    "tmd_ecart_2pics",  # seul ajout vs la version a 23 features : ecart E'/A1' avec seuil minimal (fix WSe2)
]


def construire_features_depuis_pics(pics, grille, masque_valide, fond, hauteur_si, excitation_nm=np.nan):
    f = {}
    f["n_pics_total"] = len(pics)
    principal = max(pics, key=lambda p: p["hauteur"], default=None)
    f["pic_principal_trouve"] = int(principal is not None)
    f["pic_principal_position"] = principal["position"] if principal else -1.0
    f["pic_principal_hauteur"] = principal["hauteur"] if principal else 0.0
    f["pic_principal_largeur"] = principal["largeur"] if principal else -1.0
    echelle = f["pic_principal_hauteur"] if f["pic_principal_hauteur"] > 0 else 0.0

    hauteurs = {}
    for nom, (a, b) in ZONES_FEATURES.items():
        m = (grille >= a) & (grille <= b)
        f[f"{nom}_mesuree"] = int(m.sum() > 0 and masque_valide[m].mean() >= 0.8)
        pic = _pic_max_zone(pics, (a, b))
        f[f"{nom}_pic_trouve"] = int(pic is not None)
        f[f"{nom}_position"] = pic["position"] if pic else -1.0
        f[f"{nom}_hauteur"] = pic["hauteur"] if pic else 0.0
        f[f"{nom}_largeur"] = pic["largeur"] if pic else -1.0
        f[f"{nom}_hauteur_relative"] = (pic["hauteur"] / echelle) if (pic and echelle > 0) else -1.0
        hauteurs[nom] = f[f"{nom}_hauteur"]

        if nom in ZONES_AVEC_DEUXIEME_PIC:
            second = _deuxieme_pic_zone(pics, (a, b), exclure=pic)
            f[f"{nom}_deuxieme_trouve"] = int(second is not None)
            f[f"{nom}_deuxieme_position"] = second["position"] if second else -1.0
            f[f"{nom}_deuxieme_hauteur"] = second["hauteur"] if second else 0.0
            f[f"{nom}_ecart_2pics"] = abs(pic["position"] - second["position"]) if (pic and second) else -1.0

    def ratio(a, b):
        if hauteurs[a] <= 0 or hauteurs[b] <= 0:
            return -1.0
        return hauteurs[a] / hauteurs[b]

    f["ratio_2d_g"] = ratio("bande_2d", "bande_g")
    f["ratio_d_g"] = ratio("bande_d", "bande_g")
    f["fraction_mesuree"] = float(masque_valide.mean())

    # hauteur du silicium (reference d'epaisseur, Q8/Q18/Q46) -- rapport, pas de valeur absolue
    f["silicium_trouve"] = int(hauteur_si > 0)
    f["ratio_principal_si"] = (echelle / hauteur_si) if hauteur_si > 0 and echelle > 0 else -1.0

    # forme du fond retire (photoluminescence, Q19/Q46) -- normalisee par le pic principal
    f["fond_pente"], f["fond_niveau_debut"], f["fond_niveau_fin"] = _features_fond(fond, grille, masque_valide, echelle)

    # longueur d'onde du laser (Q23/Q29/Q33/Q46 : les bandes du 2nd ordre se deplacent avec le laser)
    f["excitation_connue"] = int(np.isfinite(excitation_nm))
    f["excitation_nm"] = float(excitation_nm) if np.isfinite(excitation_nm) else -1.0

    return f


def generer_hbn_synthetique(n, feats_reference, rng):
    """Features h-BN synthetiques, fondees UNIQUEMENT sur les seuils de la fiche
    (pic 1330-1385, Gamma<20, sans G ni 2D, pas de second pic, fond plat -- aucune
    photoluminescence connue pour le h-BN dans la litterature) -- jamais sur le vrai
    echantillon h-BN, pour que le test sur celui-ci reste un vrai test de generalisation.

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
            "n_pics_total": int(n_pics), "pic_principal_trouve": 1,
            "pic_principal_position": position, "pic_principal_hauteur": hauteur, "pic_principal_largeur": largeur,
            "tmd_mesuree": 1, "tmd_pic_trouve": 0, "tmd_position": -1.0, "tmd_hauteur": 0.0, "tmd_largeur": -1.0, "tmd_hauteur_relative": -1.0,
            "tmd_deuxieme_trouve": 0, "tmd_deuxieme_position": -1.0, "tmd_deuxieme_hauteur": 0.0, "tmd_ecart_2pics": -1.0,
            "bande_d_mesuree": 1, "bande_d_pic_trouve": 1, "bande_d_position": position, "bande_d_hauteur": hauteur, "bande_d_largeur": largeur, "bande_d_hauteur_relative": 1.0,
            "bande_g_mesuree": 1, "bande_g_pic_trouve": 0, "bande_g_position": -1.0, "bande_g_hauteur": 0.0, "bande_g_largeur": -1.0, "bande_g_hauteur_relative": -1.0,
            "bande_2d_mesuree": 1, "bande_2d_pic_trouve": 0, "bande_2d_position": -1.0, "bande_2d_hauteur": 0.0, "bande_2d_largeur": -1.0, "bande_2d_hauteur_relative": -1.0,
            "bande_2d_deuxieme_trouve": 0, "bande_2d_deuxieme_position": -1.0, "bande_2d_deuxieme_hauteur": 0.0, "bande_2d_ecart_2pics": -1.0,
            "ratio_2d_g": -1.0, "ratio_d_g": -1.0, "fraction_mesuree": 1.0,
            "silicium_trouve": 0, "ratio_principal_si": -1.0,
            "fond_pente": 0.0, "fond_niveau_debut": 0.0, "fond_niveau_fin": 0.0,
            "excitation_connue": 0, "excitation_nm": -1.0,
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
        pics, g, masque_valide, _, fond, hauteur_si = preparer_spectre(s, GRILLE_COMMUNE)

        if retirer_substrat_seul:
            # substrat seul : aucun pic en dehors de la zone du silicium (512-530) et son voisinage immediat
            pics_hors_si = [p for p in pics if not (500 <= p["position"] <= 540)]
            if len(pics_hors_si) == 0:
                continue

        feats = construire_features_depuis_pics(pics, g, masque_valide, fond, hauteur_si, row.get("excitation_nm", np.nan))
        feats["famille_regle"], _ = regle_famille(pics, g, masque_valide)
        lignes_features.append(feats)
        gardees.append(i)

    feats_df = pd.DataFrame(lignes_features)
    meta_gardee = meta.loc[gardees].reset_index(drop=True)
    meta_gardee["famille_regle"] = feats_df.pop("famille_regle").to_numpy()
    return feats_df, meta_gardee


if False:  # (bloc de démonstration du script d origine)
    feats, meta = charger_data_stage()
    print(f"{len(meta)} spectres gardes sur {1713} (apres retrait substrat seul)")
    print(f"{feats.shape[1]} features : {list(feats.columns)}")
    print(meta["famille"].value_counts())
    print(f"echantillons distincts : {meta['echantillon'].nunique()}")
    print(meta.groupby("famille")["echantillon"].nunique())
