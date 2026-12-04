"""Règle de décision experte (Samia) -- copie conforme de scripts/regles_decision.py (branche samia).

Ne pas modifier ici sans reporter la modification dans le script d origine : predire() doit donner
exactement les mêmes résultats que ceux du rapport.
"""
"""Baseline experte : arbre de décision sur les pics (position, largeur Γ, hauteur I).

Aucun paramètre n'est appris sur nos données : tous les seuils viennent de la
littérature pour un laser à 532 nm. Pipeline : préparation (P1-P4) puis règles
dans l'ordre famille (F) -> matériau (M/C) -> couches (L) -> qualité (Q).
"""
import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d, maximum_filter1d
from scipy.signal import find_peaks, peak_widths

# ---------------------------------------------------------------- Préparation

POS_SILICIUM = 520.7
ZONE_SILICIUM_DETECTION = (505.0, 535.0)
ZONES_IGNOREES = [(512.0, 530.0), (930.0, 1000.0)]
SEUIL_COUVERTURE = 0.8


def _mad_sigma(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def retirer_rayons_cosmiques(spectre, fenetre=5, seuil_sigma=8.0, largeur_max=2):
    """P1 : point(s) isolé(s) (1-2 pts) dépassant 8 sigma de la médiane locale -> retiré (interpolé)."""
    n = len(spectre)
    if n < fenetre:
        return spectre.copy()
    med = median_filter(spectre, size=fenetre, mode="nearest")
    residu = spectre - med
    mad = median_filter(np.abs(residu), size=fenetre, mode="nearest")
    sigma = np.maximum(1.4826 * mad, 1e-12)
    anomalie = residu > seuil_sigma * sigma

    s = spectre.copy()
    idx = np.where(anomalie)[0]
    if len(idx) == 0:
        return s
    coupures = np.where(np.diff(idx) > 1)[0] + 1
    for grp in np.split(idx, coupures):
        if len(grp) <= largeur_max:
            i, j = grp[0], grp[-1] + 1
            lo, hi = max(0, i - 1), min(n - 1, j)
            s[i:j] = np.interp(np.arange(i, j), [lo, hi], [s[lo], s[hi]])
    return s


def calculer_fond(spectre, grille, fenetre_cm1=150.0):
    """Fond = minimum glissant (ouverture morphologique)."""
    pas = np.median(np.diff(grille))
    w = max(3, int(round(fenetre_cm1 / pas)))
    if w % 2 == 0:
        w += 1
    minima = minimum_filter1d(spectre, size=w, mode="nearest")
    return maximum_filter1d(minima, size=w, mode="nearest")  # lissage (ouverture)


def retirer_fond(spectre, grille, fenetre_cm1=150.0):
    """P2 : fond = minimum glissant (ouverture morphologique), toujours appliqué."""
    return spectre - calculer_fond(spectre, grille, fenetre_cm1)


def recaler_silicium(grille, spectre_corrige):
    """P4 : si un pic fin du silicium est vu entre 505 et 535, decale l'axe pour le mettre a 520.7.
    Retourne (decalage, hauteur_silicium) -- la hauteur sert de reference d'epaisseur (Q8/Q18/Q46 :
    rapport pic_matiere/pic_Si), 0.0 si aucun pic de silicium trouve."""
    m = (grille >= ZONE_SILICIUM_DETECTION[0]) & (grille <= ZONE_SILICIUM_DETECTION[1]) & np.isfinite(spectre_corrige)
    if m.sum() < 3:
        return 0.0, 0.0
    s, g = spectre_corrige[m], grille[m]
    s_ok = np.nan_to_num(s, nan=0.0)
    pics, props = find_peaks(s_ok, prominence=0.02 * max(s_ok.max(), 1e-9))
    if len(pics) == 0:
        return 0.0, 0.0
    i_best = pics[np.argmax(props["prominences"])]
    pas = np.median(np.diff(g))
    largeur = peak_widths(s_ok, [i_best], rel_height=0.5)[0][0] * pas
    if largeur > 10:  # pas un pic fin -> pas du silicium
        return 0.0, 0.0
    return POS_SILICIUM - float(g[i_best]), float(s_ok[i_best])


def zone_couverte(grille, masque_valide, zone, seuil=SEUIL_COUVERTURE):
    m = (grille >= zone[0]) & (grille <= zone[1])
    if m.sum() == 0:
        return False
    return masque_valide[m].mean() >= seuil


def detecter_pics(spectre, grille, sigma_bruit):
    """P3 : pic garde si hauteur > 5 sigma(bruit) ET > 5% du pic le plus haut."""
    masque_valide = np.isfinite(spectre)
    s = np.nan_to_num(spectre, nan=0.0)
    s[~masque_valide] = 0.0
    hmax = s.max() if masque_valide.any() else 0.0
    if hmax <= 0:
        return [], masque_valide
    seuil = max(5.0 * sigma_bruit, 0.05 * hmax)
    idx, props = find_peaks(s, height=seuil, distance=3)

    # on ignore les zones d'artefacts du silicium
    garde = np.ones(len(idx), dtype=bool)
    for a, b in ZONES_IGNOREES:
        garde &= ~((grille[idx] >= a) & (grille[idx] <= b))
    idx = idx[garde]
    if len(idx) == 0:
        return [], masque_valide

    pas = np.median(np.diff(grille))
    largeurs = peak_widths(s, idx, rel_height=0.5)[0] * pas
    pics = [
        {"position": float(grille[i]), "hauteur": float(s[i]), "largeur": float(l)}
        for i, l in zip(idx, largeurs)
    ]
    return pics, masque_valide


def preparer_spectre(spectre, grille):
    """Applique P1-P4 et retourne (pics, grille_recalee, masque_valide, hauteur_max, fond, hauteur_silicium)."""
    masque_valide = np.isfinite(spectre)
    fond = np.full(len(spectre), np.nan)
    if masque_valide.sum() < 20:
        return [], grille, masque_valide, 0.0, fond, 0.0

    s = spectre.copy()
    s[masque_valide] = retirer_rayons_cosmiques(spectre[masque_valide])
    fond[masque_valide] = calculer_fond(s[masque_valide], grille[masque_valide])
    s[masque_valide] = s[masque_valide] - fond[masque_valide]

    decalage, hauteur_si = recaler_silicium(grille, s)
    g = grille + decalage

    sigma_bruit = _mad_sigma(np.diff(s[masque_valide])) / np.sqrt(2) if masque_valide.sum() > 10 else 0.0
    pics, _ = detecter_pics(s, g, sigma_bruit)
    hmax = max([p["hauteur"] for p in pics], default=0.0)
    return pics, g, masque_valide, hmax, fond, hauteur_si


def _pic_max_zone(pics, zone, largeur_max=None):
    candidats = [p for p in pics if zone[0] <= p["position"] <= zone[1]
                 and (largeur_max is None or p["largeur"] < largeur_max)]
    if not candidats:
        return None
    return max(candidats, key=lambda p: p["hauteur"])


# ---------------------------------------------------------------------- Règles

def regle_famille(pics, grille, masque_valide):
    zones = {}

    g_pic = _pic_max_zone(pics, (1560, 1615), largeur_max=120)
    d2_pic = _pic_max_zone(pics, (2600, 2770))
    if g_pic or d2_pic:
        zones["carbone"] = max(p["hauteur"] for p in (g_pic, d2_pic) if p)

    bn_pic = _pic_max_zone(pics, (1330, 1385), largeur_max=20)
    if bn_pic and not g_pic and not d2_pic:
        zones["h-BN"] = bn_pic["hauteur"]

    tmd_pics = [p for p in pics if 200 <= p["position"] <= 460]
    if tmd_pics:
        zones["TMD"] = max(p["hauteur"] for p in tmd_pics)

    pics_tmd_max = zones.get("TMD", 0.0)
    autre_pics = [p for p in pics if (815 <= p["position"] <= 825) or (990 <= p["position"] <= 1000)]
    autre_pics = [p for p in autre_pics if p["hauteur"] > pics_tmd_max]
    if autre_pics:
        zones["autre"] = max(p["hauteur"] for p in autre_pics)

    if not pics or not zones:
        return "inconnu", False

    meilleure = max(zones, key=zones.get)
    tri = sorted(zones.values(), reverse=True)
    ambigu = len(tri) > 1 and tri[1] >= 0.8 * tri[0]
    return meilleure, ambigu


def regle_materiau_tmd(pics):
    e_pic = _pic_max_zone(pics, (370, 397), largeur_max=30)
    a1_pic = _pic_max_zone(pics, (398, 428), largeur_max=30)
    if e_pic and a1_pic:
        delta = a1_pic["position"] - e_pic["position"]
        if 15 <= delta <= 30:
            return "MoS2", delta

    a1_pic_large = _pic_max_zone(pics, (398, 428))
    bas_pic = _pic_max_zone(pics, (335, 365))
    if a1_pic_large and bas_pic:
        ecart = a1_pic_large["position"] - bas_pic["position"]
        if 50 <= ecart <= 80:
            return "WS2", None

    # Extension (hors fiche stricte) : au lieu de prendre "le pic le plus haut du spectre entier"
    # comme candidat seleniure (ce qui laisse un mode resonant quelconque usurper la place), on
    # compare explicitement le meilleur candidat de la zone seleniures (232-258) a celui de la
    # zone sulfures (398-428) ; l'hypothese seleniure n'est retenue que si elle n'est pas nettement
    # plus faible. Objectif : eviter que MoSe2/WSe2 soit classe S-TMD quand un pic secondaire,
    # amplifie par resonance, depasse en hauteur le vrai pic Se.
    pic_se = _pic_max_zone(pics, (232, 258))
    if pic_se and (not a1_pic_large or pic_se["hauteur"] >= 0.7 * a1_pic_large["hauteur"]):
        proche_282 = _pic_max_zone(pics, (282, 292))
        if pic_se["position"] < 246 or proche_282:
            return "MoSe2", None
        proche_287 = _pic_max_zone([p for p in pics if p is not pic_se], (280, 294))
        if not proche_287:
            return "WSe2", None

    if a1_pic_large and not bas_pic:
        return ("MoS2" if a1_pic_large["position"] < 413 else "WS2"), None

    return "inconnu", None


def regle_materiau_carbone(pics, masque_valide, grille):
    if not zone_couverte(grille, masque_valide, (2600, 2770)):
        return "indetermine"

    g_pic = _pic_max_zone(pics, (1560, 1615))
    d2_pic = _pic_max_zone(pics, (2600, 2770))
    h_g = g_pic["hauteur"] if g_pic else 0.0
    h_2d = d2_pic["hauteur"] if d2_pic else 0.0

    if h_g > 0 and g_pic["largeur"] > 50 and (h_2d / h_g) < 0.3:
        return "oxyde de graphene"
    if h_g > 0 and d2_pic and d2_pic["largeur"] < 40 and (h_2d / h_g) > 1.2:
        return "graphene"
    return "graphite"


def regle_couches(famille, materiau, pics):
    if famille == "h-BN":
        return "incertain"
    if materiau == "MoS2":
        e_pic = _pic_max_zone(pics, (370, 397), largeur_max=30)
        a1_pic = _pic_max_zone(pics, (398, 428), largeur_max=30)
        if not (e_pic and a1_pic):
            return "indetermine"
        delta = a1_pic["position"] - e_pic["position"]
        if delta < 20.25:
            return "1L"
        if delta < 22.75:
            return "2L"
        if delta < 24.5:
            return "3-4L"
        return "massif"
    if materiau == "WS2":
        a1_pic = _pic_max_zone(pics, (398, 428))
        bas_pic = _pic_max_zone(pics, (335, 365))
        if not (a1_pic and bas_pic):
            return "indetermine"
        return "1L" if bas_pic["hauteur"] > 2 * a1_pic["hauteur"] else ">=2L"
    if materiau == "MoSe2":
        return ">=2L" if _pic_max_zone(pics, (348, 358)) else "1L"
    if materiau == "WSe2":
        return ">=2L" if _pic_max_zone(pics, (303, 313)) else "1L"
    return "indetermine"


def regle_qualite_carbone(pics):
    g_pic = _pic_max_zone(pics, (1560, 1615))
    d_pic = _pic_max_zone(pics, (1330, 1385))
    if not d_pic or not g_pic or g_pic["hauteur"] <= 0:
        return "bonne"
    ratio = d_pic["hauteur"] / g_pic["hauteur"]
    if ratio < 0.1:
        return "bonne"
    if ratio < 1.0:
        return "defauts moderes"
    return "tres desordonne"


def classifier_spectre(spectre, grille):
    pics, g, masque_valide, _, _, _ = preparer_spectre(spectre, grille)
    famille, ambigu = regle_famille(pics, g, masque_valide)

    materiau, couches, qualite = "n/a", "n/a", "n/a"
    if famille == "TMD":
        materiau, _ = regle_materiau_tmd(pics)
        couches = regle_couches(famille, materiau, pics)
    elif famille == "carbone":
        materiau = regle_materiau_carbone(pics, masque_valide, g)
        qualite = regle_qualite_carbone(pics)
    elif famille == "h-BN":
        couches = regle_couches(famille, materiau, pics)

    return {
        "famille": famille, "ambigu": ambigu, "materiau": materiau,
        "couches": couches, "qualite": qualite, "n_pics": len(pics),
    }
