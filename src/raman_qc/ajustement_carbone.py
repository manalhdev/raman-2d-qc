"""Ajustement des pics D, G, D′, 2D du carbone (Tasnim) : copie exacte de scripts/ajustement_pics_carbone.py.

Ne pas modifier ce fichier directement : changer d'abord le script de Tasnim, puis le recopier ici
(``tests/test_ajustement_carbone.py`` vérifie que les deux copies restent identiques).
"""

# ---- copie de scripts/ajustement_pics_carbone.py ----
"""
Ajustement des pics D, G, D' et 2D d'un spectre Raman de carbone par des lorentziennes.
Projet PI² n°156 (ESILV) - partie « qualité et pureté du carbone ».

Utilisation rapide :
    python ajustement_pics_carbone.py mon_spectre.csv            # csv à 2 colonnes : cm-1, intensité
    python ajustement_pics_carbone.py mon_spectre.csv --laser 514 --figure fit.png

Dans un autre script :
    from ajustement_pics_carbone import ajuster_spectre
    res = ajuster_spectre(x, y, laser_nm=532)
    print(res["ID_IG"], res["FWHM_G"], res["diagnostic"])

Méthode (choix expliqués dans la fiche de seuils) :
  1. On garde deux zones : 1000-1800 cm-1 (D, G, D') et 2400-3300 cm-1 (2D, D+D', 2D').
  2. Ligne de base : droite / polynôme d'ordre 1 ajusté sur les bords de chaque zone (méthode simple,
     on évite l'ALS ici car elle « mange » les bandes très larges de l'oxyde de graphène).
  3. Zone 1 : on ajuste 2 modèles et on garde celui qui a le meilleur BIC :
        - modèle « graphène » : D + G + D' (3 lorentziennes)
        - modèle « désordonné » : D + G + D' + D'' (~1500) + D* (~1200) (5 bandes, pour GO / carbone amorphe,
          cf. Sadezky 2005, Claramunt 2015). D'' et D* sont des gaussiennes comme dans Sadezky.
  4. Zone 2 : 2D avec 1 lorentzienne (graphène monocouche) ou 2 (graphite : 2D1 + 2D2), BIC encore.
  5. Intensité = hauteur du pic (comme Eckmann 2012 et Cançado 2011). On donne aussi les aires.
  6. Un pic est dit « détecté » si sa hauteur > 3 x le bruit (écart-type des résidus).
"""
import argparse
import warnings

import numpy as np
from scipy.optimize import curve_fit



# ---------------------------------------------------------------- formes de raies
def lorentz(x, h, x0, w):
    """Lorentzienne de hauteur h, centre x0, largeur à mi-hauteur w."""
    return h / (1 + ((x - x0) / (w / 2)) ** 2)


def gauss(x, h, x0, w):
    return h * np.exp(-4 * np.log(2) * ((x - x0) / w) ** 2)


def aire(forme, h, w):
    return h * w * np.pi / 2 if forme == "L" else h * w * np.sqrt(np.pi / (4 * np.log(2)))


# ---------------------------------------------------------------- modèles des pics
# nom : (forme, centre de départ, centre min, centre max, largeur départ, largeur min, largeur max)
PICS_ZONE1_GRAPHENE = {
    "D":  ("L", 1350, 1310, 1390, 20, 4, 100),
    "G":  ("L", 1585, 1560, 1615, 15, 4, 150),
    "D'": ("L", 1620, 1608, 1635, 10, 4, 60),
}
PICS_ZONE1_DESORDRE = {
    **PICS_ZONE1_GRAPHENE,
    "D":  ("L", 1350, 1300, 1400, 60, 4, 250),  # D très large possible dans le GO / carbone amorphe
    "D''": ("G", 1500, 1450, 1550, 100, 30, 250),
    "D*":  ("G", 1200, 1120, 1280, 100, 30, 250),
}
PICS_ZONE2_SIMPLE = {
    "2D": ("L", 2690, 2600, 2760, 30, 15, 150),
    "D+D'": ("L", 2940, 2900, 2980, 60, 10, 250),
}
PICS_ZONE2_DOUBLE = {
    "2D1": ("L", 2680, 2600, 2720, 35, 15, 120),
    "2D2": ("L", 2720, 2690, 2760, 35, 15, 120),
    "D+D'": ("L", 2940, 2900, 2980, 60, 10, 250),
}


def _construire(pics):
    noms = list(pics)

    def modele(x, *p):
        y = np.zeros_like(x, dtype=float)
        for i, n in enumerate(noms):
            f = lorentz if pics[n][0] == "L" else gauss
            y += f(x, p[3 * i], p[3 * i + 1], p[3 * i + 2])
        return y

    return noms, modele


def _ligne_de_base(x, y, bords):
    """Droite ajustée sur les points des fenêtres « sans pic » (bords = liste de (min, max))."""
    m = np.zeros_like(x, dtype=bool)
    for a, b in bords:
        m |= (x >= a) & (x <= b)
    if m.sum() < 5:  # zone pas assez couverte : on prend les 5 % de points les plus bas
        m = y <= np.percentile(y, 5)
    p = np.polyfit(x[m], y[m], 1)
    return np.polyval(p, x)


def _ajuster_zone(x, y, pics):
    noms, modele = _construire(pics)
    hmax = max(y.max(), 1e-12)
    p0, bas, haut = [], [], []
    for n in noms:
        forme, c, cmin, cmax, w, wmin, wmax = pics[n]
        # hauteur de départ = signal près du centre attendu
        proche = np.abs(x - c) < 15
        h0 = max(y[proche].max() if proche.any() else 0.1 * hmax, 0.01 * hmax)
        p0 += [h0, c, w]
        bas += [0, cmin, wmin]
        haut += [2 * hmax, cmax, wmax]
    try:
        # on coupe les avertissements seulement pendant le fit (pas dans tout le programme)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(modele, x, y, p0=p0, bounds=(bas, haut), maxfev=20000)
    except Exception:
        return None
    resid = y - modele(x, *p)
    n, k = len(x), len(p)
    rss = float(np.sum(resid ** 2))
    bic = n * np.log(rss / n + 1e-30) + k * np.log(n)
    bruit = float(np.std(resid))
    out = {"noms": noms, "params": p, "modele": modele, "bic": bic, "bruit": bruit,
           "r2": 1 - rss / max(np.sum((y - y.mean()) ** 2), 1e-30), "pics": pics}
    return out


def _lire_pics(fit, prefixe=""):
    d = {}
    for i, n in enumerate(fit["noms"]):
        h, x0, w = fit["params"][3 * i: 3 * i + 3]
        forme = fit["pics"][n][0]
        d[n] = {"pos": x0, "fwhm": w, "h": h, "aire": aire(forme, h, w),
                "detecte": bool(h > 3 * fit["bruit"])}
    return d


# ---------------------------------------------------------------- formules de la littérature
def LD_cancado2011(id_ig, laser_nm):
    """Distance moyenne entre défauts ponctuels (nm), Cançado et al. 2011, valable si LD > 10 nm (stade 1)."""
    if not id_ig or id_ig <= 0:
        return np.nan
    return float(np.sqrt(1.8e-9 * laser_nm ** 4 / id_ig))


def La_cancado2006(id_ig, laser_nm):
    """Taille des cristallites (nm) du nanographite, Cançado et al. 2006 (relation de Tuinstra-Koenig généralisée)."""
    if not id_ig or id_ig <= 0:
        return np.nan
    return float(2.4e-10 * laser_nm ** 4 / id_ig)


def diagnostic(r):
    """Classement simple à partir des seuils de la fiche (voir Fiche_Seuils_Carbone)."""
    if not r["G_detecte"]:
        return "pas de carbone graphitique détecté"
    idig, fg, f2d = r["ID_IG"], r["FWHM_G"], r["FWHM_2D"]
    if fg > 30 and idig > 0.5:
        return "stade 2 / très désordonné (nanocristallin, GO, amorphe)"
    if not r.get("2D_detecte", False) or np.isnan(f2d):
        couches = "nombre de couches inconnu"
    elif f2d <= 45 and r["modele_zone2"] != "2 composantes" or f2d <= 40:
        couches = "monocouche"
    else:
        couches = "multicouche / graphite"
    if idig < 0.1:
        return f"peu défectueux, {couches}"
    return f"défectueux stade 1, {couches}"


def type_defaut_eckmann(id_idp):
    """Type de défaut dominant d'après I(D)/I(D') (Eckmann et al. 2012), seulement au stade 1."""
    if np.isnan(id_idp):
        return ""
    if id_idp >= 10:
        return "sp3 (~13)"
    if id_idp >= 5:
        return "lacunes (~7)"
    if id_idp >= 3:
        return "joints de grains / bords (~3,5)"
    # sous ~3 on sort de la plage d'Eckmann : le D' est sûrement surestimé (collé au G)
    return "hors plage (D' probablement surestimé)"


# ---------------------------------------------------------------- fonction principale
def ajuster_spectre(x, y, laser_nm=532.0, materiau=None):
    """Ajuste D, G, D', 2D (+ D'', D* si besoin). Renvoie un dict de grandeurs + les fits (clé '_fits').

    materiau : "graphène" ou "graphite" si on le connaît. Sert à choisir la bonne formule :
    L_D (distance entre défauts) pour le graphène, L_a (taille des cristallites) pour le graphite.
    Si None, on décide avec la forme du 2D (2 composantes = graphite / multicouche)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ordre = np.argsort(x)
    x, y = x[ordre], y[ordre]
    res = {"laser_nm": laser_nm}

    # ---- zone 1 : D, G, D'
    m1 = (x >= 1000) & (x <= 1800)
    fits = {}
    if m1.sum() > 30:
        x1 = x[m1]
        b1 = _ligne_de_base(x, y, [(1080, 1150), (1720, 1800)])[m1]
        y1 = y[m1] - b1
        f_a = _ajuster_zone(x1, y1, PICS_ZONE1_GRAPHENE)
        f_b = _ajuster_zone(x1, y1, PICS_ZONE1_DESORDRE)
        # le modèle à 5 bandes doit gagner nettement (BIC plus bas de 10) ET le D doit être fort
        # (I(D)/I(G) > 0,3 avec le modèle simple) : sinon il sert juste à boucher une épaule du G.
        d_fort = False
        if f_a is not None:
            pa = _lire_pics(f_a)
            d_fort = pa["D"]["h"] > 0.3 * max(pa["G"]["h"], 1e-12)
        if d_fort and f_b is not None and (f_a is None or f_b["bic"] < f_a["bic"] - 10):
            f1, res["modele_zone1"] = f_b, "désordonné"
        else:
            f1, res["modele_zone1"] = f_a, "graphène"
        if f1 is not None:
            fits["zone1"] = (x1, y1, b1, f1)
            p1 = _lire_pics(f1)
            for n in ["D", "G", "D'", "D''", "D*"]:
                if n in p1:
                    for k in ["pos", "fwhm", "h", "aire"]:
                        res[f"{'POS' if k == 'pos' else k.upper()}_{n}"] = p1[n][k]
                    res[f"{n}_detecte"] = p1[n]["detecte"]
            res["bruit_zone1"] = f1["bruit"]
            res["R2_zone1"] = f1["r2"]

    # ---- zone 2 : 2D
    m2 = (x >= 2400) & (x <= 3300)
    if m2.sum() > 30:
        x2 = x[m2]
        b2 = _ligne_de_base(x, y, [(2400, 2470), (3050, 3300)])[m2]
        y2 = y[m2] - b2
        f_a = _ajuster_zone(x2, y2, PICS_ZONE2_SIMPLE)
        f_b = _ajuster_zone(x2, y2, PICS_ZONE2_DOUBLE)
        # 2 composantes seulement si le 2D est bien au-dessus du bruit (sinon on ajuste du bruit)
        snr_2d = _lire_pics(f_a)["2D"]["h"] / max(f_a["bruit"], 1e-12) if f_a is not None else 0
        if snr_2d > 10 and f_b is not None and (f_a is None or f_b["bic"] < f_a["bic"] - 10):
            f2, res["modele_zone2"] = f_b, "2 composantes"
        else:
            f2, res["modele_zone2"] = f_a, "1 lorentzienne"
        if f2 is not None:
            fits["zone2"] = (x2, y2, b2, f2)
            p2 = _lire_pics(f2)
            res["bruit_zone2"] = f2["bruit"]
            res["R2_zone2"] = f2["r2"]
            # pour les comparaisons on garde aussi une lecture « 1 lorentzienne » du 2D
            fs = _lire_pics(f_a) if f_a is not None else None
            if fs:
                res["POS_2D"], res["FWHM_2D"], res["H_2D"] = fs["2D"]["pos"], fs["2D"]["fwhm"], fs["2D"]["h"]
                res["AIRE_2D"] = fs["2D"]["aire"]
                res["2D_detecte"] = bool(fs["2D"]["h"] > 3 * f_a["bruit"])
            if "2D1" in p2:
                res["POS_2D1"], res["POS_2D2"] = p2["2D1"]["pos"], p2["2D2"]["pos"]
                res["H_2D2_sur_2D1"] = p2["2D2"]["h"] / max(p2["2D1"]["h"], 1e-12)
            res["H_D+D'"] = p2["D+D'"]["h"]
            res["POS_D+D'"] = p2["D+D'"]["pos"]
            res["D+D'_detecte"] = p2["D+D'"]["detecte"]

    res.setdefault("modele_zone2", "")
    # ---- rapports d'intensité (hauteurs)
    hG = res.get("H_G", np.nan)
    res["G_detecte"] = bool(res.get("G_detecte", False))
    ok = lambda n: res.get(f"{n}_detecte", False)
    res["ID_IG"] = res.get("H_D", np.nan) / hG if ok("G") else np.nan
    res["AD_AG"] = res.get("AIRE_D", np.nan) / res.get("AIRE_G", np.nan) if ok("G") else np.nan
    if ok("G") and not ok("D"):
        res["ID_IG"] = 0.0  # D sous le bruit : on note 0 (borne haute = 3 x bruit / H_G)
        res["AD_AG"] = 0.0
    # 2D trop large (borne du fit atteinte) = pas un vrai pic 2D, juste une bosse (cas du GO)
    if res.get("FWHM_2D", 0) >= 149:
        res["2D_detecte"] = False
    res["I2D_IG"] = res.get("H_2D", np.nan) / hG if ok("G") and ok("2D") else np.nan
    res["ID_IDp_brut"] = res["H_D"] / res["H_D'"] if ok("D") and ok("D'") else np.nan
    for k in ["FWHM_G", "FWHM_2D", "FWHM_D"]:
        res.setdefault(k, np.nan)

    # ---- grandeurs dérivées (seulement dans leur domaine de validité)
    stade1 = ok("G") and res["FWHM_G"] < 30 and res["modele_zone1"] == "graphène"
    if materiau is not None:
        type_graphite = "graphite" in materiau.lower()
    else:
        type_graphite = res["modele_zone2"] == "2 composantes"
    calc = stade1 and ok("D") and res["ID_IG"] > 0
    res["LD_nm"] = LD_cancado2011(res["ID_IG"], laser_nm) if calc and not type_graphite else np.nan
    if not np.isnan(res["LD_nm"]) and res["LD_nm"] < 10:
        res["LD_nm"] = np.nan  # hors domaine de validité de la formule
    res["La_nm"] = La_cancado2006(res["ID_IG"], laser_nm) if calc and type_graphite else np.nan
    # Eckmann 2012 n'est valable qu'au stade 1 (faible densité de défauts)
    res["ID_IDp"] = res["ID_IDp_brut"] if stade1 and res["ID_IG"] < 3 else np.nan
    res["type_defaut_Eckmann"] = type_defaut_eckmann(res["ID_IDp"])
    # Résidus de PMMA / hydrocarbures : bande C-H vers 2930-2960 cm-1 alors que le D est faible.
    # (si le D est fort, la bosse à ~2940 est le D+D' du carbone lui-même, pas un résidu)
    res["suspicion_PMMA"] = bool(ok("G") and res.get("D+D'_detecte", False) and res["ID_IG"] < 0.3
                                 and 2920 <= res.get("POS_D+D'", 0) <= 2975)
    res["diagnostic"] = diagnostic(res)
    if not ok("G"):
        for k in list(res):
            if k.startswith(("POS_", "FWHM_", "H_", "AIRE_")) or k in ("ID_IG", "AD_AG", "I2D_IG", "ID_IDp",
                                                                      "ID_IDp_brut", "LD_nm", "La_nm"):
                res[k] = np.nan
        res["type_defaut_Eckmann"] = ""
    res["_fits"] = fits
    return res


def tracer_ajustement(res, titre="", chemin=None, ax=None):
    """Figure : spectre (ligne de base retirée), somme des pics et chaque pic, pour les 2 zones."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    couleurs = {"D": "#2a78d6", "G": "#eb6834", "D'": "#1baf7a", "D''": "#eda100", "D*": "#e87ba4",
                "2D": "#2a78d6", "2D1": "#2a78d6", "2D2": "#1baf7a", "D+D'": "#eda100"}
    fits = res["_fits"]
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    else:
        fig = ax[0].figure
    for a, zone in zip(ax, ["zone1", "zone2"]):
        if zone not in fits:
            a.text(0.5, 0.5, "zone non mesurée", ha="center", transform=a.transAxes)
            continue
        x, y, b, f = fits[zone]
        a.plot(x, y, color="#9a9994", lw=1, label="mesure (fond retiré)")
        a.plot(x, f["modele"](x, *f["params"]), color="#0b0b0b", lw=1.4, label="somme des pics")
        for i, n in enumerate(f["noms"]):
            h, x0, w = f["params"][3 * i: 3 * i + 3]
            g = lorentz if f["pics"][n][0] == "L" else gauss
            a.fill_between(x, g(x, h, x0, w), color=couleurs.get(n, "#52514e"), alpha=0.35,
                           label=f"{n} ({x0:.0f} cm⁻¹)")
        a.set_xlabel("Nombre d'onde (cm⁻¹)")
        a.set_ylabel("Intensité (u.a.)")
        a.legend(fontsize=7.5, frameon=False)
    ax[0].set_title(titre or "Ajustement lorentzien", loc="left", fontsize=11, fontweight="bold")
    txt = f"I(D)/I(G) = {res['ID_IG']:.2f}   FWHM(G) = {res['FWHM_G']:.0f} cm⁻¹   I(2D)/I(G) = {res['I2D_IG']:.2f}"
    ax[1].set_title(txt, loc="right", fontsize=8.5)
    fig.tight_layout()
    if chemin:
        fig.savefig(chemin, dpi=200)
        plt.close(fig)
    return fig


def lire_spectre(chemin):
    """Lit un fichier 2 colonnes (csv, txt, séparateur virgule / tab / espace, lignes '#' ignorées)."""
    xs, ys = [], []
    with open(chemin, encoding="utf-8", errors="ignore") as f:
        for ligne in f:
            ligne = ligne.strip().replace(";", ",").replace("\t", ",")
            if not ligne or ligne[0] in "#a-zA-Z":
                continue
            morceaux = [m for m in ligne.replace(" ", ",").split(",") if m]
            try:
                xs.append(float(morceaux[0])); ys.append(float(morceaux[1]))
            except (ValueError, IndexError):
                continue
    return np.array(xs), np.array(ys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ajustement D, G, D', 2D d'un spectre Raman de carbone")
    ap.add_argument("fichier")
    ap.add_argument("--laser", type=float, default=532.0, help="longueur d'onde du laser en nm (défaut 532)")
    ap.add_argument("--figure", default=None, help="chemin d'une image png de l'ajustement")
    a = ap.parse_args()
    x, y = lire_spectre(a.fichier)
    r = ajuster_spectre(x, y, a.laser)
    for k in ["POS_D", "POS_G", "FWHM_G", "POS_2D", "FWHM_2D", "ID_IG", "AD_AG", "I2D_IG", "ID_IDp",
              "LD_nm", "La_nm", "modele_zone1", "modele_zone2", "type_defaut_Eckmann", "diagnostic"]:
        v = r.get(k, "")
        print(f"{k:22s} {v:.2f}" if isinstance(v, float) else f"{k:22s} {v}")
    if a.figure:
        tracer_ajustement(r, a.fichier.split("/")[-1], a.figure)
