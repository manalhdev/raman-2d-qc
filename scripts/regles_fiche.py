"""Règles de décision de la fiche d'avancement du 01/12/2026 (page 2), recodées telles qu'écrites.

But : pouvoir tester la référence « à la physique » sur les spectres du dépôt et la comparer à d'autres
méthodes. Ce n'est pas le regles.py de l'équipe (non disponible) : les détails non écrits dans la fiche
(lissage, estimation du bruit, mesure de Γ) sont des choix raisonnables, signalés par « choix : ».
"""
import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter


# ---------------------------------------------------------------- préparation (P1-P4)
def preparer(x, y):
    """x en cm-1 (pas quelconque), y intensité. Renvoie x, y propre (pas de 1 cm-1), bruit σ."""
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 80)  # choix : on coupe la raie laser (0 cm-1) et le filtre
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    x, y = x[o], y[o]
    g = np.arange(np.ceil(x[0]), np.floor(x[-1]) + 1)
    y = np.interp(g, x, y)
    x = g
    # P1 rayons cosmiques : > 8σ au-dessus de la médiane locale (pics de 1-2 points)
    med = median_filter(y, 7)
    r = y - med
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
    cos = r > 8 * s
    y = np.where(cos, med, y)
    # P2 fond : minimum glissant (choix : fenêtre 150 cm-1 puis lissage)
    fond = uniform_filter1d(minimum_filter1d(y, 151), 151)
    y = y - fond
    # bruit : écart-type robuste du résidu après lissage (choix)
    lisse = savgol_filter(y, 11, 3) if len(y) > 11 else y
    d = y - lisse
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
    return x, lisse, sigma


def mesurer_pics(x, y, sigma):
    """P3 : pics > 5σ et > 5 % du plus haut. Renvoie liste de (position, Γ, hauteur)."""
    if y.max() <= 0:
        return []
    pk, pr = find_peaks(y, prominence=5 * sigma)
    pk = pk[y[pk] > 0.05 * y.max()]
    pk = pk[y[pk] > 5 * sigma]
    if len(pk) == 0:
        return []
    w = peak_widths(y, pk, rel_height=0.5)[0]  # FWHM en points = cm-1
    return [(float(x[p]), float(wi), float(y[p])) for p, wi in zip(pk, w)]


def calibrer_si(pics):
    """P4 : pic fin du silicium entre 505 et 535 -> on recale à 520,7 et on ignore 512-530 / 930-1000."""
    si = [p for p in pics if 505 <= p[0] <= 535 and p[1] < 15]
    if not si:
        return pics, 0.0
    d = 520.7 - max(si, key=lambda p: p[2])[0]
    out = [(p + d, g, h) for p, g, h in pics]
    out = [p for p in out if not (512 <= p[0] <= 530 or 930 <= p[0] <= 1000)]
    return out, d


def _dans(pics, a, b, gmax=None):
    r = [p for p in pics if a <= p[0] <= b and (gmax is None or p[1] < gmax)]
    return max(r, key=lambda p: p[2]) if r else None


# ---------------------------------------------------------------- décision
def classer(x, y, calibrer=True):
    """Renvoie dict(famille, materiau, couches, qualite, raison)."""
    x, y, sigma = preparer(np.asarray(x, float), np.asarray(y, float))
    pics = mesurer_pics(x, y, sigma)
    if calibrer:
        pics, _ = calibrer_si(pics)
    lo, hi = x[0], x[-1]
    out = dict(famille="inconnu", materiau="inconnu", couches="", qualite="", n_pics=len(pics))
    if not pics:
        return out

    # ---- famille
    G = _dans(pics, 1560, 1615, 120)
    D2 = _dans(pics, 2600, 2770)
    zones = {}
    if G or D2:
        zones["carbone"] = max(p[2] for p in (G, D2) if p)
    bn = _dans(pics, 1330, 1385, 20)
    if bn and not G and not D2:
        zones["h-BN"] = bn[2]
    tmd = [p for p in pics if 200 <= p[0] <= 460]
    if tmd:
        zones["TMD"] = max(p[2] for p in tmd)
    m820, m995 = _dans(pics, 800, 840), _dans(pics, 980, 1010)
    if m820 and m995 and min(m820[2], m995[2]) > zones.get("TMD", 0):
        zones["autre"] = max(m820[2], m995[2])
    if not zones:
        return out
    fam = max(zones, key=zones.get)  # F5
    out["famille"] = fam

    # ---- matériau
    if fam == "TMD":
        E = _dans(pics, 370, 397, 30)
        A = _dans(pics, 398, 428, 30)
        p350 = _dans(pics, 335, 365)
        princ = max(tmd, key=lambda p: p[2])
        mat = "inconnu"
        if E and A and 15 <= A[0] - E[0] <= 30:                       # M1
            mat = "MoS2"
        elif A and p350 and 50 <= A[0] - p350[0] <= 80:              # M2
            mat = "WS2"
        elif A and not p350 and lo > 335:                            # M3
            mat = "MoS2" if A[0] < 413 else "WS2"
        elif 232 <= princ[0] <= 258 and (princ[0] < 246 or _dans(pics, 282, 292)):   # M4
            mat = "MoSe2"
        elif 246 <= princ[0] <= 258 and not _dans(pics, 282, 292):  # M5
            mat = "WSe2"
        out["materiau"] = mat
        if mat == "MoS2":                                            # L1
            d = A[0] - E[0] if E else np.nan
            out["couches"] = ("1L" if d < 20.25 else "2L" if d < 22.75 else "3-4L" if d < 24.5 else "massif") if E else ""
        elif mat == "WS2" and A and p350:                            # L2
            out["couches"] = "1L" if p350[2] > 2 * A[2] else ">=2L"
        elif mat == "MoSe2":                                         # L3
            out["couches"] = ">=2L" if _dans(pics, 348, 358) else "1L"
        elif mat == "WSe2":                                          # L4
            out["couches"] = ">=2L" if _dans(pics, 303, 313) else "1L"
    elif fam == "carbone":
        if hi < 2600:                                                # C1
            out["materiau"] = "carbone indetermine"
        else:
            Gp = G or (0, 0, 1e-12)
            Dp = D2 or (0, 999, 0)
            r2 = Dp[2] / Gp[2]
            if Gp[1] > 50 and r2 < 0.3:
                out["materiau"] = "oxyde de graphene"                # C2
            elif Dp[1] < 40 and r2 > 1.2:
                out["materiau"] = "graphene"                         # C3
            else:
                out["materiau"] = "graphite"                         # C4
        Db = _dans(pics, 1330, 1385)
        idig = (Db[2] / G[2]) if (Db and G) else 0.0
        out["ID_IG"] = idig
        out["qualite"] = "bonne" if idig < 0.1 else "defauts moderes" if idig < 1 else "tres desordonne"
    elif fam == "h-BN":
        out["materiau"] = "h-BN"
        out["couches"] = "incertain"
    elif fam == "autre":
        out["materiau"] = "MoO3"
    return out
