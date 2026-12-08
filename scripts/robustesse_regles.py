"""Tests de robustesse (étape 5 du sujet) : règles de la fiche vs empreintes vs hybride,
sur les 7 spectres réels à 532 nm du v3 (RRUFF + Mendeley), soumis à des perturbations contrôlées."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
import regles_fiche as RF, empreintes as EM

d = pd.read_csv("data/v3/etiquettes_reels.csv"); z = np.load("data/v3/spectres_reels.npz")
X, g = z["X"], z["grid"]
idx = d.index[d.excitation_nm == 532].tolist()

def hybride(x, y):
    a, b = RF.classer(x, y), EM.classer(x, y)
    if a["materiau"] == "inconnu":
        return b["materiau"], False
    return a["materiau"], a["materiau"] == b["materiau"]

def perturber(y, kind, v, rng):
    ok = np.isfinite(y); x = g[ok].astype(float); y = y[ok].copy()
    y = y - np.percentile(y, 1); y /= y.max()
    if kind == "decalage": x = x + v
    elif kind == "bruit":  y = y + rng.normal(0, 1 / v, len(y))          # v = SNR du pic principal
    elif kind == "fond":   y = y + v * np.exp(-(x - x[0]) / 1500)        # fluorescence, v x le pic principal
    elif kind == "elargir": y = gaussian_filter1d(y, v / 2.355)          # résolution plus faible (FWHM ajoutée)
    elif kind == "fenetre":
        a, b = v; m = (x >= a) & (x <= b); x, y = x[m], y[m]
    return x, y

essais = [("aucune", 0)] + [("decalage", v) for v in (-15, -10, -5, 5, 10, 15)] \
    + [("bruit", v) for v in (100, 30, 10, 5)] + [("fond", v) for v in (2, 10)] \
    + [("elargir", v) for v in (8, 20)] \
    + [("fenetre", w) for w in ((376, 452), (300, 480), (1000, 2000), (100, 1800))]
rng = np.random.default_rng(0)
rows = []
for kind, v in essais:
    n_rep = 10 if kind == "bruit" else 1
    for i in idx:
        for _ in range(n_rep):
            x, y = perturber(X[i], kind, v, rng)
            fam = d.famille[i]
            if kind == "fenetre" and ((fam == "TMD") != (v[1] < 1000)):
                continue  # fenêtres TMD pour les TMD, fenêtres carbone pour le carbone
            vrai = d.materiau[i]
            ra = RF.classer(x, y)["materiau"]; rb = EM.classer(x, y)["materiau"]; rh, accord = hybride(x, y)
            ok = lambda p: p == vrai or (vrai == "graphite" and p == "carbone indetermine" and kind == "fenetre")
            rows.append(dict(perturbation=kind, valeur=str(v), vrai=vrai,
                             regles=ok(ra), regles_inconnu=ra in ("inconnu",),
                             empreintes=ok(rb), empreintes_inconnu=rb == "inconnu",
                             hybride=ok(rh), hybride_accord=accord))
R = pd.DataFrame(rows)
T = R.groupby(["perturbation", "valeur"], sort=False)[["regles", "empreintes", "hybride", "regles_inconnu", "empreintes_inconnu"]].mean().round(2)
os.makedirs("resultats/regles", exist_ok=True)
T.to_csv("resultats/regles/robustesse_532nm.csv")
print(T.to_string())
