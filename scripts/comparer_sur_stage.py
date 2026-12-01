"""Compare, sur les spectres réels de data/stage, la règle de décision et des alternatives.

Méthodes :
  regles      : regles_fiche.py (règles de la fiche du 01/12, recodées)
  empreintes  : empreintes.py (reconnaissance par liste de pics, décalage global autorisé)
  hybride     : règles ; si « inconnu » -> empreintes ; désaccord signalé « à vérifier »
  rf_pics     : Random Forest sur des variables physiques (scores d'empreinte, Δ MoS2, I2D/IG, ΓG...)
  knn_cos     : 1 plus proche voisin (cosinus) sur le spectre prétraité, moyenné par blocs de 4 cm-1

Les méthodes apprises (rf_pics, knn_cos) sont évaluées en validation GROUPÉE PAR ÉCHANTILLON (jamais deux
spectres du même échantillon de part et d'autre), et aussi en « source laissée de côté » (plus dur, plus honnête :
un nouveau labo / appareil). Les règles et empreintes n'apprennent rien : un seul passage.

Usage :
  python scripts/comparer_sur_stage.py data/stage            # écrit resultats/regles/comparaison_stage*.csv
Colonnes attendues dans metadata.csv (adapter COLONNES si les noms diffèrent) : identifiant, source, materiau,
echantillon ; fichiers spectres/<source>/<identifiant>.csv avec colonnes shift_cm1, intensite.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

import empreintes as EM
import regles_fiche as RF

COLONNES = dict(id="identifiant", source="source", materiau="materiau", echantillon="echantillon")
GRILLE = np.arange(100, 3001, 4.0)


def charger_stage(dossier):
    m = pd.read_csv(os.path.join(dossier, "metadata.csv"))
    xs, ys = [], []
    for _, r in m.iterrows():
        f = os.path.join(dossier, "spectres", str(r[COLONNES["source"]]), f"{r[COLONNES['id']]}.csv")
        s = pd.read_csv(f)
        xs.append(s.iloc[:, 0].to_numpy(float))
        ys.append(s.iloc[:, 1].to_numpy(float))
    return m, xs, ys


def variables(x, y):
    """Variables physiques interprétables + spectre prétraité sur grille commune (pour le kNN)."""
    xp, yp, sigma = RF.preparer(np.asarray(x, float), np.asarray(y, float))
    pics, _ = RF.calibrer_si(RF.mesurer_pics(xp, yp, sigma))
    pics = [p for p in pics if not 505 <= p[0] <= 535]
    v = {f"score_{k}": EM._score(pics, e, xp[0], xp[-1])[0] if pics else 0.0 for k, e in EM.EMPREINTES.items()}
    def pk(a, b):
        r = [p for p in pics if a <= p[0] <= b]
        return max(r, key=lambda p: p[2]) if r else (np.nan, np.nan, 0.0)
    E, A, W, G, D, D2 = pk(370, 397), pk(398, 428), pk(335, 365), pk(1560, 1615), pk(1330, 1385), pk(2600, 2770)
    v.update(delta_MoS2=A[0] - E[0], A1=A[0], p350=W[0], I350_IA1=W[2] / (A[2] + 1e-9),
             gamma_G=G[1], gamma_2D=D2[1], I2D_IG=D2[2] / (G[2] + 1e-9), ID_IG=D[2] / (G[2] + 1e-9),
             cm1_min=xp[0], cm1_max=xp[-1], n_pics=len(pics))
    s = np.interp(GRILLE, xp, yp, left=0, right=0)
    s[(GRILLE >= 505) & (GRILLE <= 535)] = 0
    s = s / (np.linalg.norm(s) + 1e-12)
    return v, s


def evaluer(y, p, nom, cadre):
    known = p != "inconnu"
    return dict(methode=nom, evaluation=cadre, n=len(y), exactitude=accuracy_score(y, p),
                f1_macro=f1_score(y, p, average="macro", labels=sorted(set(y))),
                part_inconnu=1 - known.mean(),
                exactitude_si_reponse=accuracy_score(y[known], p[known]) if known.any() else np.nan)


def main(dossier):
    m, xs, ys = charger_stage(dossier)
    y = m[COLONNES["materiau"]].astype(str).to_numpy()
    grp_ech = m[COLONNES["echantillon"]].astype(str).to_numpy()
    grp_src = m[COLONNES["source"]].astype(str).to_numpy()
    reg, emp, V, S = [], [], [], []
    for x, yy in zip(xs, ys):
        reg.append(RF.classer(x, yy)["materiau"])
        emp.append(EM.classer(x, yy)["materiau"])
        v, s = variables(x, yy)
        V.append(v); S.append(s)
    reg, emp = np.array(reg), np.array(emp)
    hyb = np.where(reg == "inconnu", emp, reg)
    V = pd.DataFrame(V).fillna(-1).to_numpy(); S = np.array(S)

    res = [evaluer(y, reg, "regles", "aucun apprentissage"),
           evaluer(y, emp, "empreintes", "aucun apprentissage"),
           evaluer(y, hyb, "hybride", "aucun apprentissage")]
    accord = (reg == emp) & (reg != "inconnu")
    res.append(dict(methode="hybride, si regles = empreintes", evaluation="aucun apprentissage", n=int(accord.sum()),
                    exactitude=accuracy_score(y[accord], reg[accord]) if accord.any() else np.nan))

    for cadre, groupes, cv in [("groupee par echantillon", grp_ech, GroupKFold(n_splits=min(5, len(set(grp_ech))))),
                               ("source laissee de cote", grp_src, LeaveOneGroupOut())]:
        p_rf = np.empty(len(y), dtype=object); p_knn = np.empty(len(y), dtype=object)
        for tr, te in cv.split(V, y, groupes):
            rf = RandomForestClassifier(400, class_weight="balanced", random_state=0).fit(V[tr], y[tr])
            p_rf[te] = rf.predict(V[te])
            sim = S[te] @ S[tr].T
            p_knn[te] = y[tr][sim.argmax(1)]
        res += [evaluer(y, p_rf.astype(str), "rf_pics", cadre), evaluer(y, p_knn.astype(str), "knn_cos", cadre)]

    os.makedirs("resultats/regles", exist_ok=True)
    out = pd.DataFrame(res)
    out.to_csv("resultats/regles/comparaison_stage.csv", index=False)
    pd.DataFrame(dict(identifiant=m[COLONNES["id"]], source=grp_src, echantillon=grp_ech, vrai=y,
                      regles=reg, empreintes=emp, hybride=hyb)).to_csv(
        "resultats/regles/comparaison_stage_par_spectre.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/stage")
