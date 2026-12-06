"""Bilan détaillé sur data/stage après comparer_sur_stage.py : spectres sans signal du matériau
(seulement le silicium du substrat), scores par spectre et par échantillon, par matériau."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import regles_fiche as RF

stage = sys.argv[1] if len(sys.argv) > 1 else "data/stage"
P = pd.read_csv("resultats/regles/comparaison_stage_par_spectre.csv")
sig = []
for _, r in P.iterrows():
    s = pd.read_csv(os.path.join(stage, "spectres", r.source, f"{r.identifiant}.csv"))
    x, y, sg = RF.preparer(s.iloc[:, 0].values, s.iloc[:, 1].values)
    p, _ = RF.calibrer_si(RF.mesurer_pics(x, y, sg))
    sig.append(any(not 505 <= q[0] <= 535 for q in p))
P["signal"] = sig
P.to_csv("resultats/regles/comparaison_stage_par_spectre.csv", index=False)

print("Spectres sans aucun pic hors silicium (substrat seul) :")
print(P[~P.signal].groupby(["vrai", "source"]).size().to_string(), "\n")

S = P[P.signal]
rows = []
for meth in ["regles", "empreintes", "hybride"]:
    ok = S[meth] == S.vrai
    e = S.groupby("echantillon").agg(vrai=("vrai", "first"), pred=(meth, lambda v: v.mode().iloc[0]))
    rows.append(dict(methode=meth, spectres=len(S), juste=ok.mean(), inconnu=(S[meth] == "inconnu").mean(),
                     faux=((~ok) & (S[meth] != "inconnu")).mean(),
                     echantillons=len(e), juste_ech=accuracy_score(e.vrai, e.pred),
                     f1_ech=f1_score(e.vrai, e.pred, average="macro", labels=sorted(e.vrai.unique()))))
accord = (S.regles == S.empreintes) & (S.regles != "inconnu")
T = pd.DataFrame(rows)
print(T.round(3).to_string(index=False))
print(f"\nAccord règles = empreintes : {accord.mean():.1%} des spectres, justes à {(S.regles[accord] == S.vrai[accord]).mean():.1%}\n")
par = pd.DataFrame([dict(materiau=v, spectres=len(g), echantillons=g.echantillon.nunique(),
        regles=(g.regles == v).mean(), empreintes=(g.empreintes == v).mean(),
        regles_inconnu=(g.regles == "inconnu").mean(), erreur_principale=g.regles[g.regles != v].mode().iloc[0]
        if (g.regles != v).any() else "") for v, g in S.groupby("vrai")]).set_index("materiau")
print(par.round(2).to_string())
T.to_csv("resultats/regles/bilan_stage_avec_signal.csv", index=False)
par.to_csv("resultats/regles/bilan_stage_par_materiau.csv")
