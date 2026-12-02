"""Combinaison de la règle de décision (regles_decision.py) et du réseau de Samia (train_reel_mlp.py).

Même données (data/stage sans les spectres « substrat seul »), mêmes variables (COLONNES_MINIMALES),
même réseau, même augmentation h-BN. On garde les prédictions hors pli de chaque spectre pour comparer :

  regles            : la règle seule (h-BN -> « h-BN ») ;
  reseau            : le réseau seul ;
  hybride_rares     : la règle quand elle annonce un matériau rare (WS2, WSe2, MoSe2, oxyde de graphène,
                      graphite), le réseau sinon ;
  hybride_confiance : le réseau s'il est sûr (proba >= SEUIL), la règle sinon (si elle répond) ;
  hybride_complet   : les deux idées à la fois.

Deux évaluations du réseau : groupée par échantillon (5 plis, comme Samia) et « source laissée de côté ».
Scores par spectre ET par échantillon (vote majoritaire), F1 macro (chaque matériau compte autant).

Usage : python scripts/hybride_regles_reseau.py
Sorties : resultats/hybride_metriques.csv, resultats/hybride_par_spectre.csv, resultats/hybride_par_materiau.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from torch.utils.data import DataLoader, TensorDataset

from features_reelles import (COLONNES_MINIMALES, GRILLE_COMMUNE, charger_data_stage, charger_spectre_brut,
                              generer_hbn_synthetique, interpoler)
from regles_decision import classifier_spectre
from train_reel_mlp import FAM2IDX, MLPMultiTask, entrainer, standardiser

RARES = {"WS2", "WSe2", "MoSe2", "oxyde de graphene"}  # pas graphite : la règle y range à tort du graphène
SEUIL = 0.9
N_SYNTH = 150
SORTIE = Path(__file__).parent.parent / "resultats"


def predictions_reseau(X, y_fam, y_mat, groupes, decoupe, materiaux, X_synth, rng):
    """Probabilités hors pli (n_spectres x n_matériaux)."""
    proba = np.full((len(X), len(materiaux)), np.nan, dtype=np.float32)
    i_hbn = materiaux.index("h-BN")
    compte = np.array([max(1, np.sum(y_mat == i) + (N_SYNTH if i == i_hbn else 0))
                       for i in range(len(materiaux))], dtype=np.float32)
    poids = torch.tensor(compte.sum() / (len(compte) * compte), dtype=torch.float32)
    for k, (tr, va) in enumerate(decoupe.split(X, y_mat, groupes)):
        torch.manual_seed(k)
        Xtr = np.concatenate([X[tr], X_synth])
        yf = np.concatenate([y_fam[tr], np.full(len(X_synth), FAM2IDX["h-BN"])])
        ym = np.concatenate([y_mat[tr], np.full(len(X_synth), i_hbn)])
        Xtr_s, Xva_s = standardiser(Xtr, X[va])
        perm = rng.permutation(len(Xtr_s))
        n_vi = max(1, int(0.15 * len(perm)))
        t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
        lt = DataLoader(TensorDataset(t(Xtr_s[perm[n_vi:]]), t(yf[perm[n_vi:]], torch.long),
                                      t(ym[perm[n_vi:]], torch.long)), batch_size=32, shuffle=True)
        lv = DataLoader(TensorDataset(t(Xtr_s[perm[:n_vi]]), t(yf[perm[:n_vi]], torch.long),
                                      t(ym[perm[:n_vi]], torch.long)), batch_size=64)
        m = entrainer(MLPMultiTask(X.shape[1], 3, len(materiaux)), lt, lv, poids)
        m.eval()
        with torch.no_grad():
            proba[va] = torch.softmax(m(t(Xva_s))[1], 1).numpy()
    return proba


def scores(df, col, nom, cadre):
    e = df.groupby("echantillon").agg(vrai=("materiau", "first"), pred=(col, lambda s: s.mode().iloc[0]))
    lab = sorted(df.materiau.unique())
    return dict(methode=nom, evaluation=cadre, n_spectres=len(df),
                juste_spectre=accuracy_score(df.materiau, df[col]),
                f1_spectre=f1_score(df.materiau, df[col], average="macro", labels=lab, zero_division=0),
                n_echantillons=len(e), juste_echantillon=accuracy_score(e.vrai, e.pred),
                f1_echantillon=f1_score(e.vrai, e.pred, average="macro", labels=lab, zero_division=0))


def main():
    rng = np.random.default_rng(0)
    feats, meta = charger_data_stage()
    X = feats[COLONNES_MINIMALES].to_numpy(dtype=np.float32)
    materiaux = sorted(meta.materiau.unique())
    y_mat = np.array([materiaux.index(m) for m in meta.materiau])
    y_fam = np.array([FAM2IDX[f] for f in meta.famille])
    X_synth = generer_hbn_synthetique(N_SYNTH, feats[meta.famille != "h-BN"], rng)[COLONNES_MINIMALES] \
        .to_numpy(dtype=np.float32)

    # règle
    reg = []
    for _, r in meta.iterrows():
        x, y = charger_spectre_brut("data/stage", r.source, r.spectre_id)
        o = classifier_spectre(interpoler(x, y, GRILLE_COMMUNE), GRILLE_COMMUNE)
        mat = "h-BN" if o["famille"] == "h-BN" else o["materiau"]
        reg.append(mat if mat in materiaux else "inconnu")
    meta["regles"] = reg

    lignes = []
    for cadre, groupes, dec in [("groupee par echantillon", meta.echantillon.to_numpy(), GroupKFold(5)),
                                ("source laissee de cote", meta.source.to_numpy(), LeaveOneGroupOut())]:
        P = predictions_reseau(X, y_fam, y_mat, groupes, dec, materiaux, X_synth, rng)
        c = "" if cadre.startswith("groupee") else "_src"
        meta["reseau" + c] = [materiaux[i] for i in P.argmax(1)]
        meta["proba" + c] = P.max(1)
        sur = meta["proba" + c] >= SEUIL
        rare = meta.regles.isin(RARES)
        repond = meta.regles != "inconnu"
        meta["hybride_rares" + c] = np.where(rare, meta.regles, meta["reseau" + c])
        meta["hybride_confiance" + c] = np.where(sur | ~repond, meta["reseau" + c], meta.regles)
        meta["hybride_complet" + c] = np.where(rare, meta.regles, meta["hybride_confiance" + c])
        if c == "":
            lignes.append(scores(meta, "regles", "regles", "aucun apprentissage"))
        for nom in ["reseau", "hybride_rares", "hybride_confiance", "hybride_complet"]:
            lignes.append(scores(meta, nom + c, nom, cadre))

    T = pd.DataFrame(lignes)
    SORTIE.mkdir(exist_ok=True)
    T.to_csv(SORTIE / "hybride_metriques.csv", index=False)
    meta.drop(columns=[c for c in meta.columns if c.startswith("x_")], errors="ignore") \
        .to_csv(SORTIE / "hybride_par_spectre.csv", index=False)
    cols = ["regles", "reseau", "hybride_complet", "reseau_src", "hybride_complet_src"]
    par = pd.DataFrame({c: {m: (g[c] == m).mean() for m, g in meta.groupby("materiau")} for c in cols})
    par.insert(0, "echantillons", meta.groupby("materiau").echantillon.nunique())
    par.insert(0, "sources", meta.groupby("materiau").source.nunique())
    par.insert(0, "spectres", meta.groupby("materiau").size())
    par.to_csv(SORTIE / "hybride_par_materiau.csv")
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    print()
    print(par.round(2).to_string())


if __name__ == "__main__":
    main()
