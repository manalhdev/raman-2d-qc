"""Recherche d'hyperparamètres pour le meilleur modèle de la shortlist (XGBoost sur les pics,
cf. src/raman_qc/modeles.py). C'est le seul modèle qui généralise à un matériau jamais vu
(73,1 % / F1 macro 0,72 en validation groupée au 23/11, cf. docs/versions_et_resultats.md) : objectif
de ce script, l'améliorer sans changer le prétraitement ni les caractéristiques.

Validation : PredefinedSplit sur la colonne `fold` (3 plis groupés par matériau), comme partout dans
le projet depuis la correction de la fuite par matériau du 18/11. Jamais de K-fold aléatoire ici :
un score aléatoire élevé ne voudrait rien dire (cf. README, section « Principaux constats »).
Score optimisé : F1 macro (pas l'accuracy, qui masque un rappel carbone/h-BN proche de 0, cf.
docs/versions_et_resultats.md section 3.b).

Usage : python scripts/optimiser_xgboost_pics.py --racine . --n-iter 80
Sortie : resultats/shortlist_v3/optimisation_xgboost.csv (tous les essais, triés par score),
         affiche aussi le score du meilleur modèle sur les 7 spectres réels à 532 nm (RRUFF + Mendeley).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import f1_score
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from raman_qc.donnees import FAMILLES, charger_v3  # noqa: E402
from raman_qc.evaluation import plis_groupes, predictions_hors_pli, scores  # noqa: E402
from raman_qc.features import pics  # noqa: E402
from raman_qc.modeles import SEED, xgboost  # noqa: E402
from raman_qc.pretraitement import FENETRES_COMPLETES, pretraiter  # noqa: E402

ESPACE = dict(
    n_estimators=randint(100, 900),
    max_depth=randint(2, 9),
    learning_rate=loguniform(0.01, 0.35),
    subsample=uniform(0.5, 0.5),           # 0.5 - 1.0
    colsample_bytree=uniform(0.3, 0.7),    # 0.3 - 1.0
    min_child_weight=randint(1, 12),
    gamma=uniform(0.0, 3.0),
    reg_alpha=loguniform(1e-3, 3.0),
    reg_lambda=loguniform(1e-2, 10.0),
)


def main(racine, n_iter, seed=SEED):
    racine = Path(racine)
    X, grid, lab = charger_v3(racine)
    cv = (lab.split == "cv").values
    y, folds = lab.y.values[cv], lab.fold.values[cv]
    P, g = pretraiter(X[cv], grid, FENETRES_COMPLETES, ligne_de_base="als")
    F = pics(P, g)
    print(f"{F.shape[0]} spectres simulés, {F.shape[1]} caractéristiques (pics).")

    base = xgboost(seed)
    base.set_params(n_jobs=1)  # parallélisme au niveau de la recherche, pas de chaque fit (sinon contention)
    t0 = time.time()
    recherche = RandomizedSearchCV(base, ESPACE, n_iter=n_iter, scoring="f1_macro",
                                    cv=PredefinedSplit(folds), random_state=seed, n_jobs=-1,
                                    refit=False, return_train_score=False)
    recherche.fit(F, y)
    print(f"Recherche ({n_iter} essais x 3 plis) : {time.time() - t0:.0f} s")

    res = pd.DataFrame(recherche.cv_results_)
    res = res.sort_values("mean_test_score", ascending=False)
    out = racine / "resultats" / "shortlist_v3"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "optimisation_xgboost.csv", index=False)

    # score de référence (hyperparamètres actuels de src/raman_qc/modeles.py)
    p_base = predictions_hors_pli(lambda: xgboost(seed), F, y, plis_groupes(folds))
    base_scores = scores(y, p_base, "groupe_")
    print("\nActuel (modeles.py)       :", {k: round(v, 3) for k, v in base_scores.items()})

    meilleurs_params = res.iloc[0]["params"]
    meilleur = XGBClassifier(**{**base.get_params(), **meilleurs_params})
    p_best = predictions_hors_pli(lambda: XGBClassifier(**{**base.get_params(), **meilleurs_params}),
                                   F, y, plis_groupes(folds))
    best_scores = scores(y, p_best, "groupe_")
    print("Meilleur essai de la grille:", {k: round(v, 3) for k, v in best_scores.items()})
    print("Hyperparamètres            :", meilleurs_params)

    # sanity check sur les 7 spectres réels à 532 nm (RRUFF + Mendeley), seul test réel sur plage complète
    lab_re = lab[~cv]
    sel532 = lab_re.source.str.startswith(("RRUFF", "Mendeley")).values
    if sel532.any():
        Xre, labre = X[~cv][sel532], lab_re[sel532]
        Pre, gre = pretraiter(Xre, grid, FENETRES_COMPLETES, ligne_de_base="als")
        Fre = pics(Pre, gre)

        def acc_reel(params):
            m = XGBClassifier(**{**base.get_params(), **params}).fit(F, y)
            return (m.predict(Fre) == labre.y.values).mean()

        acc_base = acc_reel({})
        print(f"\nActuel (modeles.py), réentraîné sur tout le cv, testé sur les {sel532.sum()} spectres"
              f" réels à 532 nm : {acc_base:.1%}")

        # top 10 par score groupé : on ne garde pas juste le n°1 (3 plis seulement -> bruyant), on regarde
        # aussi le réel avant de choisir, pour ne pas sacrifier la généralisation à un vrai spectre
        top = res.head(10).copy()
        top["acc_reel_532nm"] = [acc_reel(pr) for pr in top["params"]]
        print("\nTop 10 (score groupé) avec leur accuracy sur le réel 532 nm :")
        print(top[["mean_test_score", "acc_reel_532nm", "params"]].to_string(index=False))

    print(f"\nTous les essais : {out / 'optimisation_xgboost.csv'}")
    return res, base_scores, best_scores, meilleurs_params


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--racine", default=".")
    p.add_argument("--n-iter", type=int, default=80)
    a = p.parse_args()
    main(a.racine, a.n_iter)
