"""Vérifie predire() sur le dataset réel data/stage (branche samia).

1. Mode « regle » : les prédictions doivent être identiques à la colonne « regles » de
   resultats/hybride_par_spectre.csv (calculée le 02/12 avec scripts/regles_decision.py).
2. Scores par échantillon (vote majoritaire) de la règle et de l'hybride. Attention : le réseau livré
   avec le package est entraîné sur tout data/stage, son score ici est donc optimiste ; les scores
   honnêtes sont ceux de la validation croisée (rapport V6, p. 15).

    python scripts/evaluer_predire.py /chemin/vers/data/stage [/chemin/vers/hybride_par_spectre.csv]
"""
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from raman_qc import predire  # noqa: E402


def score(df, col):
    e = df.groupby("echantillon").agg(vrai=("materiau", "first"), pred=(col, lambda s: s.mode().iloc[0]))
    lab = sorted(df.materiau.unique())
    return (accuracy_score(df.materiau, df[col]), accuracy_score(e.vrai, e.pred),
            f1_score(e.vrai, e.pred, average="macro", labels=lab, zero_division=0), len(e))


def main(stage, reference=None):
    stage = Path(stage)
    meta = pd.read_csv(stage / "metadata.csv")
    meta = meta[meta.famille.isin(["TMD", "carbone", "h-BN"])].reset_index(drop=True)
    lignes, t0 = [], time.time()
    for _, r in meta.iterrows():
        f = stage / "spectres" / r.source / f"{r.spectre_id}.csv"
        a = predire(f, methode="regle")
        if a["famille"] == "substrat seul":
            continue
        b = predire(f, methode="hybride")
        lignes.append(dict(spectre_id=r.spectre_id, echantillon=r.echantillon, source=r.source,
                           materiau=r.materiau, regle=a["materiau"], hybride=b["materiau"],
                           decision=b["decision"], confiance=b["confiance"]))
    df = pd.DataFrame(lignes)
    print(f"{len(df)} spectres analysés ({len(meta) - len(df)} « substrat seul » écartés) "
          f"en {time.time() - t0:.0f} s")

    if reference:
        ref = pd.read_csv(reference)[["spectre_id", "regles"]]
        m = df.merge(ref, on="spectre_id", how="outer", indicator=True)
        commun = m[m._merge == "both"]
        print(f"Comparaison avec {reference} : {len(commun)} spectres en commun, "
              f"{(m._merge != 'both').sum()} présents d'un seul côté, "
              f"{(commun.regle != commun.regles).sum()} prédictions différentes")

    for col, nom in [("regle", "règle seule"), ("hybride", "hybride (réseau entraîné sur tout : optimiste)")]:
        a_s, a_e, f1, n = score(df, col)
        print(f"{nom:50s} spectre {a_s:.1%} · échantillon {a_e:.1%} · F1 macro {f1:.2f} ({n} éch.)")
    sortie = Path(__file__).resolve().parent.parent / "resultats" / "predire_data_stage.csv"
    sortie.parent.mkdir(exist_ok=True)
    df.to_csv(sortie, index=False)
    print(f"Détail : {sortie}")


if __name__ == "__main__":
    main(*sys.argv[1:])
