"""Validation par source laissée de côté (Leave-One-Source-Out), tâche 3.

La fiche d'avancement demande cette validation "sur XGBoost et le CNN". Ces deux modèles
sont entraînés sur data/v3 (shortlist simulée + quelques spectres réels : 97 % des spectres
réels viennent d'une seule source, Southampton, et 6 des 7 autres sources n'ont qu'1 seul
spectre chacune, 0 h-BN) : un découpage par source y est donc soit impossible (groupes
d'1 spectre, aucune métrique par classe calculable), soit trivial (un seul gros groupe).
C'est précisément pour cela que l'équipe est passée à data/stage (1712 spectres réels,
12 sources, 101 h-BN) et au backend predire() : voir docs/backend_predire.md, qui demande
explicitement d'appeler predire() pour la tâche 3. On valide donc ici les modèles ACTUELS
(la règle, et l'hybride règle+réseau qui remplace XGBoost/CNN dans le pipeline), par
Leave-One-Source-Out sur data/stage — même principe que PR#9 (hybride_regles_reseau.py),
mais via l'API publique predire() plutôt que les features internes du réseau.

    python scripts/validation_source_laissee_de_cote.py [data/stage]
"""
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from raman_qc import predire  # noqa: E402


def charger_meta(dossier_stage):
    meta = pd.read_csv(Path(dossier_stage) / "metadata.csv")
    return meta[meta.famille.isin(["TMD", "carbone", "h-BN"])].reset_index(drop=True)


def charger_spectre(dossier_stage, source, spectre_id):
    df = pd.read_csv(Path(dossier_stage) / "spectres" / source / f"{spectre_id}.csv")
    return df["shift_cm1"].to_numpy(), df["intensite"].to_numpy()


def predire_colonne(meta, dossier_stage, methode):
    preds = []
    for _, r in meta.iterrows():
        x, y = charger_spectre(dossier_stage, r.source, r.spectre_id)
        a = predire(x, y, methode=methode)
        preds.append(a["materiau"] if a["famille"] != "substrat seul" else "inconnu")
    return preds


def scores(meta, col):
    e = meta.groupby("echantillon").agg(vrai=("materiau", "first"), pred=(col, lambda s: s.mode().iloc[0]))
    labels = sorted(meta.materiau.unique())
    return (accuracy_score(meta.materiau, meta[col]), accuracy_score(e.vrai, e.pred),
            f1_score(e.vrai, e.pred, average="macro", labels=labels, zero_division=0), len(e))


def main(dossier_stage="data/stage"):
    meta = charger_meta(dossier_stage)
    print(f"{len(meta)} spectres, {meta.source.nunique()} sources : "
          f"{dict(meta.source.value_counts())}")

    t0 = time.time()
    meta["regle"] = predire_colonne(meta, dossier_stage, "regle")
    meta["hybride"] = predire_colonne(meta, dossier_stage, "hybride")
    print(f"predire() sur tous les spectres : {time.time() - t0:.0f} s")

    lignes = []
    for source in sorted(meta.source.unique()):
        dedans = meta[meta.source == source]
        for col, nom in [("regle", "règle"), ("hybride", "hybride")]:
            # La règle n'est pas apprise (seuils fixes) : son score par source tenue à
            # l'écart est une vraie mesure de robustesse inter-sources, sans fuite possible.
            # Le réseau livré avec le package, lui, a été entraîné sur TOUTES les sources
            # (y compris celle-ci) : son score ici est donc optimiste, PAS un vrai
            # Leave-One-Source-Out. Le vrai LOSO du réseau (ré-entraîné en excluant chaque
            # source) a déjà été fait en PR#9 (scripts/hybride_regles_reseau.py) : 95.0 %
            # hybride vs 3.3 % réseau seul par échantillon sur source inédite -- voir la
            # synthèse affichée en fin de script.
            a_s, a_e, f1, n = scores(dedans, col)
            lignes.append(dict(source_laissee_de_cote=source, n_spectres=len(dedans), modele=nom,
                                accuracy_spectre=a_s, accuracy_echantillon=a_e, f1_macro=f1, n_echantillons=n))
            print(f"source={source:25s} modele={nom:8s} spectre {a_s:.1%} | échantillon {a_e:.1%} | "
                  f"F1 macro {f1:.2f} ({n} éch., {len(dedans)} spectres)")

    df = pd.DataFrame(lignes)
    sortie = Path(__file__).resolve().parent.parent / "resultats" / "validation_source_laissee_de_cote.csv"
    sortie.parent.mkdir(exist_ok=True)
    df.to_csv(sortie, index=False)
    print(f"Détail : {sortie}")

    print("\nMoyenne (non pondérée) sur les sources :")
    print(df.groupby("modele")[["accuracy_spectre", "accuracy_echantillon", "f1_macro"]].mean().round(3))
    print("\nRappel : la colonne 'règle' ci-dessus est un vrai Leave-One-Source-Out (seuils fixes,\n"
          "pas d'apprentissage). La colonne 'hybride' est optimiste (réseau entraîné sur toutes les\n"
          "sources) ; le vrai LOSO du réseau est dans PR#9 (hybride_regles_reseau.py, rapport V6 p.15) :\n"
          "95.0 % hybride vs 3.3 % réseau seul par échantillon sur source jamais vue à l'entraînement.")


if __name__ == "__main__":
    main(*sys.argv[1:])
