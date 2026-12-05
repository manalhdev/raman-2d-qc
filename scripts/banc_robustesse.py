"""Banc d'évaluation de la robustesse (tâche 3, rapport V6 p.15-16).

Applique chaque dégradation contrôlée de ``src/raman_qc/degradations.py`` (bruit, décalage
−15 à +15 cm⁻¹, intensité, fond de fluorescence, élargissement des pics) à tous les spectres
de data/stage, et mesure l'accuracy et le F1 macro par échantillon (vote majoritaire) du
modèle passé en argument, à chaque niveau de dégradation.

Le "modèle" passé en argument est predire() (``docs/backend_predire.md`` : "(aucun fichier à
remplacer) ; appeler predire(x, y_degrade, methode=…)"), en mode "regle" par défaut.

Livrable (tâche 3) : courbes de robustesse "sur la règle" ->
    python scripts/banc_robustesse.py
    python scripts/banc_robustesse.py data/stage --methode hybride
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from raman_qc import predire  # noqa: E402
from raman_qc.degradations import DEGRADATIONS, NIVEAUX  # noqa: E402


def charger_meta(dossier_stage):
    meta = pd.read_csv(Path(dossier_stage) / "metadata.csv")
    return meta[meta.famille.isin(["TMD", "carbone", "h-BN"])].reset_index(drop=True)


def charger_spectre(dossier_stage, source, spectre_id):
    df = pd.read_csv(Path(dossier_stage) / "spectres" / source / f"{spectre_id}.csv")
    return df["shift_cm1"].to_numpy(), df["intensite"].to_numpy()


def modele_predire(methode):
    """Modèle générique attendu par le banc : (x, y) -> matériau prédit."""
    def m(x, y):
        a = predire(x, y, methode=methode)
        return a["materiau"] if a["famille"] != "substrat seul" else "inconnu"
    return m


def scores_echantillon(meta, predictions):
    """Accuracy et F1 macro par échantillon (vote majoritaire), comme scripts/evaluer_predire.py."""
    d = meta.assign(pred=predictions)
    e = d.groupby("echantillon").agg(vrai=("materiau", "first"), pred=("pred", lambda s: s.mode().iloc[0]))
    labels = sorted(d.materiau.unique())
    return (accuracy_score(d.materiau, d.pred), accuracy_score(e.vrai, e.pred),
            f1_score(e.vrai, e.pred, average="macro", labels=labels, zero_division=0), len(e))


def evaluer_degradation(modele, meta, dossier_stage, nom_degradation, niveaux, rng):
    fonc = DEGRADATIONS[nom_degradation]
    lignes = []
    for niveau in niveaux:
        t0 = time.time()
        preds = []
        for _, r in meta.iterrows():
            x, y = charger_spectre(dossier_stage, r.source, r.spectre_id)
            xd, yd = fonc(x, y, niveau, rng)
            preds.append(modele(xd, yd))
        acc_spectre, acc_echantillon, f1, n = scores_echantillon(meta, preds)
        dt = round(time.time() - t0, 1)
        lignes.append(dict(degradation=nom_degradation, niveau=niveau, accuracy_spectre=acc_spectre,
                            accuracy_echantillon=acc_echantillon, f1_macro=f1, n_echantillons=n, temps_s=dt))
        print(f"{nom_degradation:14s} niveau={niveau!s:>6} spectre {acc_spectre:.1%} | "
              f"échantillon {acc_echantillon:.1%} | F1 macro {f1:.2f} ({dt}s)")
    return lignes


def tracer(df, sortie):
    import matplotlib.pyplot as plt
    degradations = list(df.degradation.unique())
    fig, axes = plt.subplots(1, len(degradations), figsize=(4 * len(degradations), 4), sharey=True)
    if len(degradations) == 1:
        axes = [axes]
    for ax, deg in zip(axes, degradations):
        d = df[df.degradation == deg].sort_values("niveau")
        ax.plot(d.niveau, d.accuracy_echantillon, "o-", label="accuracy")
        ax.plot(d.niveau, d.f1_macro, "s--", label="F1 macro")
        ax.set_title(deg)
        ax.set_xlabel("niveau")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("score (par échantillon)")
    axes[0].legend()
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=120)
    print(f"Figure : {sortie}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier_stage", nargs="?", default="data/stage")
    p.add_argument("--methode", choices=["regle", "hybride"], default="regle")
    p.add_argument("--degradations", nargs="+", default=list(DEGRADATIONS), choices=list(DEGRADATIONS))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    meta = charger_meta(args.dossier_stage)
    modele = modele_predire(args.methode)
    rng = np.random.default_rng(args.seed)
    print(f"{len(meta)} spectres, méthode={args.methode}")

    lignes = []
    for nom in args.degradations:
        lignes += evaluer_degradation(modele, meta, args.dossier_stage, nom, NIVEAUX[nom], rng)

    df = pd.DataFrame(lignes)
    racine = Path(__file__).resolve().parent.parent / "resultats"
    racine.mkdir(exist_ok=True)
    sortie_csv = racine / f"robustesse_{args.methode}.csv"
    df.to_csv(sortie_csv, index=False)
    print(f"Résultats : {sortie_csv}")
    tracer(df, racine / "figures" / f"robustesse_{args.methode}.png")


if __name__ == "__main__":
    main()
