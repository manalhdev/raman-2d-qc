"""ECE (Expected Calibration Error) et diagramme de fiabilité du réseau actuel, tâche 3.

Comme demandé par docs/backend_predire.md ("pour l'ECE, utiliser confiance et avis_reseau") :
on appelle predire(x, y, methode="hybride") sur tout data/stage. Le champ avis_reseau
("materiau", "probabilite") est toujours renseigné en mode hybride, que la décision finale
vienne de la règle ou du réseau (src/raman_qc/api.py) : c'est donc le bon champ pour calibrer
le réseau lui-même, indépendamment de qui a gagné la décision finale.

Le réseau livré avec le package est entraîné sur tout data/stage (cf. scripts/evaluer_predire.py) :
l'ECE calculé ici est donc optimiste, comme les scores de classification bruts. Il mesure la
qualité de la calibration (le réseau est-il sûr de lui à raison ?), pas sa capacité de
généralisation (déjà testée en PR#9, voir validation_source_laissee_de_cote.py).

    python scripts/calibration_reseau.py [data/stage]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from raman_qc import predire  # noqa: E402


def charger_meta(dossier_stage):
    meta = pd.read_csv(Path(dossier_stage) / "metadata.csv")
    return meta[meta.famille.isin(["TMD", "carbone", "h-BN"])].reset_index(drop=True)


def charger_spectre(dossier_stage, source, spectre_id):
    df = pd.read_csv(Path(dossier_stage) / "spectres" / source / f"{spectre_id}.csv")
    return df["shift_cm1"].to_numpy(), df["intensite"].to_numpy()


def avis_reseau(meta, dossier_stage):
    """Pour chaque spectre, l'avis brut du réseau (pas la décision finale de l'hybride)."""
    materiau_predit, confiance = [], []
    for _, r in meta.iterrows():
        x, y = charger_spectre(dossier_stage, r.source, r.spectre_id)
        a = predire(x, y, methode="hybride")
        if a["avis_reseau"] is None:
            materiau_predit.append(None)
            confiance.append(np.nan)
        else:
            materiau_predit.append(a["avis_reseau"]["materiau"])
            confiance.append(a["avis_reseau"]["probabilite"])
    return pd.Series(materiau_predit, index=meta.index), pd.Series(confiance, index=meta.index)


def ece(correct: np.ndarray, confiance: np.ndarray, n_bins: int = 10):
    """Expected Calibration Error : écart moyen (pondéré par bin) entre la confiance
    annoncée et l'exactitude observée, sur des bins de confiance de largeur égale."""
    bornes = np.linspace(0, 1, n_bins + 1)
    erreur, lignes = 0.0, []
    for i in range(n_bins):
        lo, hi = bornes[i], bornes[i + 1]
        masque = (confiance > lo) & (confiance <= hi) if i > 0 else (confiance >= lo) & (confiance <= hi)
        n = masque.sum()
        if n == 0:
            lignes.append(dict(bin_min=lo, bin_max=hi, n=0, confiance_moyenne=np.nan, exactitude=np.nan))
            continue
        conf_moy, exact = confiance[masque].mean(), correct[masque].mean()
        erreur += (n / len(confiance)) * abs(conf_moy - exact)
        lignes.append(dict(bin_min=lo, bin_max=hi, n=int(n), confiance_moyenne=conf_moy, exactitude=exact))
    return erreur, pd.DataFrame(lignes)


def tracer(bins_df, erreur, sortie):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="calibration parfaite")
    centres = (bins_df.bin_min + bins_df.bin_max) / 2
    ax.bar(centres, bins_df.exactitude, width=1 / len(bins_df) * 0.9, alpha=0.7,
           edgecolor="black", label="exactitude observée")
    ax.plot(centres, bins_df.confiance_moyenne, "o-", color="tab:red", label="confiance moyenne")
    ax.set_xlabel("confiance du réseau (avis_reseau.probabilite)")
    ax.set_ylabel("exactitude")
    ax.set_title(f"Diagramme de fiabilité du réseau — ECE = {erreur:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=120)
    print(f"Figure : {sortie}")


def main(dossier_stage="data/stage"):
    meta = charger_meta(dossier_stage)
    pred, conf = avis_reseau(meta, dossier_stage)
    valide = conf.notna()
    print(f"{valide.sum()}/{len(meta)} spectres avec un avis du réseau "
          f"({(~valide).sum()} sans réseau disponible)")

    correct = (pred[valide] == meta.loc[valide, "materiau"]).to_numpy()
    confiance = conf[valide].to_numpy()
    erreur, bins_df = ece(correct, confiance, n_bins=10)
    print(f"ECE (10 bins) = {erreur:.4f}")
    print(bins_df.round(3))

    racine = Path(__file__).resolve().parent.parent / "resultats"
    racine.mkdir(exist_ok=True)
    bins_df.to_csv(racine / "calibration_reseau.csv", index=False)
    print(f"Détail des bins : {racine / 'calibration_reseau.csv'}")
    tracer(bins_df, erreur, racine / "figures" / "calibration_reseau.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
