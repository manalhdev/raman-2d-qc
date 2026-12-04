"""Entraînement du réseau sur les spectres réels et export des poids pour ``predire()``.

Même réseau, mêmes variables et mêmes réglages que scripts/train_reel_mlp.py et
scripts/hybride_regles_reseau.py (branche samia) : 24 variables physiques → 64 → 32 (ReLU, dropout 0,3),
deux sorties (famille, matériau), Adam (taux 10⁻³, décroissance 10⁻³), 150 époques au plus, arrêt après
20 époques sans progrès sur 15 % des données, poids de classes inverses à la fréquence, 150 spectres de
h-BN synthétiques ajoutés à l'entraînement.

Ici le réseau est entraîné sur TOUT le dataset (il ne sert plus à mesurer un score mais à prédire) :
ses scores sur data/stage sont donc optimistes. Les scores honnêtes sont ceux de la validation croisée
(rapport V6, p. 15).

    python -m raman_qc entrainer-reseau data/stage

Nécessite torch (``pip install -e .[reseau]``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .identification import FICHIER_POIDS
from .variables import COLONNES_MINIMALES, charger_data_stage, generer_hbn_synthetique

FAMILLES = ["TMD", "carbone", "h-BN"]
N_SYNTH = 150


def entrainer_reseau(dossier_stage: str | Path, sortie: str | Path | None = None, graine: int = 0) -> Path:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)

    feats, meta = charger_data_stage(str(dossier_stage))
    X = feats[COLONNES_MINIMALES].to_numpy(np.float32)
    materiaux = sorted(meta.materiau.unique())
    y_mat = np.array([materiaux.index(m) for m in meta.materiau])
    y_fam = np.array([FAMILLES.index(f) for f in meta.famille])
    X_s = generer_hbn_synthetique(N_SYNTH, feats[meta.famille != "h-BN"], rng)[COLONNES_MINIMALES].to_numpy(np.float32)
    i_hbn = materiaux.index("h-BN")

    Xtr = np.concatenate([X, X_s])
    yf = np.concatenate([y_fam, np.full(N_SYNTH, FAMILLES.index("h-BN"))])
    ym = np.concatenate([y_mat, np.full(N_SYNTH, i_hbn)])
    mu, sigma = Xtr.mean(0), Xtr.std(0)
    sigma[sigma < 1e-6] = 1.0
    Z = (Xtr - mu) / sigma

    compte = np.array([max(1, np.sum(y_mat == i) + (N_SYNTH if i == i_hbn else 0)) for i in range(len(materiaux))],
                      dtype=np.float32)
    poids = torch.tensor(compte.sum() / (len(compte) * compte), dtype=torch.float32)

    perm = rng.permutation(len(Z))
    n_vi = max(1, int(0.15 * len(perm)))
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    lt = DataLoader(TensorDataset(t(Z[perm[n_vi:]]), t(yf[perm[n_vi:]], torch.long), t(ym[perm[n_vi:]], torch.long)),
                    batch_size=32, shuffle=True)
    lv = DataLoader(TensorDataset(t(Z[perm[:n_vi]]), t(yf[perm[:n_vi]], torch.long), t(ym[perm[:n_vi]], torch.long)),
                    batch_size=64)

    tronc = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3))
    tf, tm = nn.Linear(32, len(FAMILLES)), nn.Linear(32, len(materiaux))
    modele = nn.ModuleDict({"tronc": tronc, "tf": tf, "tm": tm})
    avant = lambda x: (lambda z: (modele["tf"](z), modele["tm"](z)))(modele["tronc"](x))

    opt = torch.optim.Adam(modele.parameters(), lr=1e-3, weight_decay=1e-3)
    pf, pm = nn.CrossEntropyLoss(), nn.CrossEntropyLoss(weight=poids)
    meilleur, attente, etat = float("inf"), 0, None
    for _ in range(150):
        modele.train()
        for xb, yfb, ymb in lt:
            opt.zero_grad()
            of, om = avant(xb)
            (pf(of, yfb) + 0.5 * pm(om, ymb)).backward()
            opt.step()
        modele.eval()
        tot = 0.0
        with torch.no_grad():
            for xb, yfb, ymb in lv:
                of, om = avant(xb)
                tot += (pf(of, yfb) + 0.5 * pm(om, ymb)).item() * len(xb)
        perte = tot / n_vi
        if perte < meilleur - 1e-4:
            meilleur, attente, etat = perte, 0, {k: v.clone() for k, v in modele.state_dict().items()}
        else:
            attente += 1
            if attente >= 20:
                break
    modele.load_state_dict(etat)

    sd = {k: v.numpy() for k, v in modele.state_dict().items()}
    sortie = Path(sortie) if sortie else Path(__file__).parent / "modeles_entraines" / FICHIER_POIDS
    sortie.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sortie, mu=mu, sigma=sigma,
        w1=sd["tronc.0.weight"], b1=sd["tronc.0.bias"], w2=sd["tronc.3.weight"], b2=sd["tronc.3.bias"],
        wf=sd["tf.weight"], bf=sd["tf.bias"], wm=sd["tm.weight"], bm=sd["tm.bias"],
        _materiaux=np.array(materiaux), _familles=np.array(FAMILLES), _colonnes=np.array(COLONNES_MINIMALES),
    )
    return sortie
