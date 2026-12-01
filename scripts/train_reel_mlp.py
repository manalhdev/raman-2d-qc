"""Entraîne un petit réseau (MLP, 2 têtes) UNIQUEMENT sur du vrai spectre (data/stage,
nettoyé des spectres substrat-seul), en entrée les features physiques décisionnelles
(position/hauteur/largeur de pics par zone) -- pas le spectre brut, pas de donnée simulée.

Deux cibles : famille (TMD/carbone/h-BN) ET matériau précis (MoS2/WS2/MoSe2/WSe2,
graphène/graphite/oxyde de graphène, h-BN) -- le but est de distinguer les matériaux
d'une même famille à partir des différences de leurs features.

Option : augmentation synthétique pour h-BN (1 seul échantillon réel), des features
fondées sur les seuils de la fiche (jamais sur le vrai échantillon), ajoutées
uniquement à l'entraînement, jamais au test -- pour mesurer si ça aide sans tricher.

Validation groupée par échantillon (GroupKFold, sklearn) -- jamais le même échantillon
en train et en test.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from features_reelles import charger_data_stage, generer_hbn_synthetique

torch.manual_seed(0)
np.random.seed(0)

SORTIE = Path(__file__).parent.parent / "resultats"
SORTIE.mkdir(exist_ok=True)
FAMILLES = ["TMD", "carbone", "h-BN"]
FAM2IDX = {f: i for i, f in enumerate(FAMILLES)}
N_PLIS = 5
GROUPE_SYNTH = "__SYNTH_HBN__"


class MLPMultiTask(nn.Module):
    def __init__(self, n_features, n_familles, n_materiaux):
        super().__init__()
        self.tronc = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
        )
        self.tete_famille = nn.Linear(32, n_familles)
        self.tete_materiau = nn.Linear(32, n_materiaux)

    def forward(self, x):
        z = self.tronc(x)
        return self.tete_famille(z), self.tete_materiau(z)


def standardiser(train, *autres):
    mu, sigma = train.mean(axis=0), train.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    out = [(train - mu) / sigma]
    for a in autres:
        out.append((a - mu) / sigma)
    return out


def entrainer(model, loader_train, loader_val, poids_mat, epochs=150, lr=1e-3, patience=20):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    perte_fam = nn.CrossEntropyLoss()
    perte_mat = nn.CrossEntropyLoss(weight=poids_mat)
    meilleur_val, attente, meilleur_etat = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        for xb, yfb, ymb in loader_train:
            opt.zero_grad()
            of, om = model(xb)
            loss = perte_fam(of, yfb) + 0.5 * perte_mat(om, ymb)
            loss.backward()
            opt.step()
        model.eval()
        total_val, n = 0.0, 0
        with torch.no_grad():
            for xb, yfb, ymb in loader_val:
                of, om = model(xb)
                loss = perte_fam(of, yfb) + 0.5 * perte_mat(om, ymb)
                total_val += loss.item() * xb.size(0)
                n += xb.size(0)
        val_loss = total_val / n
        if val_loss < meilleur_val - 1e-4:
            meilleur_val, attente = val_loss, 0
            meilleur_etat = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            attente += 1
            if attente >= patience:
                break
    if meilleur_etat is not None:
        model.load_state_dict(meilleur_etat)
    return model


def matrice_confusion(vrais, preds, n_classes):
    M = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(vrais, preds):
        M[t, p] += 1
    return M


def rapport_par_classe(vrais, preds, noms):
    vrais, preds = np.array(vrais), np.array(preds)
    lignes = []
    for i, nom in enumerate(noms):
        tp = ((preds == i) & (vrais == i)).sum()
        fp = ((preds == i) & (vrais != i)).sum()
        fn = ((preds != i) & (vrais == i)).sum()
        support = (vrais == i).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rappel = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
        lignes.append((nom, precision, rappel, f1, int(support)))
    return lignes


def executer(avec_synthetique, n_synth=150):
    print(f"\n{'='*70}\nMode : {'AVEC' if avec_synthetique else 'SANS'} augmentation synthetique h-BN\n{'='*70}")
    feats, meta = charger_data_stage()
    materiaux = sorted(meta["materiau"].unique())
    mat2idx = {m: i for i, m in enumerate(materiaux)}
    print(f"{len(feats)} spectres reels, {feats.shape[1]} features, {meta['echantillon'].nunique()} echantillons")
    print(f"Materiaux ({len(materiaux)}) : {materiaux}")

    X_reel = feats.to_numpy(dtype=np.float32)
    y_fam_reel = np.array([FAM2IDX[f] for f in meta["famille"]])
    y_mat_reel = np.array([mat2idx[m] for m in meta["materiau"]])
    groupes_reel = meta["echantillon"].to_numpy()

    rng = np.random.default_rng(0)
    if avec_synthetique:
        feats_synth = generer_hbn_synthetique(n_synth, feats[meta["famille"] != "h-BN"], rng)
        X_synth = feats_synth[feats.columns].to_numpy(dtype=np.float32)
        y_fam_synth = np.full(n_synth, FAM2IDX["h-BN"])
        y_mat_synth = np.full(n_synth, mat2idx["h-BN"])
    else:
        X_synth = np.zeros((0, X_reel.shape[1]), dtype=np.float32)
        y_fam_synth = np.zeros(0, dtype=int)
        y_mat_synth = np.zeros(0, dtype=int)

    compte_mat = np.array([max(1, np.sum(y_mat_reel == i) + (n_synth if avec_synthetique and materiaux[i] == "h-BN" else 0)) for i in range(len(materiaux))], dtype=np.float32)
    poids_mat = torch.tensor(compte_mat.sum() / (len(materiaux) * compte_mat), dtype=torch.float32)

    gkf = GroupKFold(n_splits=N_PLIS)
    preds_fam_tous, vrais_fam_tous = [], []
    preds_mat_tous, vrais_mat_tous = [], []
    for i, (idx_tr, idx_va) in enumerate(gkf.split(X_reel, y_fam_reel, groupes_reel)):
        Xtr = np.concatenate([X_reel[idx_tr], X_synth], axis=0)
        yftr = np.concatenate([y_fam_reel[idx_tr], y_fam_synth])
        ymtr = np.concatenate([y_mat_reel[idx_tr], y_mat_synth])
        Xva, yfva, ymva = X_reel[idx_va], y_fam_reel[idx_va], y_mat_reel[idx_va]

        (Xtr_s, Xva_s) = standardiser(Xtr, Xva)

        n_val_interne = max(1, int(0.15 * len(Xtr_s)))
        idx_perm = rng.permutation(len(Xtr_s))
        idx_vi, idx_ti = idx_perm[:n_val_interne], idx_perm[n_val_interne:]

        loader_train = DataLoader(TensorDataset(
            torch.tensor(Xtr_s[idx_ti], dtype=torch.float32),
            torch.tensor(yftr[idx_ti], dtype=torch.long), torch.tensor(ymtr[idx_ti], dtype=torch.long),
        ), batch_size=32, shuffle=True)
        loader_val_int = DataLoader(TensorDataset(
            torch.tensor(Xtr_s[idx_vi], dtype=torch.float32),
            torch.tensor(yftr[idx_vi], dtype=torch.long), torch.tensor(ymtr[idx_vi], dtype=torch.long),
        ), batch_size=64)

        model = MLPMultiTask(X_reel.shape[1], len(FAMILLES), len(materiaux))
        model = entrainer(model, loader_train, loader_val_int, poids_mat)

        model.eval()
        with torch.no_grad():
            of, om = model(torch.tensor(Xva_s, dtype=torch.float32))
            pf, pm = of.argmax(1).numpy(), om.argmax(1).numpy()
        acc_f = (pf == yfva).mean()
        acc_m = (pm == ymva).mean()
        print(f"Pli {i}: n_val={len(yfva)}  acc_famille={acc_f:.3f}  acc_materiau={acc_m:.3f}  "
              f"(familles reelles presentes dans ce pli de test : {sorted(set(FAMILLES[f] for f in yfva))})")
        preds_fam_tous.extend(pf.tolist()); vrais_fam_tous.extend(yfva.tolist())
        preds_mat_tous.extend(pm.tolist()); vrais_mat_tous.extend(ymva.tolist())

    acc_fam = float(np.mean(np.array(preds_fam_tous) == np.array(vrais_fam_tous)))
    acc_mat = float(np.mean(np.array(preds_mat_tous) == np.array(vrais_mat_tous)))
    M_fam = matrice_confusion(vrais_fam_tous, preds_fam_tous, len(FAMILLES))
    rapport_fam = rapport_par_classe(vrais_fam_tous, preds_fam_tous, FAMILLES)
    M_mat = matrice_confusion(vrais_mat_tous, preds_mat_tous, len(materiaux))
    rapport_mat = rapport_par_classe(vrais_mat_tous, preds_mat_tous, materiaux)

    print(f"\n--- Resume ({'avec' if avec_synthetique else 'sans'} synthetique) ---")
    print(f"Accuracy famille : {acc_fam:.3f}  |  Accuracy materiau : {acc_mat:.3f}")
    print("Matrice de confusion FAMILLE :")
    print("          " + "  ".join(f"{f:>8s}" for f in FAMILLES))
    for j, f in enumerate(FAMILLES):
        print(f"{f:>8s}  " + "  ".join(f"{v:8d}" for v in M_fam[j]))
    print("Par famille :")
    for nom, p, r, f1, sup in rapport_fam:
        print(f"  {nom:10s} precision={p:.3f}  rappel={r:.3f}  f1={f1:.3f}  support={sup}")
    print("\nPar materiau :")
    for nom, p, r, f1, sup in rapport_mat:
        print(f"  {nom:20s} precision={p:.3f}  rappel={r:.3f}  f1={f1:.3f}  support={sup}")

    return {
        "avec_synthetique": avec_synthetique,
        "n_echantillons": int(meta["echantillon"].nunique()),
        "materiaux": materiaux,
        "acc_famille": acc_fam, "acc_materiau": acc_mat,
        "confusion_famille": M_fam.tolist(),
        "rapport_famille": [{"famille": n, "precision": p, "rappel": r, "f1": f1, "support": s} for n, p, r, f1, s in rapport_fam],
        "rapport_materiau": [{"materiau": n, "precision": p, "rappel": r, "f1": f1, "support": s} for n, p, r, f1, s in rapport_mat],
    }


def main():
    resultat_sans = executer(avec_synthetique=False)
    resultat_avec = executer(avec_synthetique=True)

    print(f"\n{'='*70}\nEFFET DE L'AUGMENTATION SYNTHETIQUE h-BN\n{'='*70}")
    rapport_hbn_sans = next(r for r in resultat_sans["rapport_famille"] if r["famille"] == "h-BN")
    rapport_hbn_avec = next(r for r in resultat_avec["rapport_famille"] if r["famille"] == "h-BN")
    print(f"h-BN rappel (famille) : sans={rapport_hbn_sans['rappel']:.3f}  avec={rapport_hbn_avec['rappel']:.3f}")
    rapport_hbn_mat_sans = next(r for r in resultat_sans["rapport_materiau"] if r["materiau"] == "h-BN")
    rapport_hbn_mat_avec = next(r for r in resultat_avec["rapport_materiau"] if r["materiau"] == "h-BN")
    print(f"h-BN rappel (materiau) : sans={rapport_hbn_mat_sans['rappel']:.3f}  avec={rapport_hbn_mat_avec['rappel']:.3f}")

    with open(SORTIE / "reel_mlp_metriques.json", "w", encoding="utf-8") as f:
        json.dump({"sans_synthetique": resultat_sans, "avec_synthetique": resultat_avec}, f, ensure_ascii=False, indent=2)
    print(f"\nMetriques sauvegardees : {SORTIE / 'reel_mlp_metriques.json'}")


if __name__ == "__main__":
    main()
