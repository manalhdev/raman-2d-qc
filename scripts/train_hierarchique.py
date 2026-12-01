"""Architecture hiérarchique : famille décidée par les RÈGLES (zéro ML), puis un
modèle de matériau SÉPARÉ et SPÉCIALISÉ par famille (features propres à chaque famille,
pas un seul jeu de features générique partagé par tout le monde).

- TMD  -> features autour de la zone 150-460 (E'/A1', écart, pic principal, silicium, laser)
          -> MoS2 / MoSe2 / WS2 / WSe2
- carbone -> features autour de G/D/2D (+ doublet 2D, fond/photoluminescence)
          -> graphène / graphite / oxyde de graphène
- h-BN -> un seul matériau réel dans les données : pas de sous-modèle, juste "h-BN"

Validation groupée par échantillon (GroupKFold), séparément par famille.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from features_reelles import charger_data_stage

torch.manual_seed(0)
np.random.seed(0)

SORTIE = Path(__file__).parent.parent / "resultats"
SORTIE.mkdir(exist_ok=True)

FEATURES_TMD = [
    "n_pics_total", "pic_principal_trouve", "pic_principal_position", "pic_principal_hauteur", "pic_principal_largeur",
    "tmd_mesuree", "tmd_pic_trouve", "tmd_position", "tmd_hauteur", "tmd_largeur", "tmd_hauteur_relative",
    "tmd_deuxieme_trouve", "tmd_deuxieme_position", "tmd_deuxieme_hauteur", "tmd_ecart_2pics",
    "silicium_trouve", "ratio_principal_si", "excitation_connue", "excitation_nm", "fraction_mesuree",
]
FEATURES_CARBONE = [
    "n_pics_total", "pic_principal_trouve", "pic_principal_position", "pic_principal_hauteur", "pic_principal_largeur",
    "bande_g_mesuree", "bande_g_pic_trouve", "bande_g_position", "bande_g_hauteur", "bande_g_largeur", "bande_g_hauteur_relative",
    "bande_d_mesuree", "bande_d_pic_trouve", "bande_d_position", "bande_d_hauteur", "bande_d_largeur", "bande_d_hauteur_relative",
    "bande_2d_mesuree", "bande_2d_pic_trouve", "bande_2d_position", "bande_2d_hauteur", "bande_2d_largeur", "bande_2d_hauteur_relative",
    "bande_2d_deuxieme_trouve", "bande_2d_deuxieme_position", "bande_2d_deuxieme_hauteur", "bande_2d_ecart_2pics",
    "ratio_2d_g", "ratio_d_g", "fond_pente", "fond_niveau_debut", "fond_niveau_fin",
    "excitation_connue", "excitation_nm", "fraction_mesuree",
]
N_PLIS = 5


class MLP(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def standardiser(train, *autres):
    mu, sigma = train.mean(axis=0), train.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    out = [(train - mu) / sigma]
    for a in autres:
        out.append((a - mu) / sigma)
    return out


def entrainer(model, loader_train, loader_val, poids, epochs=150, lr=1e-3, patience=20):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    perte = nn.CrossEntropyLoss(weight=poids)
    meilleur_val, attente, meilleur_etat = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader_train:
            opt.zero_grad()
            loss = perte(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        total_val, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in loader_val:
                total_val += perte(model(xb), yb).item() * xb.size(0)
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


def rapport_par_classe(vrais, preds, noms):
    vrais, preds = np.array(vrais), np.array(preds)
    lignes = []
    for nom in noms:
        tp = ((preds == nom) & (vrais == nom)).sum()
        fp = ((preds == nom) & (vrais != nom)).sum()
        fn = ((preds != nom) & (vrais == nom)).sum()
        support = (vrais == nom).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rappel = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
        lignes.append((nom, precision, rappel, f1, int(support)))
    return lignes


def entrainer_sous_modele(feats, meta, colonnes, n_plis=N_PLIS):
    materiaux = sorted(meta["materiau"].unique())
    if len(materiaux) < 2:
        print(f"  (un seul matériau : {materiaux[0]}, pas de sous-modèle nécessaire)")
        return None

    X = feats[colonnes].to_numpy(dtype=np.float32)
    mat2idx = {m: i for i, m in enumerate(materiaux)}
    y = np.array([mat2idx[m] for m in meta["materiau"]])
    groupes = meta["echantillon"].to_numpy()
    n_echantillons = meta["echantillon"].nunique()

    compte = np.array([max(1, np.sum(y == i)) for i in range(len(materiaux))], dtype=np.float32)
    poids = torch.tensor(compte.sum() / (len(materiaux) * compte), dtype=torch.float32)

    # avec peu d'echantillons, GroupKFold peut regrouper plusieurs gros echantillons dans un
    # seul pli par malchance (deseequilibre) -- LeaveOneGroupOut (un echantillon par pli) est
    # plus sur et plus juste dans ce regime.
    if n_echantillons <= 20:
        splitter = LeaveOneGroupOut()
        print(f"  (LeaveOneGroupOut : {n_echantillons} echantillons, {n_echantillons} plis)")
    else:
        splitter = GroupKFold(n_splits=min(n_plis, n_echantillons))
    rng = np.random.default_rng(0)
    preds_tous, vrais_tous = [], []
    for i, (idx_tr, idx_va) in enumerate(splitter.split(X, y, groupes)):
        (Xtr_s, Xva_s) = standardiser(X[idx_tr], X[idx_va])
        n_vi = max(1, int(0.15 * len(idx_tr)))
        perm = rng.permutation(len(idx_tr))
        idx_vi, idx_ti = perm[:n_vi], perm[n_vi:]

        loader_train = DataLoader(TensorDataset(
            torch.tensor(Xtr_s[idx_ti], dtype=torch.float32), torch.tensor(y[idx_tr][idx_ti], dtype=torch.long)
        ), batch_size=16, shuffle=True)
        loader_val_int = DataLoader(TensorDataset(
            torch.tensor(Xtr_s[idx_vi], dtype=torch.float32), torch.tensor(y[idx_tr][idx_vi], dtype=torch.long)
        ), batch_size=32)

        model = MLP(X.shape[1], len(materiaux))
        model = entrainer(model, loader_train, loader_val_int, poids)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(Xva_s, dtype=torch.float32)).argmax(1).numpy()
        acc = (p == y[idx_va]).mean()
        print(f"  Pli {i}: n_val={len(idx_va)}  accuracy={acc:.3f}")
        preds_tous.extend([materiaux[j] for j in p])
        vrais_tous.extend([materiaux[j] for j in y[idx_va]])

    acc_globale = float(np.mean(np.array(preds_tous) == np.array(vrais_tous)))
    rapport = rapport_par_classe(vrais_tous, preds_tous, materiaux)
    print(f"  Accuracy globale : {acc_globale:.3f}")
    for nom, p, r, f1, sup in rapport:
        print(f"    {nom:20s} precision={p:.3f}  rappel={r:.3f}  f1={f1:.3f}  support={sup}")
    return {"materiaux": materiaux, "n_echantillons": int(meta["echantillon"].nunique()),
            "accuracy_globale": acc_globale,
            "rapport": [{"materiau": n, "precision": p, "rappel": r, "f1": f1, "support": s} for n, p, r, f1, s in rapport]}


def main():
    print("Chargement data/stage + features + famille par regles...")
    feats, meta = charger_data_stage()
    print(f"{len(feats)} spectres, {meta['echantillon'].nunique()} echantillons")

    acc_regle_famille = float((meta["famille_regle"] == meta["famille"]).mean())
    print(f"\n=== Etape 1 : famille par REGLES (zero ML) ===")
    print(f"Accuracy famille (regles) : {acc_regle_famille:.3f}")
    print(meta.groupby(["famille", "famille_regle"]).size())

    resultats = {"acc_famille_regles": acc_regle_famille, "sous_modeles": {}}

    print(f"\n=== Etape 2a : sous-modele TMD (MoS2/MoSe2/WS2/WSe2) ===")
    meta_tmd = meta[meta["famille"] == "TMD"].reset_index(drop=True)
    feats_tmd = feats.iloc[meta[meta["famille"] == "TMD"].index].reset_index(drop=True)
    print(f"{len(meta_tmd)} spectres, {meta_tmd['echantillon'].nunique()} echantillons, "
          f"materiaux: {dict(meta_tmd['materiau'].value_counts())}")
    resultats["sous_modeles"]["TMD"] = entrainer_sous_modele(feats_tmd, meta_tmd, FEATURES_TMD)

    print(f"\n=== Etape 2b : sous-modele carbone (graphene/graphite/oxyde de graphene) ===")
    meta_carbone = meta[meta["famille"] == "carbone"].reset_index(drop=True)
    feats_carbone = feats.iloc[meta[meta["famille"] == "carbone"].index].reset_index(drop=True)
    print(f"{len(meta_carbone)} spectres, {meta_carbone['echantillon'].nunique()} echantillons, "
          f"materiaux: {dict(meta_carbone['materiau'].value_counts())}")
    resultats["sous_modeles"]["carbone"] = entrainer_sous_modele(feats_carbone, meta_carbone, FEATURES_CARBONE)

    print(f"\n=== Etape 2c : h-BN ===")
    meta_hbn = meta[meta["famille"] == "h-BN"]
    print(f"{len(meta_hbn)} spectres, {meta_hbn['echantillon'].nunique()} echantillon(s), "
          f"materiau unique : {meta_hbn['materiau'].unique().tolist()} -> pas de sous-modele, toujours 'h-BN'")
    resultats["sous_modeles"]["h-BN"] = None

    with open(SORTIE / "hierarchique_metriques.json", "w", encoding="utf-8") as f:
        json.dump(resultats, f, ensure_ascii=False, indent=2)
    print(f"\nMetriques sauvegardees : {SORTIE / 'hierarchique_metriques.json'}")


if __name__ == "__main__":
    main()
