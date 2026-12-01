"""Évalue la baseline experte (règles sur les pics, seuils littérature 532 nm,
rien n'est appris) sur le même protocole que les 3 approches précédentes
(CNN, RF sur features physiques, hybride), pour comparaison directe.

Sortie : resultats/regles_metriques.json, mise à jour de
resultats/comparaison_approches.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from regles_decision import classifier_spectre

DOSSIER = Path(__file__).parent.parent / "data" / "v3"
SORTIE = Path(__file__).parent.parent / "resultats"
SORTIE.mkdir(exist_ok=True)

FAMILLES = ["TMD", "carbone", "h-BN"]
FORMULES_TMD_COUVERTES = {"MoS2", "WS2", "MoSe2", "WSe2"}


def matrice_confusion(vrais, preds, noms):
    idx = {n: i for i, n in enumerate(noms)}
    M = np.zeros((len(noms), len(noms)), dtype=int)
    for t, p in zip(vrais, preds):
        if p not in idx:
            continue
        M[idx[t], idx[p]] += 1
    return M


def rapport_par_classe(vrais, preds, noms):
    lignes = []
    vrais, preds = np.array(vrais), np.array(preds)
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


def classifier_tous(X, grille):
    return [classifier_spectre(X[i], grille) for i in range(X.shape[0])]


def main():
    d = np.load(f"{DOSSIER}/spectres_v3.npz")
    X, grille = d["X"], d["grid"]
    lab = pd.read_csv(f"{DOSSIER}/etiquettes_v3.csv")

    # --- Jeu simulé (cv) ---
    masque_cv = (lab["split"] == "cv").to_numpy()
    idx_cv = np.where(masque_cv)[0]
    lab_cv = lab.loc[masque_cv].reset_index(drop=True)
    print(f"Classification par règles de {len(idx_cv)} spectres simulés (cv)...")
    resultats_cv = classifier_tous(X[idx_cv], grille)

    preds_fam = [r["famille"] for r in resultats_cv]
    vrais_fam = lab_cv["famille"].tolist()
    acc_fam = np.mean(np.array(preds_fam) == np.array(vrais_fam))
    taux_ambigu = np.mean([r["ambigu"] for r in resultats_cv])
    taux_inconnu = np.mean(np.array(preds_fam) == "inconnu")

    M_fam = matrice_confusion(vrais_fam, preds_fam, FAMILLES)
    rapport_fam = rapport_par_classe(vrais_fam, preds_fam, FAMILLES)

    # matériau : seulement comparable pour les 4 formules TMD couvertes par les règles (M1-M5)
    vrais_mat = lab_cv["materiau"].tolist()
    mask_tmd_couvert = [vm in FORMULES_TMD_COUVERTES and vf == "TMD" for vm, vf in zip(vrais_mat, vrais_fam)]
    preds_mat_tmd = [resultats_cv[i]["materiau"] for i in range(len(resultats_cv)) if mask_tmd_couvert[i]]
    vrais_mat_tmd = [vrais_mat[i] for i in range(len(vrais_mat)) if mask_tmd_couvert[i]]
    acc_mat_tmd_couvert = float(np.mean(np.array(preds_mat_tmd) == np.array(vrais_mat_tmd))) if preds_mat_tmd else None

    print(f"\n=== Baseline règles — jeu simulé (cv, {len(idx_cv)} spectres) ===")
    print(f"Accuracy famille : {acc_fam:.3f}  (ambigu F5 : {taux_ambigu:.3f}, inconnu F6 : {taux_inconnu:.3f})")
    print("Matrice de confusion famille (lignes=vrai, colonnes=prédit) :")
    print("          " + "  ".join(f"{f:>8s}" for f in FAMILLES))
    for i, f in enumerate(FAMILLES):
        print(f"{f:>8s}  " + "  ".join(f"{v:8d}" for v in M_fam[i]))
    print("\nPar famille (precision / rappel / f1 / support) :")
    for nom, p, r, f1, sup in rapport_fam:
        print(f"  {nom:10s} precision={p:.3f}  rappel={r:.3f}  f1={f1:.3f}  support={sup}")
    print(f"\nMatériau TMD, uniquement sur les {len(vrais_mat_tmd)} spectres dont la vraie formule est "
          f"couverte par les règles ({sorted(FORMULES_TMD_COUVERTES)}) : accuracy = {acc_mat_tmd_couvert:.3f}" if preds_mat_tmd else "")
    print("(les 67 autres formules TMD -- ex. AgS2, FeS2... -- ne sont pas couvertes par M1-M5 : l'arbre n'a pas de règle pour elles)")

    # --- Spectres réels ---
    masque_reel = (lab["split"] == "test_reel").to_numpy()
    idx_reel = np.where(masque_reel)[0]
    lab_reel = lab.loc[masque_reel].reset_index(drop=True)
    print(f"\nClassification par règles de {len(idx_reel)} spectres réels...")
    resultats_reel = classifier_tous(X[idx_reel], grille)

    preds_fam_r = np.array([r["famille"] for r in resultats_reel])
    vrais_fam_r = lab_reel["famille"].to_numpy()
    acc_fam_reel = float(np.mean(preds_fam_r == vrais_fam_r))

    # la règle donne directement des noms usuels (graphite, pas "C") -> equivalence plus simple que pour le ML
    vrais_mat_r = lab_reel["materiau"].tolist()
    EQUIV_MATERIAU = {"WS2": {"WS2"}, "MoS2": {"MoS2"}, "MoSe2/WSe2": {"MoSe2", "WSe2"}, "graphite": {"graphite"}}
    correct_mat_reel = [r["materiau"] in EQUIV_MATERIAU.get(vrai_m, set()) for r, vrai_m in zip(resultats_reel, vrais_mat_r)]
    acc_mat_reel = float(np.mean(correct_mat_reel))

    print(f"Accuracy famille sur le réel (528 spectres, familles vraies) : {acc_fam_reel:.3f}")
    print(f"Accuracy matériau sur le réel : {acc_mat_reel:.3f}")
    print("Détail par source réelle :")
    for source in sorted(set(lab_reel["source"])):
        m = (lab_reel["source"] == source).to_numpy()
        acc_f_src = np.mean(preds_fam_r[m] == vrais_fam_r[m])
        acc_m_src = np.mean(np.array(correct_mat_reel)[m])
        print(f"  {source:25s} n={m.sum():4d}  acc_famille={acc_f_src:.3f}  acc_materiau={acc_m_src:.3f}")

    # bonus : nombre de couches (verite connue : WS2 Southampton = monocouche)
    ws2_mask = (lab_reel["materiau"] == "WS2").to_numpy()
    if ws2_mask.sum() > 0:
        couches_ws2 = [resultats_reel[i]["couches"] for i in range(len(resultats_reel)) if ws2_mask[i]]
        taux_1L = np.mean(np.array(couches_ws2) == "1L")
        print(f"\nBonus couches (vérité : WS2 Southampton = monocouche) : "
              f"{taux_1L:.3f} des spectres WS2 classés '1L' par la règle L2")

    metriques = {
        "n_cv": int(len(idx_cv)), "n_reel": int(len(idx_reel)),
        "cv_acc_famille": float(acc_fam),
        "cv_taux_ambigu": float(taux_ambigu),
        "cv_taux_inconnu": float(taux_inconnu),
        "cv_confusion_famille": M_fam.tolist(),
        "cv_rapport_famille": [{"famille": n, "precision": p, "rappel": r, "f1": f1, "support": s} for n, p, r, f1, s in rapport_fam],
        "cv_acc_materiau_tmd_couvert": acc_mat_tmd_couvert,
        "n_tmd_couvert": len(vrais_mat_tmd),
        "reel_acc_famille": float(acc_fam_reel),
        "reel_acc_materiau": acc_mat_reel,
    }
    with open(SORTIE / "regles_metriques.json", "w", encoding="utf-8") as f:
        json.dump(metriques, f, ensure_ascii=False, indent=2)
    print(f"\nMétriques sauvegardées : {SORTIE / 'regles_metriques.json'}")

    chemin_comp = SORTIE / "comparaison_approches.json"
    comparaison = {}
    if chemin_comp.exists():
        with open(chemin_comp, encoding="utf-8") as f:
            comparaison = json.load(f)
    comparaison["regles_expertes"] = metriques
    with open(chemin_comp, "w", encoding="utf-8") as f:
        json.dump(comparaison, f, ensure_ascii=False, indent=2)
    print(f"Comparaison mise à jour : {chemin_comp}")


if __name__ == "__main__":
    main()
