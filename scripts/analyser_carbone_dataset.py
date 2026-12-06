"""
Applique ajustement_pics_carbone.py à tous les spectres RÉELS de carbone du dépôt raman-2d-qc :
graphène (data/stage), oxyde de graphène (data/stage) et graphite (data/sources : RRUFF + Mendeley).
Sorties : resultats/grandeurs_par_spectre.csv, resultats/grandeurs_par_materiau.csv, figures/*.png

    python scripts/analyser_carbone_dataset.py          (depuis la racine du dépôt)

Remarque : les spectres simulés du v2/v3 (DFT) ne sont pas utilisés : le calcul DFT ne donne que les modes
du premier ordre (G), pas les bandes D, D' et 2D qui viennent des défauts et du second ordre.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ajustement_pics_carbone import ajuster_spectre, lire_spectre, tracer_ajustement

DEPOT = Path(__file__).resolve().parents[1]
COUL = {"graphène CVD (barres de Hall)": "#2a78d6", "graphène (capteur)": "#e87ba4",
        "graphite": "#1baf7a", "oxyde de graphène": "#eb6834"}
ORDRE = list(COUL)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})


def lister_spectres(depot):
    data = depot / "data"
    m = pd.read_csv(data / "stage" / "metadata.csv")
    m = m[m.famille == "carbone"]
    lignes = []
    for _, r in m.iterrows():
        if r.materiau == "graphene":
            mat = "graphène CVD (barres de Hall)" if r.source == "Zenodo_15601462" else "graphène (capteur)"
        elif r.materiau == "oxyde de graphene":
            mat = "oxyde de graphène"
        else:
            continue  # le graphite RRUFF R120025 est repris plus bas depuis data/sources
        laser = r.excitation_nm if pd.notna(r.excitation_nm) else 532.0
        lignes.append({"spectre_id": r.spectre_id, "materiau": mat, "source": r.source,
                       "echantillon": r.echantillon, "laser_nm": laser,
                       "laser_connu": pd.notna(r.excitation_nm), "detail": r.defauts,
                       "fichier": data / "stage" / "spectres" / r.source / f"{r.spectre_id}.csv"})
    for f in sorted((data / "sources" / "rruff").glob("*graphite*.txt")):
        lignes.append({"spectre_id": f"RRUFF_{f.stem.split('_')[0]}", "materiau": "graphite", "source": "RRUFF",
                       "echantillon": f.stem.split("_")[0], "laser_nm": 532.0, "laser_connu": True,
                       "detail": "graphite massif naturel", "fichier": f})
    f = data / "sources" / "mendeley_czdwt595yp_graphite_raman.txt"
    lignes.append({"spectre_id": "Mendeley_graphite_2019", "materiau": "graphite", "source": "Mendeley_czdwt595yp",
                   "echantillon": "graphite_poudre", "laser_nm": 532.0, "laser_connu": True,
                   "detail": "graphite en poudre", "fichier": f})
    return pd.DataFrame(lignes)


def med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return ""
    if len(s) < 4:
        return f"{s.median():.2f} (min {s.min():.2f} - max {s.max():.2f})"
    return f"{s.median():.2f} [{s.quantile(.25):.2f} ; {s.quantile(.75):.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depot", default=str(DEPOT))
    ap.add_argument("--sortie", default=str(DEPOT / "resultats" / "qualite_carbone"))
    a = ap.parse_args()
    depot, sortie = Path(a.depot), Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    (sortie / "figures").mkdir(parents=True, exist_ok=True)

    liste = lister_spectres(depot)
    res, fits = [], {}
    for _, r in liste.iterrows():
        x, y = lire_spectre(r.fichier)
        f = ajuster_spectre(x, y, r.laser_nm, materiau=r.materiau)
        fits[r.spectre_id] = f
        ligne = {k: v for k, v in r.items() if k != "fichier"}
        ligne.update({k: v for k, v in f.items() if not k.startswith("_")})
        res.append(ligne)
    df = pd.DataFrame(res)
    colonnes = ["spectre_id", "materiau", "source", "echantillon", "detail", "laser_nm", "laser_connu",
                "POS_D", "FWHM_D", "POS_G", "FWHM_G", "POS_D'", "POS_2D", "FWHM_2D",
                "ID_IG", "AD_AG", "ID_IDp", "ID_IDp_brut", "I2D_IG", "LD_nm", "La_nm",
                "D_detecte", "G_detecte", "D'_detecte", "2D_detecte",
                "modele_zone1", "modele_zone2", "POS_2D1", "POS_2D2", "R2_zone1", "R2_zone2",
                "POS_D+D'", "suspicion_PMMA", "type_defaut_Eckmann", "diagnostic"]
    df = df[[c for c in colonnes if c in df.columns]]
    df.round(3).to_csv(sortie / "grandeurs_par_spectre.csv", index=False)

    # ---------- tableau par matériau (seulement les spectres où le G est détecté)
    ok = df[df.G_detecte]
    tab = []
    for mat in ORDRE:
        d = ok[ok.materiau == mat]
        tout = df[df.materiau == mat]
        if len(tout) == 0:
            continue
        diag = d.diagnostic.value_counts()
        tab.append({
            "materiau": mat, "n_spectres": len(tout), "n_avec_G": len(d),
            "n_echantillons": tout.echantillon.nunique(),
            "pos_G_cm-1": med_iqr(d.POS_G), "FWHM_G_cm-1": med_iqr(d.FWHM_G),
            "pos_D_cm-1": med_iqr(d[d.D_detecte].POS_D), "ID_IG": med_iqr(d.ID_IG), "AD_AG": med_iqr(d.AD_AG),
            "pos_2D_cm-1": med_iqr(d[d["2D_detecte"]].POS_2D), "FWHM_2D_cm-1": med_iqr(d[d["2D_detecte"]].FWHM_2D), "I2D_IG": med_iqr(d.I2D_IG),
            "ID_IDp": med_iqr(d.ID_IDp), "n_ID_IDp": int(d.ID_IDp.notna().sum()),
            # LD (défauts ponctuels) n'a de sens que pour le graphène, La (cristallites) que pour le graphite
            "LD_nm": med_iqr(d.LD_nm) if mat.startswith("graphène") else "",
            "La_nm": med_iqr(d.La_nm) if mat == "graphite" else "",
            "pct_D_detecte": round(100 * d.D_detecte.mean(), 1) if len(d) else np.nan,
            "pct_suspicion_PMMA": round(100 * d.suspicion_PMMA.mean(), 1) if len(d) else np.nan,
            "pct_2D_double": round(100 * (d.modele_zone2 == "2 composantes").mean(), 1) if len(d) else np.nan,
            "diagnostic_majoritaire": f"{diag.index[0]} ({100 * diag.iloc[0] / len(d):.0f} %)" if len(d) else "",
            "laser": "532 nm" if tout.laser_connu.all() else "532 nm (déduit, pas écrit dans la source)",
        })
    tab = pd.DataFrame(tab)
    tab.to_csv(sortie / "grandeurs_par_materiau.csv", index=False)
    # détail par échantillon (barres de Hall, niveaux d'oxydation du GO...)
    ok = ok.copy()
    ok.loc[~ok["2D_detecte"], ["POS_2D", "FWHM_2D"]] = np.nan
    par_ech = ok.groupby(["materiau", "echantillon"]).agg(
        n=("spectre_id", "size"), POS_G=("POS_G", "median"), FWHM_G=("FWHM_G", "median"),
        ID_IG=("ID_IG", "median"), I2D_IG=("I2D_IG", "median"), POS_2D=("POS_2D", "median"),
        FWHM_2D=("FWHM_2D", "median"), ID_IDp=("ID_IDp", "median")).round(3)
    par_ech.to_csv(sortie / "grandeurs_par_echantillon.csv")

    figures(df, ok, fits, sortie / "figures")
    print(tab.to_string())
    print(df.groupby("materiau").diagnostic.value_counts())


def figures(df, ok, fits, dossier):
    # 1. un exemple d'ajustement par matériau (le spectre le plus « médian » en I(D)/I(G))
    mats = [m for m in ORDRE if (ok.materiau == m).any()]
    fig, axes = plt.subplots(len(mats), 2, figsize=(11, 3.1 * len(mats)), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, m in enumerate(mats):
        d = ok[ok.materiau == m]
        # parmi les spectres proches de la médiane de I(D)/I(G), on prend le moins bruité
        proches = d[(d.ID_IG - d.ID_IG.median()).abs() <= (d.ID_IG - d.ID_IG.median()).abs().quantile(.3) + 1e-9]
        snr = proches.spectre_id.map(lambda i: fits[i]["H_G"] / max(fits[i]["bruit_zone1"], 1e-12))
        sid = proches.spectre_id.iloc[int(np.argmax(snr.values))]
        tracer_ajustement(fits[sid], f"{m} - {sid[:45]}", ax=axes[i])
    fig.suptitle("Ajustement des pics D, G, D' et 2D : un spectre typique par matériau", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(dossier / "01_exemples_ajustement.png", dpi=200)
    plt.close(fig)

    # 2. grandeurs par matériau (points + médiane)
    grandeurs = [("ID_IG", "I(D)/I(G) (hauteurs)"), ("FWHM_G", "Largeur du G (cm⁻¹)"),
                 ("I2D_IG", "I(2D)/I(G) (hauteurs)"), ("FWHM_2D", "Largeur du 2D (cm⁻¹, 1 lorentzienne)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    courts = {"graphène CVD (barres de Hall)": "graphène\nCVD", "graphène (capteur)": "graphène\ncapteur",
              "graphite": "graphite", "oxyde de graphène": "oxyde de\ngraphène"}
    rng = np.random.default_rng(0)
    for ax, (g, nom) in zip(axes, grandeurs):
        for j, m in enumerate(mats):
            v = ok[ok.materiau == m][g].dropna()
            ax.scatter(j + rng.uniform(-.18, .18, len(v)), v, s=9, alpha=.45, color=COUL[m], label=m)
            if len(v):
                ax.plot([j - .3, j + .3], [v.median()] * 2, color="#0b0b0b", lw=2)
        ax.set_xticks(range(len(mats)))
        ax.set_xticklabels([courts[m] for m in mats], fontsize=8.5)
        ax.set_ylabel(nom)
        ax.set_title(nom.split(" (")[0])
    axes[1].axhline(30, ls="--", color="#52514e", lw=1)
    axes[1].text(-.4, 32, "> 30 cm⁻¹ : stade 2 / très désordonné", fontsize=7.5, color="#52514e")
    axes[2].axhline(2, ls="--", color="#52514e", lw=1)
    axes[2].text(-.4, 2.1, "> 2 : monocouche (Ferrari 2006)", fontsize=7.5, color="#52514e")
    h = [plt.Line2D([], [], color="#0b0b0b", lw=2, label="médiane")]
    axes[3].legend(handles=h, frameon=False, fontsize=8)
    fig.suptitle("Grandeurs mesurées par matériau (1 point = 1 spectre, trait = médiane)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(dossier / "02_grandeurs_par_materiau.png", dpi=200)
    plt.close(fig)

    # 3. carte des stades : FWHM(G) en fonction de I(D)/I(G) (Cançado 2011, Ferrari-Robertson 2000)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.axvspan(-0.05, 0.1, color="#1baf7a", alpha=.08)
    ax.axhspan(30, 200, color="#eb6834", alpha=.07)
    for m in mats:
        d = ok[ok.materiau == m]
        ax.scatter(d.ID_IG, d.FWHM_G, s=14, alpha=.6, color=COUL[m], label=f"{m} (n = {len(d)})")
    ax.text(0.12, 3, "← peu défectueux (I(D)/I(G) < 0,1)", fontsize=8, color="#1b7f5a")
    ax.text(1.6, 33, "stade 2 / GO / amorphe (G large)", fontsize=8, color="#a8452a")
    ax.text(0.6, 12, "stade 1 : défauts ponctuels\n(G reste fin)", fontsize=8, color="#52514e")
    ax.set_xlabel("I(D)/I(G) (rapport des hauteurs)")
    ax.set_ylabel("Largeur à mi-hauteur du G (cm⁻¹)")
    ax.set_ylim(0, max(120, ok.FWHM_G.max() * 1.1))
    ax.set_title("Carte des stades de désordre")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(dossier / "03_carte_stades_desordre.png", dpi=200)
    plt.close(fig)

    # 4. graphène : position du 2D en fonction de la position du G (contrainte / dopage, Lee 2012)
    g = ok[ok.materiau.str.startswith("graphène") & ok["2D_detecte"]]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for e, d in g.groupby("echantillon"):
        ax.scatter(d.POS_G, d.POS_2D, s=12, alpha=.6, label=f"{e} (n = {len(d)})")
    x0 = np.linspace(g.POS_G.min() - 2, g.POS_G.max() + 2, 10)
    for pente, nom, ls in [(2.2, "pente 2,2 : contrainte", "--"), (0.7, "pente 0,7 : dopage trous", ":")]:
        ax.plot(x0, g.POS_2D.median() + pente * (x0 - g.POS_G.median()), ls=ls, color="#0b0b0b", lw=1,
                label=nom + " (Lee 2012)")
    ax.set_xlabel("Position du G (cm⁻¹)")
    ax.set_ylabel("Position du 2D (cm⁻¹)")
    ax.set_title("Graphène : position 2D vs G (contrainte ou dopage)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(dossier / "04_graphene_2D_vs_G.png", dpi=200)
    plt.close(fig)

    # 5. oxyde de graphène : grandeurs selon le niveau d'oxydation
    go = ok[ok.materiau == "oxyde de graphène"].copy()
    if len(go):
        go["niveau"] = go.echantillon.str.extract(r"niveau_([\d.]+)").astype(float)
        go = go.sort_values("niveau")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (c, nom) in zip(axes, [("ID_IG", "I(D)/I(G)"), ("FWHM_G", "Largeur du G (cm⁻¹)"),
                                       ("POS_G", "Position du G (cm⁻¹)")]):
            ax.plot(go.niveau, go[c], "o-", color=COUL["oxyde de graphène"], label="GO (Mendeley)")
            ax.set_xlabel("Niveau d'oxydation donné par les auteurs")
            ax.set_ylabel(nom)
            ax.set_title(nom.split(" (")[0])
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle("Oxyde de graphène : évolution avec le niveau d'oxydation", x=0.01, ha="left",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(dossier / "05_oxyde_graphene_niveaux.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
