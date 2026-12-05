"""Démo PI² n°156 branchée sur le backend : on dépose un spectre, raman_qc.predire() l'analyse.

Lancer depuis la racine du dépôt :
    pip install -e .[demo]
    streamlit run demo/app_predire.py

Formats acceptés : .txt, .csv, .dat, .tsv (RRUFF, Zenodo, data/stage…), .xlsx.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))  # fonctionne aussi sans installation
from raman_qc import __version__, lire_spectre, predire  # noqa: E402
from raman_qc.lecture import ErreurLecture  # noqa: E402

NOMS = {"MoS2": "MoS₂", "WS2": "WS₂", "MoSe2": "MoSe₂", "WSe2": "WSe₂", "graphene": "graphène",
        "graphite": "graphite", "oxyde de graphene": "oxyde de graphène", "h-BN": "h-BN", "inconnu": "inconnu"}

st.set_page_config(page_title="Analyse Raman 2D", layout="wide")
st.title("Analyse Raman de matériaux 2D")
st.caption(f"PI² n°156 · raman_qc {__version__} · seuils de la règle fixés pour un laser à 532 nm")

with st.sidebar:
    methode = st.radio("Méthode", ["hybride", "regle"], format_func={"hybride": "Hybride (règle + réseau)",
                                                                    "regle": "Règle seule"}.get)
    laser = st.number_input("Laser (nm), si le fichier ne l'indique pas", 0, 1200, 0, step=1)
    exemples = sorted((RACINE / "data" / "sources" / "rruff").glob("R*.txt"))
    exemple = st.selectbox("…ou un exemple RRUFF", ["—"] + [e.name for e in exemples])

fichier = st.file_uploader("Déposer un spectre", type=["txt", "csv", "dat", "tsv", "xlsx", "xls"])
source = fichier if fichier is not None else (RACINE / "data/sources/rruff" / exemple if exemple != "—" else None)
if source is None:
    st.info("Dépose un fichier à deux colonnes (décalage Raman en cm⁻¹, intensité) ou choisis un exemple.")
    st.stop()

try:
    sp = lire_spectre(source)
    r = predire(sp, methode=methode, laser_nm=laser or None, details=True)
except ErreurLecture as e:
    st.error(f"Fichier illisible : {e}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Famille", r["famille"])
c2.metric("Matériau", NOMS.get(r["materiau"], r["materiau"]))
c3.metric("Couches", r["couches"] or "—")
c4.metric("Décidé par", "le réseau" if r["decision"] == "reseau" else "la règle",
          f"confiance {r['confiance']:.2f}" if r["confiance"] is not None else None)

if r["qualite"]:
    q = r["qualite"]
    st.write(f"**Qualité du carbone :** {q['verdict']} — I(D)/I(G) = {q['ID_IG'] if q['ID_IG'] is not None else '—'}, "
             f"largeur du pic G = {q['largeur_G']} cm⁻¹")
for a in r["avertissements"]:
    st.warning(a)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
ax1.plot(sp.x, sp.y, color="#6B7280", lw=0.8)
ax1.set(title="Spectre brut", xlabel="Décalage Raman (cm⁻¹)", ylabel="Intensité (u.a.)")
g, y = r["spectre"]["grille"], r["spectre"]["intensite"]
ok = np.isfinite(y)
ax2.plot(g[ok], y[ok], color="#1D1D1F", lw=0.9)
for p in r["pics"]:
    ax2.axvline(p["position"], color="#FA635B", lw=0.6, ls="--")
    ax2.annotate(f"{p['position']:.0f}", (p["position"], p["hauteur"]), fontsize=7, color="#FA635B",
                 xytext=(2, 2), textcoords="offset points")
ax2.set(title="Après retrait du fond, pics détectés", xlabel="Décalage Raman (cm⁻¹)")
if ok.any():
    ax2.set_xlim(g[ok].min(), g[ok].max())
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
st.pyplot(fig)

with st.expander("Résultat complet (format predire)"):
    st.json({k: v for k, v in r.items() if k != "spectre"})
