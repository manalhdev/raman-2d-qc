"""Ligne de commande.

    python -m raman_qc predire spectre.txt [autres.txt ...] [--methode regle|hybride] [--laser 532] [--json]
    python -m raman_qc entrainer-reseau data/stage [--sortie poids.npz]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .api import METHODES, predire
from .lecture import ErreurLecture


def _texte(nom, r):
    lignes = [f"== {nom}",
              f"famille    : {r['famille']}",
              f"matériau   : {r['materiau']}"
              + (f"   (décidé par le réseau, confiance {r['confiance']:.2f})" if r['confiance'] is not None
                 else "   (décidé par la règle)"),
              f"couches    : {r['couches'] if r['couches'] is not None else '—'}"]
    if r["qualite"]:
        q = r["qualite"]
        lignes.append(f"qualité    : {q['verdict']}   (I(D)/I(G) = {q['ID_IG']}, largeur G = {q['largeur_G']} cm⁻¹)")
    if r["purete"] and r["purete"]["verdict"]:
        lignes.append(f"pureté     : {r['purete']['verdict']}")
    pics = ", ".join(f"{p['position']:.0f}" for p in r["pics"][:12])
    lignes.append(f"pics (cm⁻¹): {pics}{' …' if len(r['pics']) > 12 else ''}")
    for a in r["avertissements"]:
        lignes.append(f"  ! {a}")
    return "\n".join(lignes)


def _json_par_defaut(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raman_qc", description="Analyse de spectres Raman de matériaux 2D")
    ap.add_argument("--version", action="version", version=f"raman_qc {__version__}")
    sub = ap.add_subparsers(dest="commande", required=True)

    p = sub.add_parser("predire", help="analyser un ou plusieurs fichiers de spectre")
    p.add_argument("fichiers", nargs="+")
    p.add_argument("--methode", choices=METHODES, default="hybride")
    p.add_argument("--laser", type=float, default=None, help="longueur d'onde du laser (nm)")
    p.add_argument("--json", action="store_true", help="sortie JSON (une ligne par fichier)")

    e = sub.add_parser("entrainer-reseau", help="entraîner le réseau sur data/stage et exporter les poids")
    e.add_argument("dossier_stage")
    e.add_argument("--sortie", default=None)

    a = ap.parse_args(argv)
    if a.commande == "predire":
        code = 0
        for f in a.fichiers:
            try:
                r = predire(f, methode=a.methode, laser_nm=a.laser)
            except (ErreurLecture, OSError) as err:
                print(f"{f} : {err}", file=sys.stderr)
                code = 1
                continue
            if a.json:
                print(json.dumps({"fichier": f, **r}, ensure_ascii=False, default=_json_par_defaut))
            else:
                print(_texte(f, r))
        return code
    if a.commande == "entrainer-reseau":
        from .reseau import entrainer_reseau
        print(f"poids enregistrés : {entrainer_reseau(a.dossier_stage, a.sortie)}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
