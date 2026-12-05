"""Lecteur unique de fichiers de spectres Raman.

Quel que soit le format d'entrée, ``lire_spectre`` renvoie toujours le même objet :
un ``Spectre`` avec l'axe en cm⁻¹ (``x``, croissant, sans doublon), l'intensité (``y``),
la longueur d'onde du laser si le fichier l'indique, et une liste d'avertissements.

Formats reconnus
----------------
- texte à 2 colonnes séparées par des espaces, des tabulations, des virgules ou des points-virgules
  (.txt, .csv, .tsv, .dat), avec ou sans ligne d'en-tête, virgule décimale acceptée ;
- RRUFF (lignes ``##CLÉ=valeur`` puis données ``x, y``) : le laser est lu dans ``##RAMAN WAVELENGTH`` ;
- fichiers du dataset ``data/stage`` (colonnes ``shift_cm1,intensite``) et fichiers Zenodo ou Mendeley
  à deux colonnes ;
- Excel (.xlsx, .xls) : première feuille, deux premières colonnes numériques ;
- plus de deux colonnes numériques (carte) : seule la première colonne d'intensité est lue, avec un
  avertissement.

Entrées acceptées : un chemin, un objet fichier ouvert en binaire ou en texte (par exemple un fichier
téléversé dans Streamlit), ou des octets.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Spectre", "lire_spectre", "ErreurLecture"]

NOMS_AXE = ("shift", "raman", "wavenumber", "wave number", "cm-1", "cm^-1", "cm⁻¹", "decalage", "décalage", "x")
NOMS_INTENSITE = ("intensit", "count", "coups", "signal", "y", "a.u", "u.a")
CLES_LASER = ("raman wavelength", "laser", "excitation", "wavelength", "longueur d'onde")
EXTENSIONS_EXCEL = {".xlsx", ".xls", ".xlsm"}
N_POINTS_MIN = 20


class ErreurLecture(ValueError):
    """Le fichier ne contient pas un spectre lisible."""


@dataclass
class Spectre:
    x: np.ndarray                      # décalage Raman (cm⁻¹), croissant, sans doublon
    y: np.ndarray                      # intensité (unité arbitraire)
    nom: str = ""
    format: str = "texte"              # texte, rruff, excel, tableau
    laser_nm: float | None = None      # lu dans le fichier si disponible
    meta: dict = field(default_factory=dict)
    avertissements: list = field(default_factory=list)

    @property
    def n_points(self) -> int:
        return len(self.x)


# ----------------------------------------------------------------------------- utilitaires

def _lire_octets(source) -> tuple[bytes, str]:
    """Renvoie (contenu, nom) pour un chemin, des octets ou un objet fichier."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), ""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise ErreurLecture(f"fichier introuvable : {p}")
        return p.read_bytes(), p.name
    if hasattr(source, "read"):
        contenu = source.read()
        if isinstance(contenu, str):
            contenu = contenu.encode("utf-8")
        return contenu, Path(getattr(source, "name", "") or "").name
    raise ErreurLecture(f"type d'entrée non pris en charge : {type(source).__name__}")


def _decoder(contenu: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            texte = contenu.decode(enc)
            if enc == "utf-16" and "\x00" in texte:
                continue
            return texte
        except UnicodeDecodeError:
            continue
    return contenu.decode("latin-1", errors="replace")


def _nombre(champ: str) -> float | None:
    champ = champ.strip().strip('"').strip("'")
    if not champ:
        return None
    try:
        return float(champ)
    except ValueError:
        try:
            return float(champ.replace(",", "."))
        except ValueError:
            return None


def _separer(ligne: str, sep: str | None) -> list[str]:
    if sep is None:
        return ligne.split()
    return [c for c in ligne.split(sep)]


def _choisir_separateur(lignes: list[str]) -> str | None:
    """Séparateur qui donne le plus souvent au moins deux nombres par ligne."""
    echantillon = lignes[:200]
    meilleur, score_max = None, -1
    for sep in ("\t", ";", ",", None):
        score = 0
        for l in echantillon:
            champs = [c for c in _separer(l, sep) if c.strip()]
            nums = [_nombre(c) for c in champs]
            if sum(v is not None for v in nums) >= 2:
                score += 1
        # à égalité, on préfère le séparateur explicite (évite de couper « 1,5 » en deux)
        if score > score_max:
            meilleur, score_max = sep, score
    return meilleur


def _laser_depuis_meta(meta: dict) -> float | None:
    for cle, val in meta.items():
        if any(k in cle.lower() for k in CLES_LASER):
            m = re.search(r"(\d{3}(?:[.,]\d+)?)", str(val))
            if m:
                v = float(m.group(1).replace(",", "."))
                if 200 <= v <= 1200:
                    return v
    return None


def _colonnes(entete: list[str] | None, n_col: int) -> tuple[int, int]:
    """Indices (axe, intensité) d'après l'en-tête s'il est parlant, sinon (0, 1)."""
    if entete:
        bas = [e.strip().lower() for e in entete]
        ix = next((i for i, e in enumerate(bas) if any(k in e for k in NOMS_AXE[:-1])), None)
        iy = next((i for i, e in enumerate(bas) if i != ix and any(k in e for k in NOMS_INTENSITE[:-1])), None)
        if ix is not None and iy is not None and max(ix, iy) < n_col:
            return ix, iy
    return 0, 1


def _monotone(v: np.ndarray) -> float:
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return 0.0
    return max((d > 0).mean(), (d < 0).mean())


# ----------------------------------------------------------------------------- lecture

def _tableau_depuis_texte(texte: str):
    meta, lignes, entete = {}, [], None
    for brute in texte.splitlines():
        l = brute.strip()
        if not l:
            continue
        if l.startswith("#") or l.startswith("%") or l.startswith("//"):
            corps = l.lstrip("#%/ ").strip()
            if "=" in corps:
                k, v = corps.split("=", 1)
                meta[k.strip()] = v.strip()
            elif ":" in corps:
                k, v = corps.split(":", 1)
                meta[k.strip()] = v.strip()
            continue
        lignes.append(l)
    if not lignes:
        raise ErreurLecture("aucune donnée trouvée dans le fichier")

    sep = _choisir_separateur(lignes)
    lignes_num = []
    for l in lignes:
        champs = [c for c in _separer(l, sep) if c.strip() != ""]
        nums = [_nombre(c) for c in champs]
        if sum(v is not None for v in nums) >= 2 and nums[0] is not None:
            lignes_num.append([v if v is not None else np.nan for v in nums])
        elif not lignes_num and entete is None:
            entete = champs                        # première ligne non numérique avant les données
        elif not lignes_num:
            k = l.split("=", 1) if "=" in l else l.split(":", 1)
            if len(k) == 2:
                meta[k[0].strip()] = k[1].strip()
    if not lignes_num:
        raise ErreurLecture("aucune ligne avec au moins deux nombres")
    n_col = max(len(r) for r in lignes_num)
    T = np.full((len(lignes_num), n_col), np.nan)
    for i, r in enumerate(lignes_num):
        T[i, :len(r)] = r
    return T, entete, meta


def _tableau_depuis_excel(contenu: bytes):
    import pandas as pd
    try:
        df = pd.read_excel(io.BytesIO(contenu), sheet_name=0)
    except Exception as e:  # format illisible ou dépendance manquante
        raise ErreurLecture(f"fichier Excel illisible : {e}") from e
    num = df.apply(pd.to_numeric, errors="coerce")
    garder = [c for c in num.columns if num[c].notna().mean() > 0.5]
    if len(garder) < 2:
        raise ErreurLecture("le fichier Excel ne contient pas deux colonnes numériques")
    return num[garder].to_numpy(float), [str(c) for c in garder], {}


def lire_spectre(source, nom: str | None = None) -> Spectre:
    """Lit un spectre Raman depuis un chemin, des octets ou un objet fichier.

    Lève ``ErreurLecture`` si le fichier ne contient pas au moins 20 points exploitables.
    """
    contenu, nom_fichier = _lire_octets(source)
    nom = nom or nom_fichier
    ext = Path(nom).suffix.lower()
    avert = []

    if ext in EXTENSIONS_EXCEL or contenu[:2] == b"PK":
        T, entete, meta = _tableau_depuis_excel(contenu)
        fmt = "excel"
    else:
        T, entete, meta = _tableau_depuis_texte(_decoder(contenu))
        fmt = "rruff" if any(k.upper().startswith("RRUFFID") for k in meta) else "texte"
        if entete and fmt == "texte":
            fmt = "tableau"

    ix, iy = _colonnes(entete, T.shape[1])
    n_int = T.shape[1] - 1
    if n_int > 1:
        avert.append(f"{n_int} colonnes d'intensité trouvées (carte ?) : seule la colonne {iy + 1} est lue")
    x, y = T[:, ix], T[:, iy]

    # colonnes inversées ? l'axe doit être monotone, l'intensité non
    if _monotone(x) < 0.9 and _monotone(y) >= 0.95:
        x, y = y, x
        avert.append("colonnes inversées détectées : la 2e colonne est prise comme axe")

    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < N_POINTS_MIN:
        raise ErreurLecture(f"seulement {len(x)} points exploitables (minimum {N_POINTS_MIN})")
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    x, idx = np.unique(x, return_index=True)
    y = y[idx]

    if x.max() < 100 or x.min() > 4000:
        avert.append(f"axe inhabituel ({x.min():.0f} à {x.max():.0f}) : est-il bien en cm⁻¹ ?")

    laser = _laser_depuis_meta(meta)
    return Spectre(x=x.astype(float), y=y.astype(float), nom=nom, format=fmt, laser_nm=laser,
                   meta=meta, avertissements=avert)
