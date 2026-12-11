"""Depile les cartographies Raman (VAMAS/Zenodo 10008276) non recuperees par
ajouter_sources_externes_2026-12.py (qui ne gardait que Sample 9 et Sample 10,
seuls echantillons au format simple 2 colonnes).

3 formats supplementaires sont geres ici :
  - "carte matrice" (Sample 1, 12, 14, 15, 16/Raw data) : une ligne = axe des
    nombres d'onde, les lignes suivantes = un pixel de la carte chacune.
    Sous-echantillonne (on ne garde pas les ~1000 pixels d'une carte,
    beaucoup trop correles entre eux).
  - "blocs concatenes" (Sample 17/Raw data) : un seul fichier empile les
    spectres de chaque pixel les uns apres les autres en 2 colonnes
    (wave, intensity), sans separateur ; un nouveau bloc commence quand le
    nombre d'onde "rebondit" vers le haut. Sous-echantillonne pareil.
  - "pixel unique transpose" (Sample 16/.../Extracted spectra/Flake */*.csv) :
    fichier deja reduit par les auteurs a un seul point de mesure (2 lignes :
    axe puis intensite). Garde directement, pas de sous-echantillonnage.

Usage:
    python scripts/depiler_cartes_vamas_2026-12.py --vamas-zip <zip>

N'ecrit jamais dans le zip/dossier de depart ; lit uniquement depuis le zip
en memoire (pas d'extraction sur disque necessaire ici).
"""

import argparse
import csv
import hashlib
import io
import re
import tempfile
import zipfile
from pathlib import Path

import openpyxl

COLONNES = [
    "spectre_id", "source", "dossier", "fichier_origine", "famille", "materiau",
    "couches", "substrat", "excitation_nm", "excitation_provenance",
    "temperature_K", "traite_par_auteurs", "echantillon", "defauts",
    "x_min", "x_max", "n_points", "pas_median", "licence", "md5", "remarque",
]

REPO = Path(__file__).resolve().parents[1]
SPECTRES_DIR = REPO / "data" / "stage" / "spectres"
METADATA_CSV = REPO / "data" / "stage" / "metadata.csv"
SOURCE = "Zenodo_10008276"
LICENCE = "Zenodo 10008276, CC BY 4.0 (a verifier sur la page)"
TARGET_PAR_CARTE = 20

REMARQUE_MAJ = (
    "VAMAS/TWA41 comparaison interlabo graphene CVD (Turner et al.); "
    "couches/substrat non confirmes depuis l'article. Chaque labo a soumis "
    "ses donnees dans un format different : Sample 9/10 = spectres bruts .txt "
    "simples (tous gardes) ; Sample 1/12/14/15/16(cartes brutes) = cartes "
    "hyperspectrales grande resolution, sous-echantillonnees a ~20 "
    "pixels/carte (correlation spatiale forte sinon) ; Sample 17 = spectres "
    "de chaque pixel concatenes dans un seul fichier, pareil sous-"
    "echantillonnes ; Sample 16/Extracted spectra = points deja reduits par "
    "les auteurs, gardes directement ; Sample 1/3/6/12/14/17(DA) et Sample 3/6 "
    "entiers = uniquement des pics deja ajustes (csv/xlsx), aucun spectre brut "
    "disponible."
)


def sanitize(nom: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", nom).strip("_")


def limiter_id(spectre_id: str, max_len: int = 90) -> str:
    if len(spectre_id) <= max_len:
        return spectre_id
    empreinte = hashlib.md5(spectre_id.encode()).hexdigest()[:8]
    return spectre_id[: max_len - 9] + "_" + empreinte


def ecrire_spectre(spectre_id: str, shifts: list, intensites: list) -> Path:
    dossier = SPECTRES_DIR / SOURCE
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{spectre_id}.csv"
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        f.write("shift_cm1,intensite\n")
        for x, y in zip(shifts, intensites):
            f.write(f"{x},{y}\n")
    return chemin


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def ligne_metadata(**kwargs) -> dict:
    ligne = {c: "" for c in COLONNES}
    ligne.update(kwargs)
    return ligne


def stats_spectre(shifts: list):
    n = len(shifts)
    x_min, x_max = min(shifts), max(shifts)
    pas = sorted(abs(b - a) for a, b in zip(shifts, shifts[1:])) if n > 1 else [0.0]
    pas_median = pas[len(pas) // 2]
    return x_min, x_max, n, pas_median


def pick_indices(n: int, target: int = TARGET_PAR_CARTE) -> list:
    if n <= target:
        return list(range(n))
    stride = max(1, round(n / target))
    return list(range(0, n, stride))


# ---------------------------------------------------------------------------
# Lecture bas niveau
# ---------------------------------------------------------------------------

def _csv_rows_from_bytes(data: bytes) -> list:
    text = data.decode("utf-8-sig", errors="replace")
    return list(csv.reader(io.StringIO(text)))


def _xlsx_rows(data: bytes) -> list:
    tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        wb = openpyxl.load_workbook(tmp.name, data_only=True, read_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
        return rows
    finally:
        try:
            Path(tmp.name).unlink()
        except PermissionError:
            pass


def _to_floats(row) -> list:
    out = []
    for c in row:
        if c in (None, ""):
            continue
        try:
            out.append(float(c))
        except (TypeError, ValueError):
            return None
    return out


def _find_wn_axis_row(rows: list) -> int:
    for idx in range(1, min(4, len(rows))):
        vals = _to_floats(rows[idx])
        if not vals or len(vals) < 20:
            continue
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        monotone = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        if monotone and -1500 <= vals[0] <= 5000 and 50 <= vals[-1] <= 5000:
            return idx
    return -1


# ---------------------------------------------------------------------------
# Format 1 : carte matrice (une ligne = axe, lignes suivantes = pixels)
# ---------------------------------------------------------------------------

def extraire_carte_matrice(rows: list):
    idx_axe = _find_wn_axis_row(rows)
    if idx_axe < 0:
        return None
    axe = _to_floats(rows[idx_axe])
    n_axe = len(axe)
    pixels = []
    for r in rows[idx_axe + 1:]:
        vals = _to_floats(r)
        if vals is None or len(vals) < n_axe - 2:
            continue
        pixels.append(vals[:n_axe])
    if len(pixels) < 1:
        return None
    return axe, pixels


def traiter_fichier_carte(num_sample: str, rel_path: str, rows: list, data_brute: bytes) -> list:
    res = extraire_carte_matrice(rows)
    if res is None:
        return []
    axe, pixels = res
    base = Path(rel_path).stem
    echantillon = f"VAMAS_Sample_{num_sample}__{sanitize(base)}"
    md5 = md5_bytes(data_brute)
    lignes = []
    for i in pick_indices(len(pixels)):
        inten = pixels[i]
        n = min(len(axe), len(inten))
        shifts, intens = axe[:n], inten[:n]
        spectre_id = limiter_id(f"{SOURCE}__{sanitize(base)}_px{i}")
        ecrire_spectre(spectre_id, shifts, intens)
        x_min, x_max, npts, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=SOURCE, dossier=str(Path(rel_path).parent),
            fichier_origine=Path(rel_path).name, famille="carbone", materiau="graphene",
            couches="inconnu", substrat="inconnu", excitation_nm="", excitation_provenance="inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=npts, pas_median=pas,
            licence=LICENCE, md5=md5,
            remarque=f"carte depilee, pixel {i}/{len(pixels)} (sous-echantillonnage stride ~{max(1, round(len(pixels)/TARGET_PAR_CARTE))})",
        ))
    return lignes


# ---------------------------------------------------------------------------
# Format 2 : blocs concatenes (Sample 17) : (wave,intensity) repetes, un
# nouveau bloc commence quand wave remonte au lieu de redescendre.
# ---------------------------------------------------------------------------

def extraire_blocs_concatenes(rows: list):
    paires = []
    for r in rows:
        vals = _to_floats(r)
        if vals and len(vals) == 2:
            paires.append((vals[0], vals[1]))
    if len(paires) < 20:
        return []
    blocs = []
    courant = [paires[0]]
    for prev, cur in zip(paires, paires[1:]):
        if cur[0] > prev[0] + 1.0:
            blocs.append(courant)
            courant = [cur]
        else:
            courant.append(cur)
    blocs.append(courant)
    return [b for b in blocs if len(b) >= 20]


def traiter_fichier_blocs(num_sample: str, rel_path: str, rows: list, data_brute: bytes) -> list:
    blocs = extraire_blocs_concatenes(rows)
    if not blocs:
        return []
    base = Path(rel_path).stem
    echantillon = f"VAMAS_Sample_{num_sample}__{sanitize(base)}"
    md5 = md5_bytes(data_brute)
    lignes = []
    for i in pick_indices(len(blocs)):
        bloc = blocs[i]
        shifts = [p[0] for p in bloc]
        intens = [p[1] for p in bloc]
        spectre_id = limiter_id(f"{SOURCE}__{sanitize(base)}_bloc{i}")
        ecrire_spectre(spectre_id, shifts, intens)
        x_min, x_max, npts, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=SOURCE, dossier=str(Path(rel_path).parent),
            fichier_origine=Path(rel_path).name, famille="carbone", materiau="graphene",
            couches="inconnu", substrat="inconnu", excitation_nm="", excitation_provenance="inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=npts, pas_median=pas,
            licence=LICENCE, md5=md5,
            remarque=f"bloc depile (fichier concatene pixel par pixel), bloc {i}/{len(blocs)} "
                     f"(sous-echantillonnage stride ~{max(1, round(len(blocs)/TARGET_PAR_CARTE))})",
        ))
    return lignes


# ---------------------------------------------------------------------------
# Format 3 : pixel unique transpose (Sample 16/Extracted spectra) : 2 lignes,
# deja reduit par les auteurs -> garde directement.
# ---------------------------------------------------------------------------

def traiter_fichier_pixel_unique(num_sample: str, rel_path: str, rows: list, data_brute: bytes) -> list:
    if len(rows) < 2:
        return []
    axe = _to_floats(rows[0])
    inten = _to_floats(rows[1])
    if not axe or not inten or len(axe) < 20:
        return []
    n = min(len(axe), len(inten))
    shifts, intens = axe[:n], inten[:n]
    flake = Path(rel_path).parent.name
    base = Path(rel_path).stem
    echantillon = f"VAMAS_Sample_{num_sample}__{sanitize(flake)}"
    spectre_id = limiter_id(f"{SOURCE}__{sanitize(str(Path(rel_path).parent / base))}")
    ecrire_spectre(spectre_id, shifts, intens)
    x_min, x_max, npts, pas = stats_spectre(shifts)
    return [ligne_metadata(
        spectre_id=spectre_id, source=SOURCE, dossier=str(Path(rel_path).parent),
        fichier_origine=Path(rel_path).name, famille="carbone", materiau="graphene",
        couches="inconnu", substrat="inconnu", excitation_nm="", excitation_provenance="inconnu",
        temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
        defauts="inconnu", x_min=x_min, x_max=x_max, n_points=npts, pas_median=pas,
        licence=LICENCE, md5=md5_bytes(data_brute),
        remarque="point de mesure deja extrait/reduit par les auteurs (pas de sous-echantillonnage necessaire)",
    )]


# ---------------------------------------------------------------------------
# Inventaire explicite des fichiers a traiter par sample (etabli par
# inspection manuelle du zip, cf. rapport_extraction.txt)
# ---------------------------------------------------------------------------

CARTES = {
    "1": [
        "Sample 1/Data/ECEG-1_A_spectra.csv", "Sample 1/Data/ECEG-1_B_spectra.csv",
        "Sample 1/Data/ECEG-1_C_spectra.csv", "Sample 1/Data/ECEG-1_D_spectra.csv",
        "Sample 1/Data/ECEG-1_E_spectra.csv", "Sample 1/Data/MEG_1_A_spectra.csv",
        "Sample 1/Data/MEG_1_B_spectra.csv",
        # MEG_1_C_spectra.csv ecarte : matrice transposee (axe en colonne, pas
        # en ligne), format different, non gere ici.
    ],
    "12": [
        "Sample 12/Data files/ECEG-12_1.csv", "Sample 12/Data files/ECEG-12_2.csv",
        "Sample 12/Data files/ECEG-12_3.csv", "Sample 12/Data files/ECEG-12_4.csv",
        "Sample 12/Data files/ECEG-12_5.csv", "Sample 12/Data files/MEG-12_AB.csv",
        "Sample 12/Data files/MEG-12_CB.csv",
    ],
    "14": [
        "Sample 14/Data/ECEG-14_A.csv", "Sample 14/Data/ECEG-14_B.csv",
        "Sample 14/Data/ECEG-14_C.csv", "Sample 14/Data/ECEG-14_D.csv",
        "Sample 14/Data/ECEG-14_E.csv", "Sample 14/Data/MEG-14_1.csv",
        "Sample 14/Data/MEG-14_2.csv", "Sample 14/Data/MEG-14_3.csv",
        "Sample 14/Data/MEG-14_4.csv",
    ],
    "15": [
        "Sample 15/Results/Raw_data/ECEG/ECEG-15_A.csv", "Sample 15/Results/Raw_data/ECEG/ECEG-15_B.csv",
        "Sample 15/Results/Raw_data/ECEG/ECEG-15_C.csv", "Sample 15/Results/Raw_data/ECEG/ECEG-15_D.csv",
        "Sample 15/Results/Raw_data/ECEG/ECEG-15_E.csv", "Sample 15/Results/Raw_data/MEG/MEG-15_1.csv",
        "Sample 15/Results/Raw_data/MEG/MEG-15_2.csv", "Sample 15/Results/Raw_data/MEG/MEG-15_3.csv",
    ],
    "16": [
        "Sample 16/1. Raw data/ECEG-16/ECEG-16_1_20230121.csv", "Sample 16/1. Raw data/ECEG-16/ECEG-16_2_20230121.csv",
        "Sample 16/1. Raw data/ECEG-16/ECEG-16_3_20230121.csv", "Sample 16/1. Raw data/ECEG-16/ECEG-16_4_20230121.csv",
        "Sample 16/1. Raw data/ECEG-16/ECEG-16_5_20230121.csv", "Sample 16/1. Raw data/MEG-16/MEG-16_1_20230120.csv",
        "Sample 16/1. Raw data/MEG-16/MEG-16_2_20230120.csv", "Sample 16/1. Raw data/MEG-16/MEG-16_3_20230120.csv",
    ],
}

BLOCS_CONCATENES = {
    "17": [
        "Sample 17/Raw data/ECEG/ECEG-17_1.csv", "Sample 17/Raw data/ECEG/ECEG-17_2.xlsx",
        "Sample 17/Raw data/ECEG/ECEG-17_3.csv", "Sample 17/Raw data/ECEG/ECEG-17_4.csv",
        "Sample 17/Raw data/ECEG/ECEG-17_5.csv", "Sample 17/Raw data/MEG/MEG-17_1.csv",
        "Sample 17/Raw data/MEG/MEG-17_2.csv", "Sample 17/Raw data/MEG/MEG-17_3.csv",
        "Sample 17/Raw data/MEG/MEG-17_4.csv", "Sample 17/Raw data/MEG/MEG-17_5.xlsx",
        # PS-20230208.csv / PS-20230213.csv ecartes : standard de calibration
        # polystyrene, pas un echantillon de materiau.
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vamas-zip", type=Path, required=True)
    args = parser.parse_args()

    z = zipfile.ZipFile(args.vamas_zip)
    toutes_lignes = []

    for num_sample, fichiers in CARTES.items():
        for rel in fichiers:
            data = z.read(rel)
            ext = rel.rsplit(".", 1)[-1].lower()
            rows = _xlsx_rows(data) if ext == "xlsx" else _csv_rows_from_bytes(data)
            toutes_lignes += traiter_fichier_carte(num_sample, rel, rows, data)

    for num_sample, fichiers in BLOCS_CONCATENES.items():
        for rel in fichiers:
            data = z.read(rel)
            ext = rel.rsplit(".", 1)[-1].lower()
            rows = _xlsx_rows(data) if ext == "xlsx" else _csv_rows_from_bytes(data)
            toutes_lignes += traiter_fichier_blocs(num_sample, rel, rows, data)

    for rel in z.namelist():
        if rel.startswith("Sample 16/1. Raw data/ECEG-16/Extracted spectra/") and rel.endswith(".csv"):
            data = z.read(rel)
            rows = _csv_rows_from_bytes(data)
            toutes_lignes += traiter_fichier_pixel_unique("16", rel, rows, data)

    with open(METADATA_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLONNES)
        for ligne in toutes_lignes:
            writer.writerow(ligne)

    # Met a jour la remarque des lignes Zenodo_10008276 existantes (Sample
    # 9/10), devenue fausse maintenant que d'autres samples sont couverts.
    lignes_existantes = []
    with open(METADATA_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row["source"] == SOURCE and "seuls 2 des 12" in row.get("remarque", ""):
                row["remarque"] = REMARQUE_MAJ
            lignes_existantes.append(row)
    with open(METADATA_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(lignes_existantes)

    print(f"TOTAL: {len(toutes_lignes)} nouveaux spectres ajoutes (cartes depilees)")
    print(f"TOTAL data/stage apres maj: {len(lignes_existantes)} lignes de metadata")


if __name__ == "__main__":
    main()
