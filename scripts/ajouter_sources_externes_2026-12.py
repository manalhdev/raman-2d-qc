"""Ajoute 4 nouvelles sources externes a data/stage (graphene CVD interlabo,
graphite rhomboedrique, graphite nucleaire ET-10, WS2 en matrice epoxy).

Usage:
    python scripts/ajouter_sources_externes_2026-12.py --vamas-zip <zip> \
        --graphite-rhombo-zip <zip> --nuclear-graphite-zip <zip> --ws2-xlsx <xlsx> \
        [--extract-dir <dossier_temporaire>]

Les zips sont extraits dans --extract-dir (jamais dans le repo), puis les
spectres retenus sont copies sous data/stage/spectres/<Source>/ et les
metadonnees ajoutees a data/stage/metadata.csv.
"""

import argparse
import csv
import hashlib
import re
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


def md5_fichier(chemin: Path) -> str:
    return hashlib.md5(chemin.read_bytes()).hexdigest()


def sanitize(nom: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", nom).strip("_")


def limiter_id(spectre_id: str, max_len: int = 80) -> str:
    """Raccourcit un identifiant trop long (limite de chemin Windows) en
    gardant un hash du nom complet pour rester unique."""
    if len(spectre_id) <= max_len:
        return spectre_id
    empreinte = hashlib.md5(spectre_id.encode()).hexdigest()[:8]
    return spectre_id[: max_len - 9] + "_" + empreinte


def ecrire_spectre(source: str, spectre_id: str, shifts: list, intensites: list) -> Path:
    dossier = SPECTRES_DIR / source
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{spectre_id}.csv"
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        f.write("shift_cm1,intensite\n")
        for x, y in zip(shifts, intensites):
            f.write(f"{x},{y}\n")
    return chemin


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


# ---------------------------------------------------------------------------
# 1) VAMAS / Zenodo 10008276 : graphene CVD, comparaison interlabo (12 labos)
# ---------------------------------------------------------------------------

def traiter_vamas(zip_path: Path, extract_dir: Path) -> list:
    source = "Zenodo_10008276"
    dest = extract_dir / "vamas"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)

    lignes = []
    fichiers = sorted(dest.rglob("*.txt"))
    for fichier in fichiers:
        rel = fichier.relative_to(dest)
        parties = rel.parts
        if not parties or not parties[0].startswith("Sample"):
            continue
        num_sample = parties[0].replace("Sample ", "").strip()
        parent = fichier.parent.name
        echantillon = f"VAMAS_Sample_{num_sample}__{sanitize(parent)}"

        try:
            lignes_brutes = fichier.read_text(encoding="utf-8", errors="ignore").splitlines()
            shifts, intens = [], []
            for l in lignes_brutes:
                l = l.strip()
                if not l:
                    continue
                parts = re.split(r"[\t,]+", l)
                if len(parts) < 2:
                    continue
                shifts.append(float(parts[0]))
                intens.append(float(parts[1]))
        except (ValueError, UnicodeDecodeError):
            continue
        if len(shifts) < 10:
            continue

        excitation_nm = ""
        m = re.search(r"\b(488|514|532|633|785)\b", str(rel))
        if m:
            excitation_nm = float(m.group(1))

        spectre_id = limiter_id(f"{source}__{sanitize(str(rel.with_suffix('')))}")
        ecrire_spectre(source, spectre_id, shifts, intens)
        x_min, x_max, n, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=source, dossier=str(rel.parent),
            fichier_origine=fichier.name, famille="carbone", materiau="graphene",
            couches="inconnu", substrat="inconnu",
            excitation_nm=excitation_nm, excitation_provenance="nom_fichier" if excitation_nm else "inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=n, pas_median=pas,
            licence="Zenodo 10008276, CC BY 4.0 (a verifier sur la page)",
            md5=md5_fichier(fichier),
            remarque="VAMAS/TWA41 comparaison interlabo graphene CVD (Turner et al.); "
                     "couches/substrat non confirmes depuis l'article, seuls 2 des 12 "
                     "echantillons (Sample 9, Sample 10) avaient des spectres bruts .txt "
                     "exploitables, les autres n'ont que des pics ajustes (csv/xlsx) ou images",
        ))
    return lignes


# ---------------------------------------------------------------------------
# 2) Zenodo 10931524 : graphite rhomboedrique (zrbyte/ramantools)
# ---------------------------------------------------------------------------

def _lire_deux_colonnes(lignes_brutes: list):
    shifts, intens = [], []
    for l in lignes_brutes:
        l = l.strip()
        if not l:
            continue
        parts = re.split(r"[\t]+", l)
        if len(parts) < 2:
            continue
        try:
            shifts.append(float(parts[0]))
            intens.append(float(parts[1]))
        except ValueError:
            return None
    return (shifts, intens) if len(shifts) >= 10 else None


def _lire_witec_txt(fichier: Path):
    """Parse un export ASCII WITec: cherche [Data], saute 2 lignes d'entete,
    lit le reste en shift/intensite separes par tabulation. Si le fichier n'a
    pas d'entete (export brut deja depouille), le lit directement comme 2
    colonnes."""
    lignes = fichier.read_text(encoding="utf-8", errors="ignore").splitlines()
    try:
        idx = next(i for i, l in enumerate(lignes) if l.strip() == "[Data]")
    except StopIteration:
        return _lire_deux_colonnes(lignes)
    return _lire_deux_colonnes(lignes[idx + 3:])


def traiter_graphite_rhombo(zip_path: Path, extract_dir: Path) -> list:
    source = "Zenodo_10931524"
    dest = extract_dir / "graphite_rhombo"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)

    lignes = []
    for fichier in sorted(dest.rglob("*.txt")):
        if fichier.name.endswith("--Information.txt"):
            continue
        resultat = _lire_witec_txt(fichier)
        if resultat is None:
            continue
        shifts, intens = resultat
        rel = fichier.relative_to(dest)

        excitation_nm = ""
        m = re.search(r"\b(488|514|532|633|785)\b", str(rel))
        if m:
            excitation_nm = float(m.group(1))

        couches = "inconnu"
        m = re.search(r"(\d+)\s*[Ll]ayer", fichier.stem)
        if m:
            couches = f"{m.group(1)}L"

        m_flg = re.search(r"(FLG_\d+)", fichier.stem)
        echantillon = f"{source}_{m_flg.group(1)}" if m_flg else f"{source}_{sanitize(rel.parts[0])}"

        spectre_id = limiter_id(f"{source}__{sanitize(str(rel.with_suffix('')))}")
        ecrire_spectre(source, spectre_id, shifts, intens)
        x_min, x_max, n, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=source, dossier=str(rel.parent),
            fichier_origine=fichier.name, famille="carbone", materiau="graphite",
            couches=couches, substrat="inconnu",
            excitation_nm=excitation_nm, excitation_provenance="nom_fichier" if excitation_nm else "inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=n, pas_median=pas,
            licence="Zenodo 10931524, CC BY-SA 4.0",
            md5=md5_fichier(fichier),
            remarque="flocons de graphite peu-couches, empilement rhomboedrique vs "
                     "hexagonal (zrbyte/ramantools); couches lues du nom de fichier "
                     "quand disponible, sinon inconnu",
        ))
    return lignes


# ---------------------------------------------------------------------------
# 3) Mendeley n8w8w3fhhp v4 : graphite nucleaire ET-10
# ---------------------------------------------------------------------------

def traiter_graphite_nucleaire(zip_path: Path, extract_dir: Path) -> list:
    source = "Mendeley_n8w8w3fhhp_v4"
    dest = extract_dir / "nuclear_graphite"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)

    lignes = []
    for fichier in sorted(dest.rglob("*.txt")):
        if "Raw Raman spectroscopy data" not in str(fichier):
            continue
        try:
            shifts, intens = [], []
            for l in fichier.read_text(encoding="utf-8", errors="ignore").splitlines():
                l = l.strip()
                if not l:
                    continue
                parts = re.split(r"[\s]+", l)
                if len(parts) < 2:
                    continue
                shifts.append(float(parts[0]))
                intens.append(float(parts[1]))
        except ValueError:
            continue
        if len(shifts) < 10:
            continue

        rel = fichier.relative_to(dest)
        condition = rel.parts[-2] if len(rel.parts) >= 2 else "inconnu"
        echantillon = f"{source}_{sanitize(condition)}"

        spectre_id = limiter_id(f"{source}__{sanitize(condition)}__{sanitize(fichier.stem)}")
        ecrire_spectre(source, spectre_id, shifts, intens)
        x_min, x_max, n, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=source, dossier=str(rel.parent),
            fichier_origine=fichier.name, famille="carbone", materiau="graphite",
            couches="massif", substrat="aucun (graphite massif)",
            excitation_nm="", excitation_provenance="inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=echantillon,
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=n, pas_median=pas,
            licence="Mendeley Data n8w8w3fhhp v4, CC BY 4.0",
            md5=md5_fichier(fichier),
            remarque="graphite nucleaire ET-10, essais d'auto-lubrification sous "
                     "argon a haute temperature; longueur d'onde laser non documentee",
        ))
    return lignes


# ---------------------------------------------------------------------------
# 4) Mendeley bjkct6pwx5 v4 : WS2 en matrice epoxy
# ---------------------------------------------------------------------------

def traiter_ws2_epoxy(xlsx_path: Path) -> list:
    source = "Mendeley_bjkct6pwx5_v4"
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    lignes_brutes = list(ws.iter_rows(values_only=True))
    entete = lignes_brutes[0]
    donnees = lignes_brutes[1:]

    nb_paires = len(entete) // 2
    lignes = []
    for i in range(nb_paires):
        col_x, col_y = 2 * i, 2 * i + 1
        nom_echantillon = str(entete[col_x]).replace(" wavenumber", "").strip()
        shifts, intens = [], []
        for ligne in donnees:
            x, y = ligne[col_x], ligne[col_y]
            if x is None or y is None:
                continue
            if x == 0 and y == 0:
                continue
            shifts.append(float(x))
            intens.append(float(y))
        if len(shifts) < 10:
            continue

        spectre_id = f"{source}__{sanitize(nom_echantillon)}"
        ecrire_spectre(source, spectre_id, shifts, intens)
        x_min, x_max, n, pas = stats_spectre(shifts)
        lignes.append(ligne_metadata(
            spectre_id=spectre_id, source=source, dossier=".",
            fichier_origine="Raw Raman Spectras.xlsx", famille="TMD", materiau="WS2",
            couches="inconnu", substrat="matrice epoxy",
            excitation_nm="", excitation_provenance="inconnu",
            temperature_K="", traite_par_auteurs="False", echantillon=f"{source}_{sanitize(nom_echantillon)}",
            defauts="inconnu", x_min=x_min, x_max=x_max, n_points=n, pas_median=pas,
            licence="Mendeley Data bjkct6pwx5 v4, CC BY 4.0",
            md5=md5_fichier(xlsx_path),
            remarque=f"WS2 en matrice epoxy, echantillon '{nom_echantillon}' "
                     "(AA = fraction/traitement non detaille dans les metadonnees)",
        ))
    return lignes


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vamas-zip", type=Path, required=True)
    parser.add_argument("--graphite-rhombo-zip", type=Path, required=True)
    parser.add_argument("--nuclear-graphite-zip", type=Path, required=True)
    parser.add_argument("--ws2-xlsx", type=Path, required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    args = parser.parse_args()

    args.extract_dir.mkdir(parents=True, exist_ok=True)

    toutes_lignes = []
    toutes_lignes += traiter_vamas(args.vamas_zip, args.extract_dir)
    toutes_lignes += traiter_graphite_rhombo(args.graphite_rhombo_zip, args.extract_dir)
    toutes_lignes += traiter_graphite_nucleaire(args.nuclear_graphite_zip, args.extract_dir)
    toutes_lignes += traiter_ws2_epoxy(args.ws2_xlsx)

    with open(METADATA_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLONNES)
        for ligne in toutes_lignes:
            writer.writerow(ligne)

    par_source = {}
    for l in toutes_lignes:
        par_source[l["source"]] = par_source.get(l["source"], 0) + 1
    for source, n in sorted(par_source.items()):
        print(f"{source}: {n} spectres ajoutes")
    print(f"TOTAL: {len(toutes_lignes)} spectres ajoutes")


if __name__ == "__main__":
    main()
