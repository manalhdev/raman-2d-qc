import io

import numpy as np
import pytest

from raman_qc.lecture import ErreurLecture, Spectre, lire_spectre

LIGNES = [(100.0 + i, 10.0 + (i % 7)) for i in range(50)]


def ecrire(tmp_path, nom, texte):
    p = tmp_path / nom
    p.write_text(texte, encoding="utf-8")
    return p


def test_rruff(rruff):
    s = lire_spectre(rruff / "R050209_MoS2_532nm_raw.txt")
    assert isinstance(s, Spectre)
    assert s.format == "rruff" and s.laser_nm == 532.0
    assert s.n_points > 3000 and np.all(np.diff(s.x) > 0)


def test_csv_avec_entete(tmp_path):
    p = ecrire(tmp_path, "a.csv", "shift_cm1,intensite\n" + "\n".join(f"{x},{y}" for x, y in LIGNES))
    s = lire_spectre(p)
    assert s.n_points == 50 and s.x[0] == 100.0 and s.y[0] == 10.0 and s.format == "tableau"


def test_point_virgule_et_virgule_decimale(tmp_path):
    texte = "\n".join(f"{x:.1f};{y:.2f}".replace(".", ",") for x, y in LIGNES)
    s = lire_spectre(ecrire(tmp_path, "b.csv", texte))
    assert s.n_points == 50 and s.x[1] == pytest.approx(101.0)


def test_tabulation_sans_entete_et_commentaires(tmp_path):
    texte = "# Laser: 633 nm\n# acquisition 10 s\n" + "\n".join(f"{x}\t{y}" for x, y in LIGNES)
    s = lire_spectre(ecrire(tmp_path, "c.txt", texte))
    assert s.n_points == 50 and s.laser_nm == 633.0


def test_espaces_et_ordre_decroissant(tmp_path):
    texte = "\n".join(f"{x}   {y}" for x, y in reversed(LIGNES))
    s = lire_spectre(ecrire(tmp_path, "d.dat", texte))
    assert np.all(np.diff(s.x) > 0) and s.x[0] == 100.0


def test_colonnes_inversees(tmp_path):
    texte = "\n".join(f"{y},{x}" for x, y in LIGNES)
    s = lire_spectre(ecrire(tmp_path, "e.csv", texte))
    assert s.x[0] == 100.0 and any("inversées" in a for a in s.avertissements)


def test_carte_plusieurs_colonnes(tmp_path):
    texte = "\n".join(f"{x},{y},{y * 2},{y * 3}" for x, y in LIGNES)
    s = lire_spectre(ecrire(tmp_path, "f.csv", texte))
    assert s.y[0] == 10.0 and any("colonnes" in a for a in s.avertissements)


def test_objet_fichier_et_octets(tmp_path):
    texte = "\n".join(f"{x},{y}" for x, y in LIGNES)
    assert lire_spectre(io.BytesIO(texte.encode())).n_points == 50
    assert lire_spectre(texte.encode()).n_points == 50
    assert lire_spectre(io.StringIO(texte)).n_points == 50


def test_excel(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    p = tmp_path / "g.xlsx"
    pd.DataFrame(LIGNES, columns=["Raman shift (cm-1)", "Intensity"]).to_excel(p, index=False)
    s = lire_spectre(p)
    assert s.format == "excel" and s.n_points == 50


def test_fichier_sans_spectre(tmp_path):
    with pytest.raises(ErreurLecture):
        lire_spectre(ecrire(tmp_path, "h.txt", "ceci n'est pas un spectre\nni ceci"))


def test_trop_peu_de_points(tmp_path):
    with pytest.raises(ErreurLecture):
        lire_spectre(ecrire(tmp_path, "i.csv", "1,2\n3,4\n5,6"))


def test_fichier_absent(tmp_path):
    with pytest.raises(ErreurLecture):
        lire_spectre(tmp_path / "absent.txt")
