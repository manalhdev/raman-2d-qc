import json
import subprocess
import sys


def lancer(*args):
    return subprocess.run([sys.executable, "-m", "raman_qc", *args], capture_output=True, text=True)


def test_predire_texte(rruff):
    p = lancer("predire", str(rruff / "R050209_MoS2_532nm_raw.txt"), "--methode", "regle")
    assert p.returncode == 0 and "MoS2" in p.stdout


def test_predire_json_plusieurs_fichiers(rruff):
    fichiers = [str(rruff / f) for f in ("R050209_MoS2_532nm_raw.txt", "R070616_WS2_532nm_raw.txt")]
    p = lancer("predire", *fichiers, "--json")
    assert p.returncode == 0
    lignes = [json.loads(l) for l in p.stdout.splitlines()]
    assert [l["materiau"] for l in lignes] == ["MoS2", "WS2"]


def test_fichier_illisible(rruff):
    p = lancer("predire", str(rruff / "README_rruff.txt"))
    assert p.returncode == 1 and "README_rruff.txt" in p.stderr


def test_version():
    p = lancer("--version")
    assert p.returncode == 0 and "raman_qc" in p.stdout
