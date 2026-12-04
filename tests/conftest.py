"""Spectres de référence pour les tests : fichiers RRUFF du dépôt et spectres synthétiques."""
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
RRUFF = RACINE / "data" / "sources" / "rruff"


def lorentz(x, centre, largeur, hauteur):
    return hauteur * (largeur / 2) ** 2 / ((x - centre) ** 2 + (largeur / 2) ** 2)


@pytest.fixture
def axe():
    return np.arange(100.0, 3200.0, 1.0)


@pytest.fixture
def synthetique(axe):
    """Fabrique un spectre synthétique (lorentziennes + fond + bruit fixé)."""
    def fabrique(pics, bruit=0.003, graine=0):
        rng = np.random.default_rng(graine)
        y = 0.2 + 1e-4 * axe + sum(lorentz(axe, *p) for p in pics)
        return axe, y + rng.normal(0, bruit, len(axe))
    return fabrique


@pytest.fixture
def rruff():
    if not RRUFF.exists():
        pytest.skip("data/sources/rruff absent")
    return RRUFF
