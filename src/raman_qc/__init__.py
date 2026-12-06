"""raman_qc : analyse de spectres Raman de matériaux 2D (projet PI² n°156).

Usage
-----
    from raman_qc import predire
    resultat = predire("spectre.txt")             # ou predire(x, y)

    python -m raman_qc predire spectre.txt         # en ligne de commande

Modules
-------
lecture        lecteur unique de fichiers (.txt, .csv, RRUFF, Zenodo, Excel) → Spectre
pics           préparation du spectre et détection des pics (chaîne de la règle)
regles         règle de décision experte (Samia), copie conforme du script d'origine
variables      variables physiques pour le réseau (Samia)
identification famille et matériau : règle, réseau (numpy) et hybride
couches        nombre de couches (règle ; à compléter par la tâche 1)
qualite        qualité et pureté du carbone (ajustement de Tasnim, repli sur la règle)
ajustement_carbone  ajustement lorentzien D, G, D′, 2D (Tasnim, PR #13)
reseau         entraînement du réseau et export des poids (torch)
api            predire(), format commun de sortie
degradations   dégradations contrôlées d'un spectre (bruit, décalage, intensité, fond,
               élargissement), pour les bancs de robustesse de la tâche 3

Modules des modèles appris sur le simulé (inchangés) : donnees, pretraitement, features, modeles,
evaluation, pipeline.
"""
__version__ = "0.5.0"

from .api import predire  # noqa: E402
from .lecture import Spectre, lire_spectre  # noqa: E402

__all__ = ["predire", "lire_spectre", "Spectre", "__version__"]
