"""Point d'entrée unique : ``predire(spectre) → {famille, materiau, couches, qualite, purete, confiance, …}``.

Format commun fixé pour toute l'équipe (tâche 4) :

    {
      "famille":   "TMD" | "carbone" | "h-BN" | "autre" | "substrat seul" | "inconnu",
      "materiau":  "MoS2" | "WS2" | "MoSe2" | "WSe2" | "graphene" | "graphite" | "oxyde de graphene" | "h-BN" | "inconnu",
      "couches":   "1L" | "2L" | "3-4L" | ">=2L" | "massif" | None,
      "qualite":   carbone : {"verdict", "diagnostic", "ID_IG", "largeur_G", "I2D_IG", "type_defaut",
                   "distance_defauts_nm" (graphène) ou "taille_cristallites_nm" (graphite), …}, sinon None,
      "purete":    carbone : {"verdict"} (oxyde, carbone très désordonné, résidus de PMMA, aucune impureté), sinon None,
      "confiance": probabilité du réseau pour le matériau retenu (0 à 1) quand c'est le réseau qui décide,
                   None quand c'est la règle (la règle ne donne pas de probabilité),
      "decision":  "regle" | "reseau",
      "avis_reseau": {"materiau", "probabilite"} en mode hybride (ce que le réseau aurait répondu), sinon None,
      "methode":   "regle" | "hybride",
      "pics":      [{"position", "hauteur", "largeur"}, ...],     # cm⁻¹, après recalage silicium
      "avertissements": [...],
      "version":   "x.y.z",
    }

La confiance n'est pas calibrée (voir la tâche 3, ECE) : c'est la probabilité brute du réseau.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import __version__
from .couches import estimer_couches
from .identification import FAMILLE_DE, Reseau, combiner, identifier_par_regle, variables_reseau
from .lecture import Spectre, lire_spectre
from .pics import preparer
from .qualite import ajuster_carbone, mesurer_purete, mesurer_qualite

# Sur data/stage, les vrais décalages silicium valent 0,7 à 3,7 cm⁻¹ ; au-delà (8,7 et 12,7 cm⁻¹ sur deux
# spectres de carbone sans silicium visible), le « pic du silicium » est du bruit et décalerait le G.
DECALAGE_MAX_AJUSTEMENT = 5.0

__all__ = ["predire", "METHODES"]

METHODES = ("hybride", "regle")
LASER_REFERENCE = 532.0
_reseaux: dict = {}


def _reseau(chemin=None) -> Reseau | None:
    cle = str(chemin)
    if cle not in _reseaux:
        _reseaux[cle] = Reseau(chemin) if Reseau.disponible(chemin) else None
    return _reseaux[cle]


def _arrondir_pics(pics):
    return [{"position": round(p["position"], 1), "hauteur": float(f"{p['hauteur']:.4g}"),
             "largeur": round(p["largeur"], 1)} for p in pics]


def predire(source, y=None, *, methode: str = "hybride", laser_nm: float | None = None,
            poids_reseau: str | Path | None = None, details: bool = False) -> dict:
    """Analyse un spectre Raman.

    Paramètres
    ----------
    source : chemin, objet fichier, octets, ``Spectre``, ou tableau des nombres d'onde (cm⁻¹) si ``y`` est donné.
    y : intensités, si ``source`` est le tableau des nombres d'onde.
    methode : « hybride » (règle + réseau, par défaut) ou « regle » (règle seule, sans apprentissage).
    laser_nm : longueur d'onde du laser, si le fichier ne l'indique pas.
    poids_reseau : fichier de poids à utiliser à la place de celui du package.
    details : ajoute le spectre préparé (« spectre » : grille et intensité corrigée) pour les graphiques.
    """
    if methode not in METHODES:
        raise ValueError(f"methode doit valoir {METHODES}, pas {methode!r}")

    if y is not None:
        sp = Spectre(x=np.asarray(source, float), y=np.asarray(y, float), format="tableaux")
    elif isinstance(source, Spectre):
        sp = source
    else:
        sp = lire_spectre(source)
    avert = list(sp.avertissements)
    laser = laser_nm if laser_nm is not None else sp.laser_nm

    prep = preparer(sp.x, sp.y)
    res = {"famille": "inconnu", "materiau": "inconnu", "couches": None, "qualite": None, "purete": None,
           "confiance": None, "decision": "regle", "avis_reseau": None, "methode": methode, "pics": _arrondir_pics(prep.pics),
           "avertissements": avert, "version": __version__}
    if details:
        res["spectre"] = {"grille": prep.grille, "intensite": prep.corrige}

    if prep.masque_valide.sum() < 20:
        avert.append("moins de 20 points entre 50 et 3 200 cm⁻¹ : spectre hors de la plage analysée")
        return res
    if prep.substrat_seul:
        res["famille"] = "substrat seul"
        avert.append("aucun pic en dehors du silicium : la mesure semble prise à côté de l'échantillon")
        return res

    regle = identifier_par_regle(prep)
    materiau, decision, confiance = regle["materiau"], "regle", None

    if methode == "hybride":
        reseau = _reseau(poids_reseau)
        if reseau is None:
            avert.append("poids du réseau introuvables : règle seule utilisée (python -m raman_qc entrainer-reseau)")
            res["methode"] = "regle"
        else:
            _, P = reseau.probabilites(variables_reseau(prep, laser))
            p = P[0]
            mat_reseau = reseau.materiaux[int(p.argmax())]
            materiau, decision = combiner(regle["materiau"], mat_reseau, float(p.max()))
            res["avis_reseau"] = {"materiau": mat_reseau, "probabilite": round(float(p.max()), 3)}
            if decision == "reseau":
                confiance = round(float(p.max()), 3)

    famille = FAMILLE_DE.get(materiau, regle["famille"])
    # l'ajustement est fait sur l'axe recalé, sauf si le décalage est trop grand pour être réaliste
    recalage_fiable = abs(prep.decalage_silicium) <= DECALAGE_MAX_AJUSTEMENT
    ajust = (ajuster_carbone(sp.x, sp.y, laser, materiau,
                             prep.decalage_silicium if recalage_fiable else 0.0)
             if famille == "carbone" else None)
    res.update(famille=famille, materiau=materiau, decision=decision, confiance=confiance,
               couches=estimer_couches(famille, materiau, prep.pics, ajust),
               qualite=mesurer_qualite(famille, prep.pics, ajust, materiau),
               purete=mesurer_purete(famille, materiau, ajust))
    if details and ajust is not None:
        res["ajustement_carbone"] = ajust            # pour tracer_ajustement() dans la démo

    # avertissements utiles à la lecture du résultat
    if regle["ambigu"]:
        avert.append("famille ambiguë : deux familles ont des pics de hauteur proche")
    if regle["materiau_brut"] == "indetermine":
        avert.append("bande 2D non mesurée : impossible de distinguer graphène, graphite et oxyde")
    if laser is not None and abs(laser - LASER_REFERENCE) > 5:
        avert.append(f"laser à {laser:.0f} nm : les seuils de la règle sont fixés pour 532 nm")
    if laser is None:
        avert.append("longueur d'onde du laser inconnue : seuils de la règle prévus pour 532 nm")
    if famille == "carbone" and ajust is not None and not recalage_fiable:
        avert.append(f"décalage silicium de {prep.decalage_silicium:+.1f} cm⁻¹ peu réaliste : "
                     "l'ajustement du carbone est fait sur l'axe d'origine")
    if famille == "carbone" and ajust is None:
        avert.append("ajustement des pics D, G, 2D impossible : qualité estimée par la règle")
    q = res.get("qualite") or {}
    if laser is None and (q.get("distance_defauts_nm") is not None or q.get("taille_cristallites_nm") is not None):
        avert.append("laser inconnu : distance entre défauts et taille des cristallites calculées pour "
                     "532 nm (elles varient en λ⁴, à refaire avec la vraie longueur d'onde)")
    if abs(prep.decalage_silicium) > 0.5:
        avert.append(f"axe recalé de {prep.decalage_silicium:+.1f} cm⁻¹ sur le pic du silicium")
    if decision == "reseau" and confiance is not None and confiance < 0.9:
        avert.append("le réseau a décidé parce que la règle ne répondait pas, avec une confiance faible")
    if materiau == "graphene" and res["couches"] == ">=2L":
        avert.append("la bande 2D a la forme de plusieurs couches : vérifier qu'il ne s'agit pas de graphite")
    if decision == "regle" and res["avis_reseau"] and res["avis_reseau"]["materiau"] != materiau:
        avert.append(f"le réseau proposait {res['avis_reseau']['materiau']} "
                     f"(probabilité {res['avis_reseau']['probabilite']:.2f}) : la règle a été retenue")
    return res
