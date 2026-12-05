# Tâche 3 — Robustesse et fiabilité (Pierre-Louis, 05/12)

Branche : `claude/robustesse-fiabilite` (basée sur `backend-predire`). Tout ce qui suit est
vérifiable en lançant les scripts listés ci-dessous.

## Pourquoi ce choix d'implémentation

La fiche d'avancement demande cette tâche "sur XGBoost et le CNN", les deux modèles de la
shortlist simulée (`data/v3`). Mais `docs/backend_predire.md` (tâche 4, la plus récente)
fixe explicitement le point d'intégration de la tâche 3 : *"(aucun fichier à remplacer) ;
appeler `predire(x, y_degrade, methode=…)` ; pour l'ECE, utiliser `confiance` et
`avis_reseau`"*. J'ai vérifié que l'ancienne piste était en réalité devenue inexploitable :
le jeu de spectres réels de `data/v3` n'a qu'une seule source dominante (Southampton, 289
spectres sur 528) et 6 des 7 autres sources n'ont qu'1 spectre chacune, sans aucun h-BN — un
découpage "par source" n'y est donc ni possible ni honnête. C'est exactement pour cela que
l'équipe est passée au jeu `data/stage` (1712 spectres réels, 12 sources, 101 h-BN) et au
backend `predire()`. J'ai donc suivi `docs/backend_predire.md` et validé les modèles
**actuels** du pipeline — la règle, et l'hybride règle+réseau qui a remplacé XGBoost/CNN —
plutôt que de ressusciter deux modèles devenus annexes sur un jeu de données trop pauvre.

## Ce que j'ai fait

- **`src/raman_qc/degradations.py`** : module de dégradations contrôlées, chacune de
  signature `degrader(x, y, niveau, rng) -> (x, y)` pour être appelée de façon uniforme :
  - `decalage` : décalage de l'axe en cm⁻¹ (−15 à +15 cm⁻¹) ;
  - `bruit` : bruit gaussien additif, paramétré par le rapport signal/bruit (dB) ;
  - `intensite` : mise à l'échelle de l'intensité (sous/sur-exposition) ;
  - `fond` : fond de fluorescence (décroissance exponentielle depuis le bord bleu) ;
  - `elargissement` : élargissement des pics (perte de résolution instrumentale).
- **`scripts/banc_robustesse.py`** : banc d'évaluation générique — prend un modèle en
  argument (par défaut `predire(x, y, methode="regle")`, conformément à
  `docs/backend_predire.md`), applique chaque dégradation à tous les spectres de
  `data/stage`, et calcule l'accuracy et le F1 macro **par échantillon** (vote majoritaire)
  à chaque niveau. Produit les courbes de robustesse demandées en livrable.
- **`scripts/validation_source_laissee_de_cote.py`** : validation par source laissée de
  côté sur `data/stage` (12 sources), pour la règle (vrai Leave-One-Source-Out, seuils
  fixes, sans apprentissage) et pour l'hybride (estimation optimiste du réseau livré avec
  le package, entraîné sur toutes les sources — le vrai LOSO du réseau, avec ré-entraînement
  par source exclue, a déjà été fait en PR#9 : voir plus bas).
- **`scripts/calibration_reseau.py`** : calcul de l'ECE (Expected Calibration Error, 10
  bins) et diagramme de fiabilité du réseau, à partir de `avis_reseau.probabilite` (toujours
  renseigné en mode hybride, qu'il ait gagné la décision ou non — cf. `src/raman_qc/api.py`).
- **`tests/test_degradations.py`** : 17 tests (invariants de chaque dégradation, présence
  d'un niveau neutre, compatibilité avec `predire()`).

## Résultats

### Robustesse de la règle (`resultats/figures/robustesse_regle.png`, 1712 spectres de data/stage)

| Dégradation | Tenue | Rupture |
|---|---|---|
| Décalage (cm⁻¹) | stable entre −5 et +10 (accuracy 91-94 %) | chute brutale à ±15 (accuracy ~45 %) — les seuils de la règle sont calés sur 532 nm |
| Bruit (RSB, dB) | accuracy stable même à RSB=2 dB (~88 %) | **F1 macro s'effondre sous 20 dB** (0,83 → 0,29 à 10 dB) : l'accuracy seule masquerait complètement cette dégradation — la classe minoritaire h-BN est la première touchée |
| Intensité (×) | **totalement invariant** de ×0,1 à ×5 | — (la règle travaille sur des ratios de pics, pas sur l'intensité brute : comportement attendu, pas un artefact) |
| Fond de fluorescence (× écart-type) | quasi invariant jusqu'à ×2 | — (le retrait de fond en amont absorbe bien cette dégradation) |
| Élargissement (FWHM ajouté, cm⁻¹) | stable jusqu'à +10 | dégradation progressive puis chute nette à +40 (accuracy 27 %, spectre 5 %) |

**Point clé pour le rapport** : la dégradation la plus dangereuse n'est pas la plus visible.
Le bruit ne fait presque pas bouger l'accuracy (qui reste >85 %), mais détruit le F1 macro —
preuve concrète, sur données réelles, du principe déjà établi dans le projet (accuracy vs
F1 macro, `docs/versions_et_resultats.md`) : l'accuracy seule cache les échecs sur les
classes minoritaires.

### Validation par source laissée de côté (`resultats/validation_source_laissee_de_cote.csv`, 12 sources)

| Modèle | Accuracy échantillon (moyenne/source) | F1 macro (moyenne/source) |
|---|---|---|
| Règle (vrai LOSO, seuils fixes) | 71,3 % | 0,776 |
| Hybride (réseau livré, optimiste — voir limites) | 87,3 % | 0,904 |

La règle se dégrade fortement sur 2 des 12 sources (Zenodo_15601462 : 33 %, Zenodo_18391896 :
50 %) — probablement des conventions d'acquisition différentes (normalisation, résolution).
L'hybride corrige une bonne partie de ces deux cas (33 % → 33 % mais 50 % → 100 % pour
Zenodo_18391896), illustrant l'intérêt du réseau en complément de la règle.

### Calibration du réseau (`resultats/figures/calibration_reseau.png`, `resultats/calibration_reseau.csv`)

ECE = 0,0043 sur 1386 spectres avec avis du réseau (326 classés "substrat seul", exclus).
Le réseau est bien calibré **mais l'immense majorité des cas (1375/1386) tombent dans le
bin de confiance 0,9-1,0** : le réseau est quasi toujours très sûr de lui sur ses données
d'entraînement, ce qui est cohérent avec le caractère optimiste déjà signalé (il a vu tout
`data/stage`). Une vraie mesure de calibration "hors distribution" nécessiterait de calculer
l'ECE sur les prédictions d'une validation croisée (comme PR#9), pas sur le réseau livré.

## Limites

- Les scores de calibration et de LOSO "hybride" reposent sur le réseau **livré avec le
  package**, entraîné sur l'intégralité de `data/stage` : ils sont donc optimistes pour ce
  qui concerne le réseau seul. Le chiffre honnête de généralisation du réseau à une source
  inédite est celui de PR#9 (ré-entraînement en excluant chaque source).
- Le banc de robustesse ne fait pour l'instant varier qu'une dégradation à la fois ; les
  dégradations combinées (ex. décalage + bruit simultanés) ne sont pas testées.
