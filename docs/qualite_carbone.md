# Qualité et pureté du carbone (graphène, graphite, oxyde de graphène)

Ajustement des pics D, G, D' et 2D par des lorentziennes, puis comparaison avec les seuils de la littérature.

## Fichiers

| Fichier | Rôle |
|---|---|
| `rapports/Fiche_Seuils_Qualite_Carbone.docx` | fiche des seuils (I(D)/I(G), largeur du G, I(D)/I(D'), carbone amorphe, GO, PMMA) avec les sources + résultats |
| `scripts/ajustement_pics_carbone.py` | ajustement d'un spectre (fonction `ajuster_spectre` ou en ligne de commande) |
| `scripts/analyser_carbone_dataset.py` | applique l'ajustement à tous les spectres réels de carbone du dépôt |
| `resultats/qualite_carbone/` | tableaux (par spectre, par échantillon, par matériau) et figures |

## Utilisation

```bash
# un spectre (csv ou txt à 2 colonnes : cm-1, intensité)
python scripts/ajustement_pics_carbone.py data/stage/spectres/RRUFF/RRUFF__Graphite_R120025_532.csv --laser 532 --figure fit.png

# tout le dataset (~1 min)
python scripts/analyser_carbone_dataset.py
```

## Données utilisées

- graphène CVD, barres de Hall : 602 points de cartes (Zenodo 15601462), dont 354 avec un pic G
- graphène d'un capteur : 5 spectres moyens (Zenodo 21321257)
- graphite : 3 RRUFF + 1 poudre Mendeley (`data/sources/`)
- oxyde de graphène : 5 niveaux d'oxydation (Mendeley n4nts7hvvx)

Les spectres simulés (v2/v3) ne sont pas utilisés : le calcul DFT ne donne pas les bandes D, D' et 2D.

## Résultats en bref (médianes)

| Matériau | FWHM G (cm⁻¹) | I(D)/I(G) | I(2D)/I(G) | Diagnostic |
|---|---|---|---|---|
| graphène CVD | 21 | 0 (D vu sur 25 % des points) | 1,7 | peu défectueux, monocouche (75 %) |
| graphène capteur | 31 | 0,16 | 2,0 | dopé (G à 1588 cm⁻¹) |
| graphite | 22 | 0,07 | 0,8 | 2D en 2 composantes, peu défectueux |
| oxyde de graphène | 53 | 1,3 | pas de 2D | stade 2 / très désordonné |

Laser du graphène CVD et du capteur : pas écrit dans les sources (seulement « WITec alpha300 R »). On l'a déduit des
spectres : **532 nm** (D à ~1345 cm⁻¹, pas de l'axe en cm⁻¹ qui colle avec 514-532 nm, 2D à ~2666 cm⁻¹ = graphène
neutre non contraint à 532 nm d'après Lee 2012, pic du Si à 519,3 cm⁻¹). 633 nm est exclu.

Limites : peu de graphite et de GO, pas encore de spectres de graphène à défauts connus pour vérifier les formules.
