# Analyse des variables physiques et sélection pour le modèle 2 (Meriam, 05/12)

Branche : `meriam/analyse-variables` (basée sur `backend-predire`). Tous les résultats se reproduisent avec
`notebooks/analyse_variables.ipynb` (3 à 5 minutes).

## Ce que j'ai fait

- **Un notebook d'analyse** qui couvre 4 analyses : distributions des variables par matériau et par
  source, ACP et UMAP, classifieur qui prédit la source, importance des variables (SHAP) dans le réseau actuel.
- **Les mêmes variables que le réseau.** Le calcul est celui de `raman_qc` (`charger_data_stage`), sur `data/stage` :
  1 386 spectres, 242 échantillons, 47 variables dont 24 dans le réseau.
- **SHAP sur le vrai réseau livré** dans `raman_qc` (fichier de poids `reseau_reel.npz`).
- **La liste des variables du modèle 2** (garder, retirer ou ajouter, avec la raison), puis une **vérification** :
  liste actuelle contre liste proposée, en validation groupée et en source laissée de côté.
- **Fichiers produits** :
  - `figures/analyse_variables/01` à `06` ;
  - `resultats/analyse_variables_selection.csv` (la liste, avec importance, lien à la source et décision) ;
  - `resultats/analyse_variables_comparaison.csv` et `resultats/analyse_variables_source_jamais_vue.csv` ;
  - `resultats/analyse_variables_par_spectre.csv` (les 47 variables de chaque spectre, réutilisables pour l'identification, la qualité et la robustesse).

## Résultats

### 1. La source et le matériau sont presque confondus

- 5 matériaux sur 8 ne viennent que d'une seule source : MoSe₂, WSe₂, oxyde de graphène, graphite et h-BN, avec 1 à 9
  échantillons chacun.
- Seul le MoS₂ a deux grandes sources :
  - Zenodo_15533400 : 196 échantillons, fenêtre 376–452 cm⁻¹, pas de 0,4 cm⁻¹ ;
  - Zenodo_18391896 : 6 échantillons, fenêtre −950 à 1940 cm⁻¹, pas de 2,8 cm⁻¹.
- **Classifieur qui prédit la source** (validation groupée par échantillon, exactitude équilibrée) :

| Entrées | Exactitude équilibrée |
|---|---|
| matériau seul | 0,25 |
| 24 variables du réseau | 0,67 |
| 15 variables proposées | 0,56 |

Les variables du réseau portent une signature de la source **en plus** du matériau.

### 2. Distributions et ACP / UMAP

- Les variables physiques séparent les matériaux comme attendu :
  - écart A₁g − E¹₂g ≈ 20 cm⁻¹ pour le MoS₂ ;
  - G fin et I(2D)/I(G) > 1 pour le graphène ;
  - G large (≈ 63 cm⁻¹) et I(2D)/I(G) ≈ 0,1 pour l'oxyde de graphène ;
  - pic fin vers 1362 cm⁻¹ pour le h-BN.
- Dans l'UMAP, **le MoS₂ se coupe en nuages qui correspondent à ses sources**. La source est une dimension majeure des
  données.

### 3. Biais d'appareil à matériau égal (MoS₂, les deux grandes sources, spectres avec pic TMD)

- La source se devine à 0,999 (exactitude équilibrée) avec les 24 variables du réseau, et à 0,907 avec les 15
  variables proposées.
- Les variables qui séparent **parfaitement** les deux sources (AUC = 1) sont toutes des variables d'acquisition :
  - les 5 variables de **fenêtre de mesure** (`tmd_mesuree`, `bande_d_mesuree`, `bande_g_mesuree`,
    `bande_2d_mesuree`, `fraction_mesuree`) ;
  - les **intensités brutes** ;
  - le **fond**.
- `tmd_largeur` les sépare presque aussi bien (0,96), à cause de la résolution des appareils.
- `tmd_ecart_2pics` ne les sépare pas (0,50) : c'est la variable physique la plus propre.

### 4. SHAP sur le réseau actuel

- Les **4 variables les plus utilisées** par le réseau sont les indicateurs de fenêtre de mesure (`tmd_mesuree`,
  `bande_2d_mesuree`, `bande_g_mesuree`, `bande_d_mesuree`). Viennent ensuite la largeur et la position du pic
  principal.
- `tmd_ecart_2pics` n'arrive que vers le 20e rang sur 24.

### 5. 304 spectres sans aucun pic du matériau

- 303 spectres de MoS₂ de Zenodo_18391896 (4 échantillons) et 1 de graphène n'ont **aucun** pic TMD, D, G ou 2D
  détecté.
- Ils ne sont pas écartés comme « substrat seul » :
  - le pic du silicium (520 cm⁻¹) fait environ 11 cm⁻¹ de large sur cet appareil, au-dessus du seuil de 10 de la
    règle : il n'est pas reconnu comme pic fin ;
  - sa **traîne vers 550–565 cm⁻¹** est détectée comme « pic principal » ;
  - le MoS₂ (385 et 405 cm⁻¹) est à peine visible.
- Sur ces spectres, la règle répond « inconnu » (honnête). Le réseau répond « MoS₂ » sur 303 d'entre eux, avec une
  probabilité médiane de 1,00 : il reconnaît la source.
- Sans ces spectres, la règle passe de 62,8 % à 80,5 % par spectre (94,6 % → 95,0 % par échantillon).

### 6. Liste des variables pour le modèle 2 (`resultats/analyse_variables_selection.csv`)

| Décision | Variables | Raison |
|---|---|---|
| **Retirer** (indispensable) | `tmd_mesuree`, `bande_d_mesuree`, `bande_g_mesuree`, `bande_2d_mesuree`, `fraction_mesuree` | décrivent la plage du spectromètre, pas l'échantillon (à garder seulement pour les avertissements de `predire()`) |
| **Retirer** (recommandé) | `pic_principal_hauteur`, `tmd_hauteur`, `bande_d_hauteur`, `bande_g_hauteur`, `bande_2d_hauteur` | intensités en unités arbitraires ; l'information utile est dans `ratio_2d_g` et `ratio_d_g` |
| **Retirer** (recommandé) | `pic_principal_position`, `pic_principal_largeur`, `n_pics_total` | le pic le plus haut peut être un artefact (traîne du silicium) ; le nombre de pics dépend du bruit et de la plage |
| **Garder** | `tmd_position`, `tmd_ecart_2pics`, `bande_d_position`, `bande_d_largeur`, `bande_g_position`, `bande_g_largeur`, `bande_2d_position`, `bande_2d_largeur`, `ratio_2d_g`, `ratio_d_g` | physiques ; positions et rapports 2D/D dépendent du laser et du calibrage (à tester dans l'étude de robustesse) |
| **Garder, à surveiller** | `tmd_largeur` | physique, mais dépend aussi de la résolution de l'appareil |
| **Ajouter** | `tmd_pic_trouve`, `bande_d_pic_trouve`, `bande_g_pic_trouve`, `bande_2d_pic_trouve` | déjà calculées, pas dans le réseau : disent si le pic existe |
| **Ne pas ajouter** | `fond_*`, `silicium_trouve`, `ratio_principal_si`, `excitation_*` | fond et substrat liés à la source (AUC = 1 pour le fond) ; laser inconnu pour la plupart des spectres |

Soit **15 variables**. Autre changement : une absence n'est plus codée −1 dans la colonne de la position. On met une
valeur neutre (centre de la zone pour une position, 0 pour une largeur, un écart ou un rapport) et c'est l'indicateur
« pic trouvé » qui dit si le pic existe. Avec les −1, le réseau devenait instable d'une graine à l'autre.

### 7. Vérification de la liste

Les scores sont par échantillon (vote majoritaire). « Source jamais vue » : on retire une source entière de
l'entraînement et on la teste, seulement pour les matériaux vus ailleurs (220 échantillons).

| Modèle | Variables | Validation groupée | Source jamais vue | Moyenne des sources |
|---|---|---|---|---|
| réseau 64-32 (3 graines) | 24 actuelles | 96,4 % | **3,5 %** | 0,27 |
| réseau 64-32 | 24, absences remplacées | 97,2 % | 4,2 % | 0,39 |
| réseau 64-32 | sans les 5 de fenêtre (19) | 96,7 % | 94,2 % | 0,60 |
| réseau 64-32 | **15 proposées** | 95,3 % | **95,5 %** (pire graine 95,0 %) | 0,68 |
| gradient boosting | 24 actuelles | 98,8 % | 95,0 % | 0,64 |
| gradient boosting | sans les 5 de fenêtre (19) | 98,8 % | 97,3 % | 0,85 |
| gradient boosting | 15 proposées | 97,5 % | 95,9 % | 0,74 |

- Le « réseau 64-32 » est une copie du réseau actuel refaite avec scikit-learn. Elle s'effondre comme le vrai réseau,
  qui faisait 3,3 % en source laissée de côté lors de l'évaluation précédente de l'hybride
  (`resultats/hybride_README.md`).
- **Retirer les 5 variables de fenêtre est le changement décisif** : le réseau passe d'environ 4 % à environ 94 % sur
  une source jamais vue, sans perte en validation groupée.
- Le deuxième retrait (intensités brutes, pic principal, nombre de pics) aide un peu le réseau et gêne un peu le
  gradient boosting. Une source WS₂ de 3 échantillons bascule. Sur nos données, il n'est **ni prouvé ni contredit**.

## Remarques importantes

1. **Le réseau actuel reconnaît la source, pas le matériau.** Le problème était déjà connu (3,3 % en source laissée
   de côté). La cause est maintenant identifiée : les 5 variables de fenêtre de mesure, qui sont aussi ses variables les
   plus importantes d'après SHAP. Le Zenodo_15533400 ne mesure que 376–452 cm⁻¹ : pour le réseau, « fenêtre étroite »
   veut dire « MoS₂ de cette source ».
2. **Les scores de l'hybride sont gonflés par les 304 spectres sans pic.** Le réseau les « reconnaît » sur la seule
   signature de leur source. La comparaison par spectre entre la règle (62,8 %) et l'hybride (96,1 % en validation
   groupée, `hybride_README.md`) est donc trompeuse : sans ces spectres, la règle fait 80,5 % par spectre. **Je propose de les retirer** du dataset (ou de les étiqueter
   « signal trop faible ») : lien avec le filtrage des points de substrat (identification). Le filtre « substrat seul »
   devrait aussi traiter un pic du silicium large et sa traîne.
3. **Une trentaine de spectres de h-BN ont des pics dans les zones G et 2D.** C'est pour cela que la règle les classe
   « graphite » (28 spectres). À examiner dans l'identification, avec le problème de reconnaissance du graphite déjà relevé.
4. **Peu d'échantillons par matériau.** h-BN et graphite n'ont qu'un échantillon, l'oxyde de graphène 5, WSe₂ 6,
   MoSe₂ 9. Aucun test en source laissée de côté n'est possible pour eux, et leurs scores en validation groupée ne
   veulent presque rien dire. Les nouvelles données expérimentales de l'encadrante sont la vraie solution.
5. **Limites de la vérification.**
   - Le score « source jamais vue » est dominé par Zenodo_15533400 (196 des 220 échantillons testés).
   - Les autres sources ont 1 à 6 échantillons : leur score est très bruité.
   - La copie scikit-learn du réseau n'a pas de dropout ni de seconde sortie (famille) : c'est un indicateur, pas le
     chiffre du modèle 2.

## Prochaines étapes

- **Réentraîner le vrai réseau** (`python -m raman_qc entrainer-reseau data/stage`) avec la liste de 15 variables et
  le remplacement des absences. Il faut pour cela modifier `COLONNES_MINIMALES` dans `variables.py` (fichier prévu pour
  les nouvelles variables dans le backend). Relancer ensuite `scripts/hybride_regles_reseau.py` en source laissée de côté : avec un
  réseau qui tient seul sur une source nouvelle, l'hybride pourra moins dépendre de la règle.
- **Décider en équipe** du sort des 304 spectres sans pic, avant de recalculer les scores du rapport.
- **Robustesse :** passer les 15 variables dans le module de dégradations, pour trancher le deuxième retrait et vérifier
  `tmd_largeur` :
  - intensité et fond pour les hauteurs brutes ;
  - décalage de ±15 cm⁻¹ pour les positions ;
  - élargissement pour les largeurs.
- **Identification :** envoyer les deux constats (traîne du silicium, h-BN avec des pics G et 2D).
- **Piste :** décrire les deux pics TMD par leur position (le plus bas, le plus haut) plutôt que par leur hauteur. E¹₂g
  et A₁g changent d'ordre selon l'épaisseur et le laser. Je l'ai essayé sans gain net : à retester avec plus de
  données.

## Pour le rapport (proposition)

> Pour comprendre ce que le réseau apprend, nous avons analysé les 47 variables physiques extraites des 1 386 spectres
> réels. Le matériau et la source sont presque confondus : 5 matériaux sur 8 ne viennent que d'une seule source, et
> deux sources de MoS₂ se distinguent parfaitement par leurs seules variables d'acquisition (plage mesurée, intensités
> brutes, fond). L'analyse SHAP montre que les quatre variables les plus utilisées par le réseau décrivent la plage
> mesurée par le spectromètre, et non l'échantillon. C'est ce qui explique l'effondrement du réseau sur une source
> jamais vue. Nous avons aussi trouvé 304 spectres sans aucun pic du matériau que le réseau classait « MoS₂ » sur la
> seule signature de leur source. En retirant les variables d'acquisition et en codant explicitement l'absence d'un
> pic, un réseau de même architecture passe de 3,5 % à 95 % de réussite par échantillon sur une source jamais vue,
> sans perte en validation groupée. Le modèle 2 utilise donc 15 variables physiques : positions, largeurs, écart entre
> pics, rapports d'intensité et indicateurs de présence des pics.

Figures conseillées pour le rapport :
- `05_importance_reseau.png` (SHAP : la fenêtre en tête) ;
- `06_comparaison_jeux.png` (avant / après sur une source jamais vue) ;
- `04_spectres_sans_pic_18391896.png` (exemple concret du raccourci).
