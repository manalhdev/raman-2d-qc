# Tâche 4 — Backend : `predire()` (Manal, 04/12)

Branche : `backend-predire`. Tout ce qui suit est vérifiable en lançant `pytest` et `scripts/evaluer_predire.py`.

## Ce que j'ai fait

- **Package installable** `raman_qc` (`pip install -e .`), avec `pyproject.toml`.
- **Format commun** `predire(spectre)` (détail plus bas), pour que chacun branche sa partie sans attendre les autres.
- **Lecteur unique** `lire_spectre()` : RRUFF, Zenodo, `data/stage`, CSV/TXT (virgule, point-virgule, tabulation,
  espaces, virgule décimale, avec ou sans en-tête), Excel, cartes à plusieurs colonnes, colonnes inversées.
  Il renvoie toujours le même objet `Spectre` (x en cm⁻¹ croissant, y, laser si le fichier l'indique, avertissements).
- **Code rangé en modules** dans `src/raman_qc/` : `lecture`, `pics`, `identification`, `couches`, `qualite`, `api`.
  La règle de Samia est copiée telle quelle dans `regles.py` (et ses variables dans `variables.py`).
- **Règle branchée de bout en bout**, et l'**hybride** règle + réseau (celui du rapport, p. 15). Le réseau tourne en
  numpy à partir d'un petit fichier de poids (18 Ko) livré avec le package : pas besoin de torch pour prédire.
- **Ligne de commande** : `python -m raman_qc predire fichier.txt` (ou `raman-qc predire …`, `--json`, `--methode`).
- **39 tests pytest** (lecture des formats, résultats sur spectres de référence RRUFF et synthétiques, format de
  sortie, ligne de commande). Ils passent aussi après une installation propre dans un environnement vierge.
- **Démo** `streamlit run demo/app_predire.py` branchée sur `predire()` : on dépose un fichier (ou on choisit un
  exemple RRUFF), elle affiche famille, matériau, couches, qui a décidé, qualité du carbone, avertissements et le
  spectre avec les pics détectés. Utile pour la démo avec Mehdi.

## Le format commun

```python
from raman_qc import predire
r = predire("spectre.txt")        # chemin, fichier ouvert, octets, Spectre… ou predire(x, y)
```

| Clé | Contenu |
|---|---|
| `famille` | `TMD`, `carbone`, `h-BN`, `autre`, `substrat seul` ou `inconnu` |
| `materiau` | `MoS2`, `WS2`, `MoSe2`, `WSe2`, `graphene`, `graphite`, `oxyde de graphene`, `h-BN` ou `inconnu` |
| `couches` | `1L`, `2L`, `3-4L`, `>=2L`, `massif`, ou `None` si on ne peut pas conclure |
| `qualite` | carbone : `verdict` (`bonne`, `defauts moderes`, `tres desordonne`), `diagnostic`, `ID_IG`, `largeur_G`, `position_G`, `I2D_IG`, `largeur_2D`, `type_defaut`, et `distance_defauts_nm` (graphène) ou `taille_cristallites_nm` (graphite) ; sinon `None` |
| `purete` | carbone : `{"verdict"}` : `oxyde de graphene`, `carbone tres desordonne (oxyde ou amorphe)`, `residus de PMMA suspectes` ou `aucune impurete detectee` ; sinon `None` |
| `confiance` | probabilité du réseau quand c'est lui qui décide ; `None` quand c'est la règle |
| `decision` | `regle` ou `reseau` |
| `avis_reseau` | en mode hybride : ce que le réseau aurait répondu, et sa probabilité |
| `methode` | `hybride` (par défaut) ou `regle` |
| `pics` | liste de `{"position", "hauteur", "largeur"}` en cm⁻¹ |
| `avertissements` | ex. laser différent de 532 nm, bande 2D non mesurée, famille ambiguë, mesure à côté du flocon |
| `version` | version du package |

Options : `methode="regle"`, `laser_nm=633`, `details=True` (ajoute le spectre préparé pour les graphiques).

## Où chacun branche sa partie

| Tâche | Fichier | Ce qu'il faut remplacer (sans changer la signature) |
|---|---|---|
| 1. Identification et couches | `couches.py` | `estimer_couches(famille, materiau, pics)` : ajouter le graphène (largeur 2D, I(2D)/I(G)) |
| 2. Qualité et pureté | `ajustement_carbone.py` | **branchée le 06/12** : l'ajustement de Tasnim est appelé par `qualite.py` ; modifier d'abord `scripts/ajustement_pics_carbone.py` puis recopier |
| 3. Robustesse et fiabilité | (aucun) | appeler `predire(x, y_degrade, methode=…)` ; pour l'ECE, utiliser `confiance` et `avis_reseau` |
| 5. Analyse et modèle 2 | `variables.py`, `reseau.py` | nouvelles variables, puis `python -m raman_qc entrainer-reseau data/stage` |

## Vérifications

- **Reproduction exacte du rapport** (`python scripts/evaluer_predire.py data/stage resultats/hybride_par_spectre.csv`) :
  1 386 spectres, 326 « substrat seul » écartés comme dans le rapport, **0 prédiction différente** de la règle du
  rapport. Règle : 62,8 % par spectre, 94,6 % par échantillon, F1 macro 0,81 (identique à la page 15).
- L'hybride donne ici 98,3 % par échantillon, mais **ce chiffre est optimiste** : le réseau livré est entraîné sur
  tout `data/stage`. Le chiffre honnête reste 97,1 % (validation croisée) et 95,0 % sur une source jamais vue.

## Remarques importantes

1. **Bug corrigé dans le recalage sur le silicium.** La règle prenait n'importe quel petit pic de bruit entre 505 et
   535 cm⁻¹ pour le silicium et décalait tout l'axe (jusqu'à ±15 cm⁻¹), même sans silicium. Dans `predire()`, le pic
   doit maintenant dépasser 5 σ du bruit, comme les autres pics. Sur `data/stage`, ça ne change **aucune**
   prédiction ; sur 100 spectres synthétiques bruités, le WSe₂ est reconnu 90 fois au lieu de 56 et le MoS₂ 97 fois
   au lieu de 84. Je n'ai pas touché au script de Samia : **Samia : à reporter dans `regles_decision.py` si tu es d'accord.**
2. **L'hybride se trompe sur le graphite.** Les deux graphites RRUFF R050503 et R090047 ne sont pas dans
   `data/stage` (vrais tests) : la règle les reconnaît, l'hybride les classe en graphène (probabilité 1,00), parce
   que le réseau n'a vu qu'un seul échantillon de graphite. Il faut plus de graphite à l'entraînement (données de
   Mme Ayari lundi ?), ou ajouter le graphite à la liste des matériaux où la règle est prioritaire. Lien avec la
   tâche 1 (seuil de la bande 2D).
3. **La confiance n'est pas calibrée** : c'est la probabilité brute du réseau (tâche 3, ECE).
4. **Le laser est inconnu pour la plupart des fichiers** : `predire()` le signale, car les seuils sont fixés pour 532 nm.
5. Le MoS₂ RRUFF R060124 (pics décalés d'environ +6 cm⁻¹) reste « inconnu » pour la règle et part au réseau.

## Prochaines étapes

- Brancher les fonctions des tâches 1 et 2 dès qu'elles sont prêtes (le format ne change pas).
- Réentraîner le réseau avec les données de Mme Ayari, puis refaire la validation par source.
- Décider en équipe du point 2 (graphite) avant la démo.
- Mettre à jour la démo et fusionner `backend-predire` dans `main` (pull request à relire).

## Pour le rapport (proposition)

> Nous avons regroupé tout le traitement dans un package Python installable, `raman_qc`, avec une fonction unique
> `predire(spectre)` qui renvoie la famille, le matériau, le nombre de couches, la qualité du carbone, une confiance
> et des avertissements. Un lecteur unique accepte les formats de toutes nos sources. Le package reproduit exactement
> les résultats de la règle présentés plus haut (1 386 spectres, aucune différence) et il est couvert par 39 tests
> automatiques. En le construisant, nous avons trouvé et corrigé un défaut du recalage sur le silicium, qui rendait
> la règle sensible au bruit, et constaté que l'hybride confond le graphite avec le graphène sur deux spectres
> jamais vus.

## Mise à jour du 06/12 : qualité du carbone branchée (v0.5.0)

- L'ajustement lorentzien de Tasnim (PR #13) est copié dans `src/raman_qc/ajustement_carbone.py` et appelé par
  `predire()` pour tout spectre de carbone : verdict, I(D)/I(G), largeur et position du G, I(2D)/I(G), type de
  défaut (Eckmann), distance entre défauts pour le graphène et taille des cristallites pour le graphite.
  Mêmes valeurs que son tableau (ex. RRUFF R120025 : I(D)/I(G) = 0,409, largeur du G = 18,3 cm⁻¹).
- Pureté : oxyde de graphène, carbone très désordonné, résidus de PMMA suspectés ou aucune impureté détectée.
- Couches du graphène : d'après la forme de la bande 2D (1L ou >=2L) ; graphite = « massif ».
- Nouvel avertissement quand le matériau annoncé est le graphène mais que la bande 2D a la forme de plusieurs
  couches : il se déclenche sur les deux graphites RRUFF que l'hybride prend pour du graphène.
- Démo : métriques de qualité et figure de l'ajustement pour les spectres de carbone.
- 59 tests passent ; la reproduction de la règle du rapport est toujours exacte (0 différence sur 1 386 spectres).
- Constat : sur un graphène synthétique avec une bande 2D de 40 cm⁻¹, la règle répond « graphite » alors que
  l'ajustement voit une monocouche. C'est encore le seuil de 40 cm⁻¹ de la règle (tâche 1).

## Mise à jour du 06/12 (suite) : remarques de Tasnim sur la PR #14 (v0.5.1)

- `ajustement_carbone.py` est maintenant la copie exacte du script corrigé de Tasnim (PR #13) : LD seulement
  pour le graphène, La seulement pour le graphite, Eckmann « hors plage » sous 3, colonnes vides sans G.
  `predire()` lui passe le matériau trouvé (graphène ou graphite). Le test `tests/test_ajustement_carbone.py`
  vérifie que la copie et le script restent identiques (même code et mêmes sorties).
- L'ajustement est fait sur l'axe recalé sur le silicium. Exception : sur data/stage, les vrais décalages
  valent 0,7 à 3,7 cm⁻¹ ; deux spectres de carbone sans silicium visible donnent 8,7 et 12,7 cm⁻¹ (RRUFF
  R120025), ce qui pousserait le G à 1 592-1 594 cm⁻¹. Au-delà de 5 cm⁻¹, l'ajustement garde donc l'axe
  d'origine et un avertissement le signale. La règle, elle, n'a pas changé (reproduction du rapport intacte).
  À voir en tâche 1 : le recalage strict prend encore du bruit pour le pic du silicium sur ces 2 spectres.
- Nouveaux avertissements : laser inconnu alors qu'une distance entre défauts ou une taille de cristallites est
  donnée (calculées pour 532 nm, elles varient en λ⁴) ; ajustement impossible (repli sur la règle).
- Changement de verdict de qualité par rapport à l'ancienne règle, sur les 299 spectres de data/stage pris pour
  du graphène et ajustés : 95 changent. 58 passent de « bonne » à « défauts modérés », 32 font l'inverse (D sous
  le bruit pour le fit), 3 passent en « très désordonné » et 2 n'ont plus de verdict. Le fit mesure le D au lieu
  de lire la hauteur du point le plus haut, d'où ces écarts.
- 66 tests passent ; identification inchangée sur data/stage (règle 94,6 % par échantillon, F1 0,81).
