# raman-2d-qc - nouvelle approche (Samia)

## Problème connu à régler : WSe₂ non reconnu (f1 = 0,000)

Dans l'architecture hiérarchique (`scripts/train_hierarchique.py`, famille par règles
puis modèle matériau spécialisé par famille, sur `data/stage`), le sous-modèle TMD
reconnaît très bien MoS₂ (f1 0,99) et MoSe₂ (f1 0,89), mais **échoue totalement sur
WSe₂ (f1 0,000, 16 spectres / 6 échantillons)**.

**Cause physique (pas un bug) :** d'après la fiche Q17, les deux modes caractéristiques
de WSe₂ (E′ et A1′) sont **confondus au même endroit (~250 cm⁻¹)** — contrairement à
MoS₂ (19 cm⁻¹ d'écart) ou WS₂. Il n'existe donc pas de "deuxième pic" à détecter pour
distinguer WSe₂ des autres TMD par cette voie ; et sa plage (232-258 cm⁻¹) chevauche
celle de MoSe₂, qu'on ne sépare aujourd'hui que par la position fine et un pic
secondaire faible (~287 cm⁻¹, côté MoSe₂).

**Pistes pour la suite (non testées) :**
- Utiliser l'indicateur de couches de la fiche (Q18) : un pic vers 303-313 cm⁻¹
  apparaît pour WSe₂ à partir de 2 couches — déjà codé dans `regles_decision.py`
  (règle `couches` L4) mais jamais donné comme feature au modèle de matériau.
- Trouver plus d'échantillons WSe₂ réels (6 seulement actuellement) — avec un
  seul mode utilisable et si peu d'exemples, le modèle n'a presque rien à apprendre.
- Vérifier le couplage avec la hauteur relative du pic (résonance, Q17 : "les hauteurs
  dépendent du laser, les positions sont plus fiables").
