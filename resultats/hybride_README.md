# Règle + réseau (02/12/2026)

`scripts/hybride_regles_reseau.py` : même données que `train_reel_mlp.py` (data/stage sans « substrat seul »,
1 386 spectres, 242 échantillons), mêmes variables (COLONNES_MINIMALES), même réseau, même h-BN synthétique.
Règle = `regles_decision.py`.

| Méthode | Évaluation | Juste / spectre | Juste / échantillon | F1 macro / échantillon |
|---|---|---|---|---|
| Règle seule | aucun apprentissage | 62,8 % | 94,6 % | 0,81 |
| Réseau seul | groupée par échantillon | 95,4 % | 94,6 % | 0,62 |
| Hybride complet | groupée par échantillon | **96,1 %** | **97,1 %** | **0,81** |
| Réseau seul | source laissée de côté | **5,9 %** | 3,3 % | 0,09 |
| Hybride complet | source laissée de côté | 62,4 % | 95,0 % | 0,71 |

Hybride complet : la règle quand elle annonce WS₂, WSe₂, MoSe₂ ou oxyde de graphène ; sinon le réseau s'il est
sûr (proba ≥ 0,9) ; sinon la règle.

Constats :
- **Le réseau reconnaît la source, pas le matériau.** Source jamais vue : les 376 MoS₂ de Zenodo 15533400
  (fenêtre 376-452 cm⁻¹) deviennent tous WSe₂, les MoS₂ de Zenodo 18391896 WSe₂ ou WS₂, le graphène des cartes Hall
  graphite. Il se trompe avec assurance (proba médiane ~0,8).
- Le réseau excelle sur MoS₂ (98 %) et graphène (99 %) quand la source est connue ; la règle reconnaît les matériaux
  rares (MoSe₂, WS₂, oxyde de graphène 100 %, WSe₂ 81 %) que le réseau rate (38-80 %).
- L'hybride garde le meilleur des deux et résiste à une source nouvelle grâce à la règle.
- h-BN : 70 % dans tous les cas (un seul échantillon réel ; le réseau n'apprend que sur le synthétique).
- Graphite : la règle ne doit pas être prioritaire (elle range du graphène en graphite) ; 1 seul échantillon.
