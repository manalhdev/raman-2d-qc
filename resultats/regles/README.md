# Règles de la fiche du 01/12 vs alternatives

Les règles de décision de la fiche d'avancement (page 2) ont été recodées dans `scripts/regles_fiche.py`
(le `regles.py` de l'équipe et `data/stage` ne sont pas encore sur le dépôt). Alternatives :

- `scripts/empreintes.py` : reconnaissance par liste de pics connus, décalage global ±12 cm⁻¹, « inconnu » sinon ;
- hybride : règles, puis empreintes si « inconnu » ; l'accord des deux sert d'indice de confiance.

Fichiers :
- `robustesse_532nm.csv` : 7 spectres réels à 532 nm (RRUFF + Mendeley) perturbés (décalage, bruit, fond,
  élargissement, fenêtre) — `scripts/robustesse_regles.py` ;
- `regles_vs_empreintes_528_reels.csv` : les 528 spectres réels du v3, spectre par spectre.

À lancer dès que `data/stage` est poussé (règles, empreintes, hybride, RF sur les pics, kNN cosinus ;
validation groupée par échantillon ET source laissée de côté) :

```
python scripts/comparer_sur_stage.py data/stage
```

Attention : 7 spectres à 532 nm seulement, ce sont des tendances, pas des résultats à publier.

## Résultats sur data/stage (1 713 spectres réels, 01/12/2026)

`comparaison_stage.csv`, `bilan_stage_avec_signal.csv`, `bilan_stage_par_materiau.csv` (scripts
`comparer_sur_stage.py` puis `bilan_stage.py`). Règles = notre recodage de la fiche, pas le `regles.py` de l'équipe.

1. **326 spectres ne contiennent que le silicium du substrat** (aucun pic du matériau), dont 306 des 602 graphènes
   des cartes Hall (Zenodo 15601462) : points de carte hors du flocon. Ils sont étiquetés « graphène » mais n'en
   contiennent pas. À retirer ou à étiqueter « substrat ».
2. Sur les 1 387 spectres avec signal : règles justes à 66 % par spectre (20 % « inconnu », 14 % faux), **95,5 %
   par échantillon** (F1 macro 0,85 sur 242 échantillons). Empreintes : 48 % / 92 %. Hybride : 66 % / 96 %.
3. **Graphène : 35 % seulement**, confondu avec le graphite. La règle C3 exige Γ2D < 40 cm⁻¹ ; le graphène CVD
   transféré mesuré ici a Γ2D ≈ 42 (médiane). Avec 50 cm⁻¹ : 86 %. Seuil à revoir (attention aux bicouches).
4. MoS₂ « inconnu » à 27 % : surtout la source Zenodo 18391896 (MoS₂ sous une couche de permalloy, signal faible).
5. Modèles appris (RF sur variables physiques, kNN cosinus) : 93-94 % groupé par échantillon mais F1 0,55-0,60
   (les matériaux rares ratés), et 31-36 % quand une source entière est laissée de côté.
