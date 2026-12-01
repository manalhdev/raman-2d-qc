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
