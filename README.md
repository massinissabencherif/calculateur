# Calculateur

`calculateur` fournit les statistiques appariées et les règles de décision du
Banc d'essai de la Forge. La bibliothèque est autonome : elle ne lance aucune
expérience et ne dépend d'aucun autre outil de la Forge.

## Fonctions

- `permutation_appariee(differences, poids=None, tirages=10_000, graine=0)`
  réalise un test bilatéral de la moyenne pondérée. Il est exact jusqu'à 15 cas
  et utilise Monte-Carlo au-delà.
- `bootstrap_apparie(differences, poids=None, niveau=0.95, tirages=10_000,
  graine=0)` estime par bootstrap percentile l'intervalle de la même moyenne.
- `mcnemar_exact(gagnes, perdus)` calcule la p-valeur bilatérale binomiale
  exacte pour des résultats binaires appariés.
- `cas_instables(passages)` trouve les cas dont le score varie entre passages.
- `verdict_non_regression(champion, challenger)` applique la dominance aux cas
  binaires stables.
- `verdict_statistique(champion, challenger, sens, poids, gain_minimal,
  garde_fous_ok, alpha=0.05, graine=0)` moyenne les passages par cas, oriente
  les différences selon `sens`, puis combine permutation et bootstrap.

`Resultat`, `Intervalle` et `Verdict` sont des dataclasses figées. Les poids
sont strictement positifs et suivent l'ordre des cas du mapping `champion`.
Pour un verdict statistique, les deux concurrents doivent avoir les mêmes cas.

## Exemple

```python
from calculateur import verdict_statistique

champion = {f"cas-{i}": [0.70, 0.72] for i in range(6)}
challenger = {f"cas-{i}": [0.80, 0.82] for i in range(6)}

verdict = verdict_statistique(
    champion, challenger, sens="max", poids=None,
    gain_minimal=0.05, garde_fous_ok=True, graine=42,
)
print(verdict.decision)
print(*verdict.explications, sep="\n")
```

## Développement

La suite ne nécessite pas de réseau :

```console
python -m pytest -q
```
