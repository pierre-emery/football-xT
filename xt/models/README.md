# xT basic — Karim

Le modèle prend trois entrées déjà estimées sur la même grille :

- `xg` : probabilité de marquer sachant qu'on tire depuis chaque case.
- `shot_probability` : probabilité de choisir un tir depuis chaque case.
- `transition_matrix` : probabilité de réussir un déplacement de la case i à la case j, sachant qu'on choisit un déplacement.

Le xG peut venir du modèle de votre choix. S'il fournit une prédiction par tir,
on fait d'abord la moyenne des prédictions par case sur les données d'entraînement.
Une case sans tir nécessite un choix explicite (par exemple une estimation issue
du modèle xG à cette position) : le solveur n'invente pas les valeurs manquantes.

Pour calculer T, on divise les nombres de déplacements réussis par le nombre
de **tous** les déplacements partis de la case, échecs inclus. Une ligne peut
donc sommer à moins de 1. La partie manquante correspond à une perte de balle.
Une matrice conditionnée uniquement sur les déplacements réussis doit d'abord
être multipliée, ligne par ligne, par la probabilité de réussite.

À chaque itération :

```text
xT[i] = shot_probability[i] * xg[i]
        + (1 - shot_probability[i]) * somme_j(T[i, j] * ancien_xT[j])
```

On commence à zéro et on répète jusqu'à ce que le changement maximal soit
inférieur à `tol`. Il n'y a pas de descente de gradient : l'entraînement ici
consiste à résoudre cette équation par itérations.

```python
from xt.models import BasicXT

# Deux cases : depuis la première, on rejoint la deuxième une fois sur deux.
# Dans la deuxième, on tire toujours et on marque un tir sur deux.
model = BasicXT(nx=2, ny=1)
model.fit(
    xg=[0.0, 0.5],
    transition_matrix=[[0.0, 0.5], [0.0, 0.0]],
    shot_probability=[0.0, 1.0],
)
print(model.grid_)  # [[0.25, 0.5]]
print(model.converged_, model.n_iter_)
```

Les tableaux par case ont la forme `(ny, nx)` ou sont aplatis dans l'ordre
`cell = iy * nx + ix`. T a la forme `(nx * ny, nx * ny)`.
Toutes les entrées doivent être finies ; les probabilités sont comprises entre
0 et 1. Un avertissement indique si `max_iter` est atteint sans convergence.

Les fonctions de `xt.features.grid` restent disponibles pour préparer les
comptages à partir des actions, séparément du solveur. `fit(actions)` est remplacé
par `fit(xg, transition_matrix, shot_probability)`.

`value(x, y)` lit la valeur d'une position ; `score_moves(actions)` calcule
le gain entre arrivée et départ pour les déplacements réussis. Par convention,
ce score vaut zéro pour les déplacements ratés.
