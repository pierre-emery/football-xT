# Bayesian xT : expected threat bayésien pour le football
On estime la probabilité de marquer avant de perdre le ballon à partir de sa position.
On compare plusieurs façons de modéliser les tirs (xG) et les déplacements (T),
puis on vérifie si ces différences se retrouvent dans la menace attendue (xT).

## Installation

Avec conda :

    conda env create --file environment.yml
    conda activate xt-conda-env
    pip install -e .
    python -m ipykernel install --user --name=xt-conda-env

Ou avec pip + virtualenv :

    python -m venv ~/xt-venv && source ~/xt-venv/bin/activate
    pip install -r requirements.txt
    pip install -e .

## Données

Les données ne sont pas versionnées. Pour les télécharger, exécuter
[`00_fetch`](notebooks/00_fetch.ipynb). La liste `PAIRS` choisit les compétitions :

- `(43, 106)` : Coupe du monde 2022 (64 matchs)
- `(2, 27), (11, 27), (12, 27), (7, 27)` : Premier League, Liga, Serie A et Ligue 1 2015/16
- `(55, 282)` : Euro 2024, réservé au test final

`load_competitions()` liste toutes les compétitions disponibles.

Chaque fichier JSON n'est téléchargé qu'une fois (cache dans `data/raw/statsbomb/`).
La table d'actions nettoyée est écrite dans
`data/processed/actions_<competition_id>_<season_id>.parquet`. La variable
d'environnement `BXT_DATA_DIR` permet de déplacer le cache brut.

Pour recharger la table déjà construite dans un autre notebook :
En Python :

```python
from xt.data import load_actions
actions = load_actions([(43, 106), (2, 27)])  # (competition_id, season_id)
```

## Reproduire l'expérience sur les grandes grilles

1. Après le téléchargement, exécuter la préparation du découpage par match dans
   [`01_eda`](notebooks/01_eda.ipynb) pour créer `data/processed/split.csv`.
2. Dans un noyau neuf, commencer directement à **Expérience complémentaire** à la fin de
   [`05_xt_model_comparison`](notebooks/05_xt_model_comparison.ipynb).
   Cette partie ne dépend pas des cellules précédentes. Elle utilise uniquement les quatre
   championnats et le Mondial 2022, sans évaluer les deux jeux de test.
3. Lire les tableaux de scores et les deux figures enregistrées dans `figures/` :
   `xt_resolution.png` (rareté et écarts de log loss) et `xt_calibration_map.png`
   (calibration et différence de xT sur le terrain).

Je garde le xG empirique pour isoler l'effet du choix de T **à grille identique**.
Je compare les fréquences brutes, le lissage spatial M1 et le modèle de Dirichlet M2
sur 16 × 12, 32 × 24, 40 × 30, 48 × 36 et 64 × 48. Pour M4, je pars de 32 × 24
et je teste aussi 40 × 30 et 48 × 36. Les paramètres sont fixes : on ne relance
pas les 20 combinaisons de la première partie à chaque nouvelle résolution.
Les calculs sont dans [`resolution.py`](xt/evaluation/resolution.py) ; les choix,
les formules et les limites sont expliqués dans le notebook.

### Courbes d’apprentissage, stabilité spatiale et ablation de M4

La section **Moins de matchs, mêmes prédictions ?** du même notebook se lance aussi
indépendamment après les étapes 00 et 01. Le calcul prend plusieurs minutes sur CPU.

- [Courbes d’apprentissage](figures/xt_learning.png) et [données par tirage](figures/xt_learning.csv) :
  10, 25, 50, 75 et 100 % des matchs d’entraînement, sur 16 × 12 et 32 × 24.
  Je compare les log loss sur deux validations fixes et la stabilité de chaque carte
  par rapport à sa propre estimation à 100 % (MAE, RMSE, écart maximal).
  Les trois tirages partagent le même point final, enregistré une seule fois.
- [Ablation](figures/xt_ablation.png) et [résultats appariés](figures/xt_ablation.csv) :
  sur quatre grilles jusqu’à 48 × 36, je compare M4 aux fréquences brutes, à M3 et
  aux variantes sans contexte, avec le type seul ou avec la pression seule.
  Le delta est la log loss de M4 moins celle du modèle comparé.

L’expérience s’inspire de [van Arem et al. (2025)](https://arxiv.org/abs/2511.09457).
Je tire des matchs réels plutôt que de simuler des possessions. La référence complète
est une estimation, pas une vérité terrain. Les deux jeux de test restent exclus.

### Structure du projet

```
xt/
  data/fetch.py          téléchargement des données
  data/clean.py          événements bruts -> table d'actions propre (data/processed/*.parquet)
  features/grid.py       grille du terrain (16 x 12 par défaut), comptes par case
  visualizations/pitch.py  heatmaps sur un terrain (mplsoccer)
notebooks/
  00_fetch.ipynb         téléchargement des données
  01_eda.ipynb           exploration et découpage des matchs
  02_xg.ipynb            modèles de tirs
  03_xt_baseline.ipynb   référence empirique
  04_transition_models.ipynb  modèles de transition
  05_xt_model_comparison.ipynb  comparaison et étude des grandes grilles
data/                    données locales
figures/
reports/                 Fichiers latex, Rapport en format ICML 2018 modifié et Poster
```