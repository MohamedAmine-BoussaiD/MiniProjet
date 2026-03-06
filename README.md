# Projet Python — Planification & Modélisation Probabiliste

## Description

Ce projet implémente un système hybride combinant des algorithmes de recherche heuristique et une modélisation probabiliste par chaînes de Markov. Il est conçu dans un cadre académique et peut être adapté à différents problèmes de planification sous incertitude.

## Structure du Projet

```
projet/
├── figures/              # Figures et graphiques générés automatiquement
├── astar.py              # Algorithmes de recherche (UCS, Greedy, A*, Weighted A*)
├── experiments.py        # Expériences E1–E4 et génération des figures
├── grids.py              # Définition des grilles et helpers de visualisation
├── markov.py             # Chaînes de Markov, simulation Monte-Carlo, analyse d'absorption
├── notebook.ipynb        # Notebook d'exploration et de démonstration
└── README.md
```

## Prérequis

- Python 3.8+
- numpy
- matplotlib
- tabulate

Installation des dépendances :

```bash
pip install numpy matplotlib tabulate
```

## Utilisation

```bash
python experiments.py
```

Les figures générées sont automatiquement sauvegardées dans `figures/`.

## Modules

**`astar.py`** — Fonction `search()` générique paramétrée par `weight_g` et `weight_h`, instanciée en `astar()`, `ucs()`, `greedy()` et `weighted_astar()`. Heuristiques disponibles : `manhattan`, `zero_heuristic`.

**`grids.py`** — Trois grilles prédéfinies (`easy` 5×5, `medium` 8×8, `hard` 12×12) exposées via le dictionnaire `GRIDS`. Fournit aussi `get_free_cells()`, `path_to_policy()` et les helpers de visualisation `plot_grid_path()`, `plot_prob_goal()`.

**`markov.py`** — Construction de la matrice de transition `P` via `build_transition_matrix()` (politique + taux d'incertitude `epsilon`), calcul de la distribution `π(n) = π(0)·Pⁿ`, analyse d'absorption (matrice fondamentale `N`, probabilités `B`), et simulation Monte-Carlo via `simulate_trajectories()`.

**`experiments.py`** — Lance les quatre expériences et sauvegarde les figures :

| Expérience | Description |
|------------|-------------|
| E1 | UCS vs Greedy vs A* sur les 3 grilles |
| E2 | Impact de ε ∈ {0.0, 0.1, 0.2, 0.3} sur P(GOAL) — Markov vs Monte-Carlo |
| E3 | Comparaison heuristiques h=0 vs Manhattan |
| E4 | Weighted A* — compromis vitesse / optimalité |

## Paramètres Configurables

| Paramètre | Localisation | Description | Valeur par défaut |
|-----------|-------------|-------------|-------------------|
| `epsilon` | `markov.py` | Taux d'incertitude de transition | `0.1` |
| `n_trajectories` | `markov.py` | Nombre de simulations Monte-Carlo | `5000` |
| `max_steps` | `markov.py` | Limite d'étapes par trajectoire | `200` |
| `w` | `astar.py` | Poids heuristique (Weighted A*) | `1.5` |
| `seed` | `markov.py` | Graine aléatoire pour reproductibilité | `42` |

## Auteur

Amine
