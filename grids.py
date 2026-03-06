"""
grids.py — Grid definitions and visualization helpers
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple, Optional, Dict


# ─────────────────────────────────────────────
# Grid definitions (0=free, 1=obstacle)
# ─────────────────────────────────────────────

def grid_easy() -> Tuple[List[List[int]], Tuple, Tuple]:
    """5x5 grid, few obstacles."""
    g = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    return g, (0, 0), (4, 4)


def grid_medium() -> Tuple[List[List[int]], Tuple, Tuple]:
    """8x8 grid with a maze-like corridor."""
    g = [
        [0, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
    ]
    return g, (0, 0), (7, 7)


def grid_hard() -> Tuple[List[List[int]], Tuple, Tuple]:
    """12x12 dense grid."""
    g = np.zeros((12, 12), dtype=int)
    walls = [
        (0,3),(0,4),(0,8),(0,9),
        (1,3),(1,8),
        (2,1),(2,2),(2,3),(2,6),(2,7),(2,8),
        (3,1),(3,6),
        (4,1),(4,3),(4,4),(4,5),(4,6),(4,9),(4,10),
        (5,3),(5,9),
        (6,0),(6,3),(6,5),(6,6),(6,7),(6,9),
        (7,0),(7,5),(7,9),(7,10),(7,11),
        (8,0),(8,2),(8,3),(8,5),
        (9,2),(9,5),(9,7),(9,8),
        (10,2),(10,7),
        (11,2),(11,4),(11,5),(11,7),
    ]
    for r, c in walls:
        g[r, c] = 1
    return g.tolist(), (0, 0), (11, 11)


GRIDS = {
    "easy":   grid_easy,
    "medium": grid_medium,
    "hard":   grid_hard,
}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def get_free_cells(grid: List[List[int]]) -> List[Tuple[int, int]]:
    rows, cols = len(grid), len(grid[0])
    return [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 0]


def path_to_policy(path: List[Tuple[int, int]]) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Map each cell in path → next cell (goal maps to itself)."""
    policy = {}
    for i in range(len(path) - 1):
        policy[path[i]] = path[i + 1]
    if path:
        policy[path[-1]] = path[-1]   # goal self-loop
    return policy


# ─────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────

def plot_grid_path(grid, path, start, goal, title="", ax=None):
    rows, cols = len(grid), len(grid[0])
    data = np.array(grid, dtype=float)

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, cols * 0.6), max(4, rows * 0.6)))

    cmap = plt.cm.get_cmap("Greys")
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1.5, origin="upper")

    # Path
    if path:
        pr = [p[0] for p in path]
        pc = [p[1] for p in path]
        ax.plot(pc, pr, "b-o", linewidth=2, markersize=4, label="Path")

    # Start / Goal
    ax.plot(start[1], start[0], "gs", markersize=10, label="Start")
    ax.plot(goal[1],  goal[0],  "r*", markersize=14, label="Goal")

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels(range(cols), fontsize=7)
    ax.set_yticklabels(range(rows), fontsize=7)
    ax.grid(color="gray", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(title, fontsize=9)
    return ax


def plot_prob_goal(steps, probs_dict, title="P(GOAL) over time"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, probs in probs_dict.items():
        ax.plot(steps, probs[:len(steps)], marker="o", markersize=3, label=label)
    ax.set_xlabel("Step n")
    ax.set_ylabel("P(in GOAL at step n)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    return fig
