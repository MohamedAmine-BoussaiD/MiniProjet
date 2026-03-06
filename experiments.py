

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate

from astar   import astar, ucs, greedy, weighted_astar, zero_heuristic, manhattan
from markov  import (build_transition_matrix, distribution_at_step,
                     prob_goal_over_time, absorption_analysis,
                     simulate_trajectories, build_state_index)
from grids   import GRIDS, get_free_cells, path_to_policy, plot_grid_path, plot_prob_goal

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

SEPARATOR = "=" * 70



def experiment_e1():
    print(f"\n{SEPARATOR}")
    print("EXPERIMENT E1 — UCS vs Greedy vs A* (Manhattan) on 3 grids")
    print(SEPARATOR)

    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(14, 13))

    for gi, name in enumerate(["easy", "medium", "hard"]):
        grid, start, goal = GRIDS[name]()
        algos = [
            ("UCS",    ucs(grid, start, goal)),
            ("Greedy", greedy(grid, start, goal)),
            ("A*",     astar(grid, start, goal)),
        ]
        for ai, (alabel, res) in enumerate(algos):
            ax = axes[gi][ai]
            title = f"{name.capitalize()} — {alabel}\ncost={res['cost']:.0f}, nodes={res['nodes_expanded']}"
            plot_grid_path(grid, res["path"], start, goal, title=title, ax=ax)
            rows.append([
                name, alabel,
                res["cost"] if res["found"] else "—",
                res["nodes_expanded"],
                res["max_open_size"],
                f"{res['time_s']*1000:.2f} ms",
            ])

    plt.suptitle("E1: UCS vs Greedy vs A* — Path comparison", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig("figures/E1_grid_paths.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(tabulate(rows,
                   headers=["Grid", "Algorithm", "Path Cost", "Nodes Expanded",
                             "Max OPEN", "Time"],
                   tablefmt="grid"))



# EXPERIMENT E2: Vary ε — P(GOAL) via Markov analysis + simulation

def run_markov_for_epsilon(grid, start, goal, epsilon, max_steps=60, n_sim=5000):
    free_cells = get_free_cells(grid)
    res = astar(grid, start, goal)
    if not res["found"]:
        return None
    policy = path_to_policy(res["path"])

    P, state2idx, idx2state = build_transition_matrix(
        grid, free_cells, goal, policy, epsilon=epsilon)

    goal_idx = state2idx["GOAL"]
    fail_idx  = state2idx["FAIL"]
    start_idx = state2idx[start]
    N_total   = P.shape[0]

    # Initial distribution
    pi0 = np.zeros(N_total)
    pi0[start_idx] = 1.0

    # Analytical P(GOAL at step n)
    probs = prob_goal_over_time(P, pi0, goal_idx, max_steps)

    # Monte-Carlo simulation
    sim = simulate_trajectories(P, start_idx, goal_idx, fail_idx,
                                n_trajectories=n_sim, max_steps=max_steps * 2)

    # Absorption analysis (transient = free cells, absorbing = GOAL + FAIL)
    n_free = len(free_cells)
    transient_idx = list(range(n_free))
    absorbing_idx = [state2idx["GOAL"], state2idx["FAIL"]]
    absorp = absorption_analysis(P, transient_idx, absorbing_idx)

    return {
        "epsilon": epsilon,
        "path_cost": res["cost"],
        "path_len":  len(res["path"]),
        "probs_analytical": probs,
        "sim": sim,
        "absorption": absorp,
        "start_transient_pos": transient_idx.index(start_idx) if start_idx in transient_idx else 0,
    }


def experiment_e2():
    print(f"\n{SEPARATOR}")
    print("EXPERIMENT E2 — Impact of ε on P(GOAL) : Markov analysis vs simulation")
    print(SEPARATOR)

    grid, start, goal = GRIDS["medium"]()
    epsilons = [0.0, 0.1, 0.2, 0.3]
    max_steps = 60

    results = {}
    rows = []

    for eps in epsilons:
        r = run_markov_for_epsilon(grid, start, goal, eps, max_steps)
        results[eps] = r
        sim = r["sim"]
        # Analytical final P(GOAL)
        p_goal_analytical = r["probs_analytical"][-1]
        # Absorption probability from start
        ab = r["absorption"]
        b_start = ab["B"][r["start_transient_pos"]]  # [P(GOAL), P(FAIL)]
        rows.append([
            f"{eps:.1f}",
            r["path_cost"],
            f"{p_goal_analytical:.4f}",
            f"{b_start[0]:.4f}",
            f"{sim['prob_goal']:.4f}",
            f"{sim['prob_fail']:.4f}",
            f"{sim['mean_time_goal']:.1f}",
        ])

    print(tabulate(rows,
                   headers=["ε", "A* Cost", "P(GOAL) Analytical (n=60)",
                             "P(GOAL) Absorption", "P(GOAL) Sim",
                             "P(FAIL) Sim", "Mean Time Goal"],
                   tablefmt="grid"))

    # Plot analytical curves
    steps = np.arange(max_steps + 1)
    probs_dict = {f"ε={eps}": results[eps]["probs_analytical"] for eps in epsilons}
    fig = plot_prob_goal(steps, probs_dict,
                         title="E2: P(in GOAL at step n) — Medium grid, varying ε")
    fig.savefig("figures/E2_prob_goal_epsilon.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Bar chart: simulation comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax1, ax2 = axes
    labels  = [f"ε={e}" for e in epsilons]
    p_goals = [results[e]["sim"]["prob_goal"] for e in epsilons]
    p_fails  = [results[e]["sim"]["prob_fail"]  for e in epsilons]
    means   = [results[e]["sim"]["mean_time_goal"] for e in epsilons]

    x = np.arange(len(epsilons))
    w = 0.35
    ax1.bar(x - w/2, p_goals, w, label="P(GOAL)", color="steelblue")
    ax1.bar(x + w/2, p_fails,  w, label="P(FAIL)",  color="salmon")
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Probability"); ax1.set_title("Absorption probabilities (MC)")
    ax1.legend(); ax1.grid(axis="y", alpha=0.4)

    ax2.bar(x, means, color="mediumseagreen")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylabel("Steps"); ax2.set_title("Mean steps to GOAL (MC)")
    ax2.grid(axis="y", alpha=0.4)

    plt.suptitle("E2: Monte-Carlo results (medium grid)", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/E2_simulation_bars.png", dpi=120, bbox_inches="tight")
    plt.close()



# EXPERIMENT E3: Two admissible heuristics (h=0 vs Manhattan)

def experiment_e3():
    print(f"\n{SEPARATOR}")
    print("EXPERIMENT E3 — h=0 (UCS) vs Manhattan on all grids")
    print(SEPARATOR)

    rows = []
    for name in ["easy", "medium", "hard"]:
        grid, start, goal = GRIDS[name]()
        r_h0  = ucs(grid, start, goal)   
        r_mh  = astar(grid, start, goal, heuristic=manhattan)

        for label, r in [("h=0 (UCS)", r_h0), ("h=Manhattan (A*)", r_mh)]:
            rows.append([
                name, label,
                r["cost"],
                r["nodes_expanded"],
                r["max_open_size"],
                f"{r['time_s']*1000:.3f} ms",
            ])

    print(tabulate(rows,
                   headers=["Grid", "Heuristic", "Cost", "Nodes Expanded",
                             "Max OPEN", "Time"],
                   tablefmt="grid"))

    # Plot expansion comparison
    names = ["easy", "medium", "hard"]
    exp_h0 = []
    exp_mh = []
    for name in names:
        grid, start, goal = GRIDS[name]()
        exp_h0.append(ucs(grid, start, goal)["nodes_expanded"])
        exp_mh.append(astar(grid, start, goal)["nodes_expanded"])

    x = np.arange(3)
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, exp_h0, w, label="h=0 (UCS)", color="salmon")
    ax.bar(x + w/2, exp_mh, w, label="h=Manhattan (A*)", color="steelblue")
    ax.set_xticks(x); ax.set_xticklabels([n.capitalize() for n in names])
    ax.set_ylabel("Nodes Expanded")
    ax.set_title("E3: Heuristic comparison — Nodes expanded")
    ax.legend(); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("figures/E3_heuristic_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()


# EXPERIMENT E4 (Optional): Weighted A* — speed vs optimality

def experiment_e4():
    print(f"\n{SEPARATOR}")
    print("EXPERIMENT E4 — Weighted A* (speed vs optimality tradeoff)")
    print(SEPARATOR)

    grid, start, goal = GRIDS["hard"]()
    weights = [1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
    rows = []

    optimal_cost = astar(grid, start, goal)["cost"]

    for w in weights:
        r = weighted_astar(grid, start, goal, w=w)
        ratio = r["cost"] / optimal_cost if optimal_cost > 0 else 1.0
        rows.append([
            w, r["cost"], f"{ratio:.3f}",
            r["nodes_expanded"],
            r["max_open_size"],
            f"{r['time_s']*1000:.3f} ms",
        ])

    print(tabulate(rows,
                   headers=["Weight w", "Path Cost", "Cost/Optimal",
                             "Nodes Expanded", "Max OPEN", "Time"],
                   tablefmt="grid"))

    ws     = [r[0] for r in rows]
    costs  = [r[1] for r in rows]
    nodes  = [r[3] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ws, costs, "bo-", label="Path cost")
    ax1.axhline(optimal_cost, color="r", linestyle="--", label="Optimal cost")
    ax1.set_xlabel("Weight w"); ax1.set_ylabel("Cost")
    ax1.set_title("WA*: Cost vs weight"); ax1.legend(); ax1.grid(True, alpha=0.4)

    ax2.plot(ws, nodes, "gs-", label="Nodes expanded")
    ax2.set_xlabel("Weight w"); ax2.set_ylabel("Nodes expanded")
    ax2.set_title("WA*: Exploration vs weight"); ax2.legend(); ax2.grid(True, alpha=0.4)

    plt.suptitle("E4: Weighted A* (hard grid)", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/E4_weighted_astar.png", dpi=120, bbox_inches="tight")
    plt.close()



# Main

if __name__ == "__main__":
    print("Mini-Project: A* + Markov Chains — Running experiments")
    experiment_e1()
    experiment_e2()
    experiment_e3()
    experiment_e4()
    print(f"\n{SEPARATOR}")
    print("All experiments complete. Figures saved to ./figures/")
    print(SEPARATOR)
