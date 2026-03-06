

import numpy as np
from typing import List, Tuple, Dict, Optional



GOAL_IDX = -2   
FAIL_IDX  = -1


def build_state_index(free_cells: List[Tuple[int, int]]) -> Tuple[Dict, List]:
    state2idx = {}
    idx2state = []
    for i, s in enumerate(free_cells):
        state2idx[s] = i
        idx2state.append(s)
    # Absorbing states
    n = len(free_cells)
    state2idx["GOAL"] = n
    state2idx["FAIL"]  = n + 1
    idx2state.append("GOAL")
    idx2state.append("FAIL")
    return state2idx, idx2state



# 2. Build transition matrix P
_DIRECTIONS = {
    "up":    (-1,  0),
    "down":  ( 1,  0),
    "left":  ( 0, -1),
    "right": ( 0,  1),
}

_LATERAL = {
    "up":    ["left", "right"],
    "down":  ["left", "right"],
    "left":  ["up",   "down"],
    "right": ["up",   "down"],
}


def _intended_direction(current: Tuple[int, int],
                        next_cell: Tuple[int, int]) -> str:
    dr = next_cell[0] - current[0]
    dc = next_cell[1] - current[1]
    for name, (r, c) in _DIRECTIONS.items():
        if r == dr and c == dc:
            return name
    return "up"  


def _move(state: Tuple[int, int], direction: str,
          grid: List[List[int]]) -> Tuple[int, int]:
    dr, dc = _DIRECTIONS[direction]
    nr, nc = state[0] + dr, state[1] + dc
    rows, cols = len(grid), len(grid[0])
    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
        return (nr, nc)
    return state  


def build_transition_matrix(grid: List[List[int]],
                             free_cells: List[Tuple[int, int]],
                             goal: Tuple[int, int],
                             policy: Dict[Tuple[int, int], Tuple[int, int]],
                             epsilon: float = 0.1,
                             fail_cells: Optional[List[Tuple[int, int]]] = None) -> Tuple[np.ndarray, Dict, List]:

    state2idx, idx2state = build_state_index(free_cells)
    N_total = len(idx2state)  # free cells + GOAL + FAIL
    P = np.zeros((N_total, N_total))

    goal_idx = state2idx["GOAL"]
    fail_idx  = state2idx["FAIL"]

    # Absorbing states
    P[goal_idx, goal_idx] = 1.0
    P[fail_idx,  fail_idx]  = 1.0

    fail_set = set(fail_cells) if fail_cells else set()

    for cell in free_cells:
        i = state2idx[cell]

        if cell == goal:
            P[i, goal_idx] = 1.0
            continue

        if cell in fail_set:
            P[i, fail_idx] = 1.0
            continue

        if cell in policy:
            next_cell = policy[cell]
            direction = _intended_direction(cell, next_cell)
        else:
            direction = "up"

        laterals = _LATERAL[direction]

        def add_transition(dest_cell, prob):
            if dest_cell in fail_set:
                P[i, fail_idx] += prob
            elif dest_cell == goal:
                P[i, goal_idx] += prob
            else:
                j = state2idx.get(dest_cell, None)
                if j is not None:
                    P[i, j] += prob
                else:
                    # Hit wall → stay
                    P[i, i] += prob

        # Intended direction with prob (1 - epsilon)
        intended_dest = _move(cell, direction, grid)
        if intended_dest == cell:
            # Blocked: stay with full prob
            P[i, i] += (1 - epsilon)
        else:
            add_transition(intended_dest, 1 - epsilon)

        # Lateral deviations
        for lat in laterals:
            lat_dest = _move(cell, lat, grid)
            add_transition(lat_dest, epsilon / 2)

    # Verify stochasticity
    row_sums = P.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-9), f"P not stochastic: {row_sums}"

    return P, state2idx, idx2state



def distribution_at_step(P: np.ndarray, pi0: np.ndarray, n: int) -> np.ndarray:
    """Compute π(n) = π(0) @ P^n."""
    Pn = np.linalg.matrix_power(P, n)
    return pi0 @ Pn


def prob_goal_over_time(P: np.ndarray, pi0: np.ndarray,
                        goal_idx: int, max_steps: int = 50) -> np.ndarray:
    """Return P(in GOAL at step n) for n=0..max_steps."""
    probs = []
    pin = pi0.copy()
    for _ in range(max_steps + 1):
        probs.append(pin[goal_idx])
        pin = pin @ P
    return np.array(probs)


def absorption_analysis(P: np.ndarray, transient_indices: List[int],
                        absorbing_indices: List[int]) -> Dict:
    """
    Given Q (transient→transient) and R (transient→absorbing),
    compute fundamental matrix N = (I-Q)^{-1} and absorption probabilities B = N @ R.
    """
    t = len(transient_indices)
    a = len(absorbing_indices)
    idx_map = {old: new for new, old in enumerate(transient_indices)}

    Q = P[np.ix_(transient_indices, transient_indices)]
    R = P[np.ix_(transient_indices, absorbing_indices)]

    I = np.eye(t)
    try:
        N = np.linalg.inv(I - Q)   # Fundamental matrix
    except np.linalg.LinAlgError:
        N = np.full((t, t), np.nan)

    B = N @ R                        # Absorption probabilities
    mean_time = N.sum(axis=1)        # Expected steps before absorption

    return {
        "Q": Q, "R": R, "N": N, "B": B,
        "mean_absorption_time": mean_time,
        "absorbing_labels": absorbing_indices,
        "transient_indices": transient_indices,
    }


# 4. Monte-Carlo simulation
def simulate_trajectories(P: np.ndarray,
                           start_idx: int,
                           goal_idx: int,
                           fail_idx: int,
                           n_trajectories: int = 5000,
                           max_steps: int = 200,
                           seed: int = 42) -> Dict:
    
    rng = np.random.default_rng(seed)
    N = P.shape[0]
    cumP = np.cumsum(P, axis=1)  

    reach_goal = 0
    reach_fail  = 0
    timeout     = 0
    times_goal  = []

    for _ in range(n_trajectories):
        state = start_idx
        for step in range(1, max_steps + 1):
            u = rng.random()
            state = int(np.searchsorted(cumP[state], u))
            if state == goal_idx:
                reach_goal += 1
                times_goal.append(step)
                break
            if state == fail_idx:
                reach_fail += 1
                break
        else:
            timeout += 1

    return {
        "n_trajectories": n_trajectories,
        "max_steps": max_steps,
        "prob_goal":    reach_goal / n_trajectories,
        "prob_fail":     reach_fail  / n_trajectories,
        "prob_timeout":  timeout     / n_trajectories,
        "mean_time_goal": float(np.mean(times_goal)) if times_goal else float("inf"),
        "std_time_goal":  float(np.std(times_goal))  if times_goal else float("nan"),
    }
