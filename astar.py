

import heapq
import time
from typing import List, Tuple, Dict, Optional, Callable


def manhattan(p: Tuple[int, int], goal: Tuple[int, int]) -> float:
    return abs(p[0] - goal[0]) + abs(p[1] - goal[1])


def zero_heuristic(p: Tuple[int, int], goal: Tuple[int, int]) -> float:
    return 0.0


def get_neighbors(state: Tuple[int, int], grid: List[List[int]]) -> List[Tuple[Tuple[int, int], float]]:
    rows, cols = len(grid), len(grid[0])
    r, c = state
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
            neighbors.append(((nr, nc), 1.0))
    return neighbors


def search(grid: List[List[int]],
           start: Tuple[int, int],
           goal: Tuple[int, int],
           heuristic: Callable = manhattan,
           weight_g: float = 1.0,
           weight_h: float = 1.0,
           algorithm: str = "A*") -> Dict:
    
    t0 = time.time()
    open_heap = []
    g_cost = {start: 0.0}
    parent = {start: None}

    h0 = heuristic(start, goal)
    f0 = weight_g * 0.0 + weight_h * h0
    heapq.heappush(open_heap, (f0, 0, start))  # (f, tiebreak, state)

    closed = set()
    nodes_expanded = 0
    max_open_size = 1
    counter = 1  # tiebreaker

    while open_heap:
        max_open_size = max(max_open_size, len(open_heap))
        f, _, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1

        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            elapsed = time.time() - t0
            return {
                "algorithm": algorithm,
                "found": True,
                "path": path,
                "cost": g_cost[goal],
                "nodes_expanded": nodes_expanded,
                "max_open_size": max_open_size,
                "time_s": elapsed,
            }

        for neighbor, step_cost in get_neighbors(current, grid):
            if neighbor in closed:
                continue
            new_g = g_cost[current] + step_cost
            if neighbor not in g_cost or new_g < g_cost[neighbor]:
                g_cost[neighbor] = new_g
                parent[neighbor] = current
                h = heuristic(neighbor, goal)
                f = weight_g * new_g + weight_h * h
                heapq.heappush(open_heap, (f, counter, neighbor))
                counter += 1

    elapsed = time.time() - t0
    return {
        "algorithm": algorithm,
        "found": False,
        "path": [],
        "cost": float("inf"),
        "nodes_expanded": nodes_expanded,
        "max_open_size": max_open_size,
        "time_s": elapsed,
    }


def astar(grid, start, goal, heuristic=manhattan):
    return search(grid, start, goal, heuristic=heuristic,
                  weight_g=1.0, weight_h=1.0, algorithm="A*")


def ucs(grid, start, goal):
    return search(grid, start, goal, heuristic=zero_heuristic,
                  weight_g=1.0, weight_h=0.0, algorithm="UCS")


def greedy(grid, start, goal, heuristic=manhattan):
    return search(grid, start, goal, heuristic=heuristic,
                  weight_g=0.0, weight_h=1.0, algorithm="Greedy")


def weighted_astar(grid, start, goal, w=1.5, heuristic=manhattan):
    return search(grid, start, goal, heuristic=heuristic,
                  weight_g=1.0, weight_h=w, algorithm=f"WA*(w={w})")
