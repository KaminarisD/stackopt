"""Time-indexed network-flow MILP for small restricted relocation instances."""

from math import isfinite
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from stackopt.algorithms import DeadlockError, Move
from stackopt.warehouse import Warehouse


class MilpLimitError(RuntimeError):
    """The time budget expired before the optimizer proved a result."""


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise MilpLimitError("Time limit reached before optimality was proven.")
    return remaining


def _build_network(initial: Warehouse, deadline: float | None):
    # Each layer represents one more retrieval or relocation. Node 1 collects
    # all completed paths, regardless of how many steps they took.
    layer = [(0, initial)]
    next_node = 2
    edges: list[tuple[int, int, Move | None]] = []
    while layer:
        following = {}
        for source, warehouse in layer:
            _remaining(deadline)
            actions = [None] if warehouse.can_retrieve() else warehouse.valid_relocations()
            for move in actions:
                child = warehouse.copy()
                if move is None:
                    child.retrieve()
                else:
                    child.relocate(*move)

                if child.is_finished:
                    destination = 1
                else:
                    state = child.get_state()
                    if state not in following:
                        following[state] = (next_node, child)
                        next_node += 1
                    destination, _ = following[state]
                edges.append((source, destination, move))
        layer = following.values()
    return next_node, edges


def solve_milp(initial: Warehouse, *, time_limit: float | None = 5.0) -> Warehouse:
    """Return an optimal completed copy using SciPy's HiGHS MILP solver.

    The time budget covers network construction and optimization. Exhausted
    budgets and proven infeasibility raise different exceptions.
    """
    if time_limit is not None and (not isfinite(time_limit) or time_limit < 0):
        raise ValueError("Time limit must be finite and non-negative.")
    if initial.is_finished:
        return initial.copy()

    deadline = None if time_limit is None else perf_counter() + time_limit
    n_nodes, edges = _build_network(initial, deadline)
    if not any(destination == 1 for _, destination, _ in edges):
        raise DeadlockError("No legal sequence can retrieve all remaining boxes.")

    # A unit of flow leaves the initial state and enters the terminal node.
    # An arc costs one exactly when it represents a relocation.
    sources, destinations, actions = zip(*edges)
    columns = np.arange(len(edges))
    incidence = coo_matrix(
        (np.repeat([1.0, -1.0], len(edges)), (sources + destinations, np.tile(columns, 2))),
        shape=(n_nodes, len(edges)),
    ).tocsc()
    supply = np.zeros(n_nodes)
    supply[:2] = [1, -1]
    objective = np.array([move is not None for move in actions], dtype=float)
    options = {"mip_rel_gap": 0.0}
    remaining = _remaining(deadline)
    if remaining is not None:
        options["time_limit"] = remaining
    result = milp(
        objective,
        integrality=np.ones(len(edges), dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(incidence, supply, supply),
        options=options,
    )
    if result.status == 1:
        raise MilpLimitError(result.message)
    if result.status == 2:
        raise DeadlockError("No legal sequence can retrieve all remaining boxes.")
    if not result.success:
        raise RuntimeError(f"MILP solver failed: {result.message}")

    path = {edges[index][0]: edges[index][1:] for index in np.flatnonzero(result.x > 0.5)}
    warehouse = initial.copy()
    node = 0
    while node != 1:
        node, move = path[node]
        if move is None:
            warehouse.retrieve()
        else:
            warehouse.relocate(*move)
    return warehouse
