"""Exact A* search for small restricted block relocation instances."""

from heapq import heappop, heappush
from itertools import count

from stackopt.algorithms import DeadlockError
from stackopt.warehouse import Warehouse


class SearchLimitError(RuntimeError):
    """The search reached its expansion budget before proving a result."""


def blocking_boxes(warehouse: Warehouse) -> int:
    """Count boxes with any earlier retrieval priority underneath them."""
    blockers = 0
    for stack in warehouse.stacks:
        earliest = float("inf")
        for box in stack:
            if box > earliest:
                blockers += 1
            else:
                earliest = box
    return blockers


def _retrieve_exposed(warehouse: Warehouse) -> None:
    while warehouse.can_retrieve():
        warehouse.retrieve()


def solve_astar(initial: Warehouse, *, max_expansions: int | None = None) -> Warehouse:
    """Return an optimally completed copy of the warehouse.

    Exposed targets are retrieved for free. Each search edge relocates one
    blocker and then retrieves any newly exposed targets.
    """
    if max_expansions is not None and max_expansions < 0:
        raise ValueError("Expansion limit must be non-negative.")

    start = initial.copy()
    _retrieve_exposed(start)
    sequence = count()
    frontier = [(blocking_boxes(start), 0, next(sequence), start)]
    best_cost = {start.get_state(): 0}
    expansions = 0

    while frontier:
        _, cost, _, warehouse = heappop(frontier)
        if cost != best_cost[warehouse.get_state()]:
            continue
        if warehouse.is_finished:
            return warehouse
        if max_expansions is not None and expansions >= max_expansions:
            raise SearchLimitError(f"A* reached its limit of {max_expansions} expansions.")
        expansions += 1

        child_cost = cost + 1
        for move in warehouse.valid_relocations():
            child = warehouse.copy()
            child.relocate(*move)
            _retrieve_exposed(child)
            state = child.get_state()
            if child_cost >= best_cost.get(state, float("inf")):
                continue
            best_cost[state] = child_cost
            priority = child_cost + blocking_boxes(child)
            heappush(frontier, (priority, child_cost, next(sequence), child))

    raise DeadlockError("No legal sequence can retrieve all remaining boxes.")
