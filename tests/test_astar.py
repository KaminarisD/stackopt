from functools import lru_cache
from itertools import permutations, product
from math import inf

import pytest

from stackopt.algorithms import DeadlockError
from stackopt.algorithms.astar import SearchLimitError, blocking_boxes, solve_astar
from stackopt.warehouse import Warehouse


@lru_cache(maxsize=None)
def exhaustive_cost(state):
    """Enumerate tiny height-two warehouses independently of the simulator."""
    target = min((box for stack in state for box in stack), default=None)
    if target is None:
        return 0

    source = next(i for i, stack in enumerate(state) if target in stack)
    trimmed = list(state)
    trimmed[source] = state[source][:-1]
    if state[source][-1] == target:
        return exhaustive_cost(tuple(trimmed))

    costs = []
    for destination, stack in enumerate(state):
        if destination == source or len(stack) == 2:
            continue
        child = trimmed.copy()
        child[destination] = stack + (state[source][-1],)
        costs.append(1 + exhaustive_cost(tuple(child)))
    return min(costs, default=inf)


def test_astar_matches_exhaustive_search_on_tiny_instances():
    for heights in product(range(3), repeat=3):
        first, second, _ = heights
        split = first + second
        for order in permutations(range(1, sum(heights) + 1)):
            state = (order[:first], order[first:split], order[split:])
            warehouse = Warehouse(state, 2)
            expected = exhaustive_cost(state)
            if expected == inf:
                with pytest.raises(DeadlockError):
                    solve_astar(warehouse)
            else:
                assert blocking_boxes(warehouse) <= expected
                result = solve_astar(warehouse)
                assert result.relocations == expected
                assert result.retrieved == sorted(order)
            assert warehouse.get_state() == state
            assert warehouse.relocations == 0


def test_astar_limits_expansions_without_claiming_deadlock():
    blocked = Warehouse([[1, 2], []], 2)
    with pytest.raises(SearchLimitError):
        solve_astar(blocked, max_expansions=0)
    assert solve_astar(blocked, max_expansions=1).relocations == 1


def test_astar_retrieves_exposed_boxes_with_zero_expansions():
    warehouse = Warehouse([[3, 1], [2]], 2)
    result = solve_astar(warehouse, max_expansions=0)
    assert result.retrieved == [1, 2, 3]
    assert result.relocations == 0
