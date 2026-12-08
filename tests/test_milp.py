import pytest

pytest.importorskip("scipy")

from stackopt.algorithms import DeadlockError
from stackopt.algorithms.astar import solve_astar
from stackopt.algorithms.milp import MilpLimitError, solve_milp
from stackopt.instances import generate_instance
from stackopt.warehouse import Warehouse


@pytest.mark.parametrize(
    ("stacks", "height", "boxes", "seed"),
    [(2, 2, 2, 0), (3, 2, 5, 12), (3, 3, 6, 42), (4, 4, 10, 21)],
)
def test_milp_matches_astar(stacks, height, boxes, seed):
    warehouse = generate_instance(stacks, height, boxes, seed=seed)
    state = warehouse.get_state()
    result = solve_milp(warehouse, time_limit=None)
    assert result.relocations == solve_astar(warehouse).relocations
    assert result.retrieved == list(range(1, boxes + 1))
    assert result.is_finished
    assert warehouse.get_state() == state


def test_milp_distinguishes_infeasibility_from_time_limit():
    warehouse = Warehouse([[1, 2], [3, 4]], 2)
    with pytest.raises(MilpLimitError):
        solve_milp(warehouse, time_limit=0)
    with pytest.raises(DeadlockError):
        solve_milp(warehouse)


def test_milp_preserves_existing_history():
    warehouse = Warehouse([[1, 2], []], 2)
    warehouse.relocate(0, 1)
    warehouse.retrieve()
    result = solve_milp(warehouse)
    assert result.relocations == 1
    assert result.retrieved == [1, 2]
    assert warehouse.retrieved == [1]
