import pytest

from stackopt.algorithms import DeadlockError, greedy_policy, random_policy, solve
from stackopt.instances import generate_instance
from stackopt.warehouse import Warehouse


def test_seeded_instance_respects_capacity_and_priorities():
    warehouse = generate_instance(4, 3, 8, seed=23)
    state = warehouse.get_state()
    assert state == generate_instance(4, 3, 8, seed=23).get_state()
    assert len(state) == 4
    assert all(len(stack) <= 3 for stack in state)
    assert sorted(box for stack in state for box in stack) == list(range(1, 9))


@pytest.mark.parametrize("policy", [random_policy(42), greedy_policy])
def test_baselines_retrieve_all_boxes_without_mutating_input(policy):
    warehouse = generate_instance(4, 4, 13, seed=42)
    state = warehouse.get_state()
    result = solve(warehouse, policy)
    assert result.retrieved == list(range(1, 14))
    assert result.is_finished
    assert warehouse.get_state() == state
    assert warehouse.relocations == 0


def test_random_policy_is_reproducible():
    warehouse = generate_instance(4, 4, 13, seed=42)
    assert solve(warehouse, random_policy(5)).relocations == solve(
        warehouse, random_policy(5)
    ).relocations


@pytest.mark.parametrize(
    ("stacks", "destination"),
    [
        ([[1, 5], [8], [6], []], 2),
        ([[1, 5], [2], [4], [3]], 2),
    ],
)
def test_greedy_destination(stacks, destination):
    warehouse = Warehouse(stacks, 2)
    assert greedy_policy(warehouse, warehouse.valid_relocations()) == (0, destination)


def test_deadlock_is_reported():
    warehouse = Warehouse([[1, 2], [3, 4]], 2)
    with pytest.raises(DeadlockError, match="Box 1"):
        solve(warehouse, greedy_policy)
