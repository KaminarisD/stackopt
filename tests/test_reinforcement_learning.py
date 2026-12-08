import pytest

np = pytest.importorskip("numpy")

from stackopt.algorithms import solve
from stackopt.algorithms.reinforcement_learning import NeuralPolicy
from stackopt.warehouse import Warehouse


def test_neural_policy_respects_legal_moves():
    warehouse = Warehouse([[1, 3], [2, 4], []], 2)
    policy = NeuralPolicy(3, 2)
    assert policy(warehouse, warehouse.valid_relocations()) == (0, 2)
    assert solve(warehouse, policy).retrieved == [1, 2, 3, 4]


def test_neural_policy_learns_to_avoid_a_second_relocation():
    warehouse = Warehouse([[1, 3], [2], []], 2)
    policy = NeuralPolicy(3, 2, seed=7)
    moves = warehouse.valid_relocations()
    initial_weights = policy.output_weights.copy()
    before = policy._forward(warehouse, moves)[-1][1]

    for _ in range(200):
        policy.train_episode(warehouse, learning_rate=0.03)

    after = policy._forward(warehouse, moves)[-1][1]
    assert after > before
    assert solve(warehouse, policy).relocations == 1
    assert not np.array_equal(policy.output_weights, initial_weights)
    assert warehouse.relocations == 0
