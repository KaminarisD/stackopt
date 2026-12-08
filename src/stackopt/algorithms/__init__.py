"""Baseline policies for restricted relocation."""

from collections.abc import Callable
from random import Random

from stackopt.warehouse import Warehouse

Move = tuple[int, int]
Policy = Callable[[Warehouse, list[Move]], Move]


class DeadlockError(RuntimeError):
    """The next box is blocked and no relocation is available."""


def random_policy(seed: int | None = None) -> Policy:
    """Create a policy that samples uniformly from the legal moves."""
    rng = Random(seed)

    def choose_move(warehouse: Warehouse, moves: list[Move]) -> Move:
        return rng.choice(moves)

    return choose_move


def greedy_policy(warehouse: Warehouse, moves: list[Move]) -> Move:
    """Prefer a destination where the moved box won't block an earlier box."""
    source = moves[0][0]
    box = warehouse.stacks[source][-1]

    def rank(move: Move) -> tuple[bool, float, int]:
        minimum = min(warehouse.stacks[move[1]], default=float("inf"))
        if minimum > box:
            return False, minimum, move[1]
        return True, -minimum, move[1]

    return min(moves, key=rank)


def solve(initial: Warehouse, policy: Policy) -> Warehouse:
    """Run the policy on a copy and return the completed warehouse."""
    warehouse = initial.copy()
    while not warehouse.is_finished:
        if warehouse.can_retrieve():
            warehouse.retrieve()
            continue

        moves = warehouse.valid_relocations()
        if not moves:
            raise DeadlockError(f"Box {warehouse.target} is blocked with no legal moves.")
        warehouse.relocate(*policy(warehouse, moves))

    return warehouse
