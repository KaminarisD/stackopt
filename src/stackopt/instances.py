"""Reproducible synthetic warehouse instances."""

from random import Random

from stackopt.warehouse import Warehouse


def generate_instance(
    n_stacks: int, max_height: int, n_boxes: int, *, seed: int | None = None
) -> Warehouse:
    """Sample stack heights and assign shuffled priorities from 1 to n_boxes."""
    if type(n_stacks) is not int or n_stacks < 2:
        raise ValueError("At least two stacks are required.")
    if type(max_height) is not int or max_height < 1:
        raise ValueError("Maximum height must be a positive integer.")
    if type(n_boxes) is not int or not 0 <= n_boxes <= n_stacks * max_height:
        raise ValueError("Box count must be an integer between zero and capacity.")

    rng = Random(seed)
    heights = [0] * n_stacks
    for slot in rng.sample(range(n_stacks * max_height), n_boxes):
        heights[slot // max_height] += 1

    priorities = list(range(1, n_boxes + 1))
    rng.shuffle(priorities)
    stacks = []
    offset = 0
    for height in heights:
        stacks.append(priorities[offset : offset + height])
        offset += height

    return Warehouse(stacks, max_height)
