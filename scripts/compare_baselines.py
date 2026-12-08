"""Compare policies on the same generated warehouse instances."""

import argparse
from time import perf_counter

from stackopt.algorithms import DeadlockError, greedy_policy, random_policy, solve
from stackopt.algorithms.astar import SearchLimitError, solve_astar
from stackopt.instances import generate_instance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stacks", type=int, default=4)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--boxes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--max-expansions", type=int, default=10_000)
    args = parser.parse_args()
    if args.instances < 1:
        parser.error("--instances must be positive")
    if args.max_expansions < 0:
        parser.error("--max-expansions must be non-negative")

    for seed in range(args.seed, args.seed + args.instances):
        try:
            warehouse = generate_instance(args.stacks, args.height, args.boxes, seed=seed)
        except ValueError as error:
            parser.error(str(error))

        print(f"Occupancy: {warehouse.occupancy:.1%} (seed {seed})")
        compare(warehouse, seed, args.max_expansions)


def compare(warehouse, seed, max_expansions):
    greedy_cost = None
    for name, policy in (("Random", random_policy(seed)), ("Greedy", greedy_policy)):
        try:
            result = solve(warehouse, policy)
        except DeadlockError as error:
            print(f"{name}: {error}")
        else:
            print(f"{name}: {result.relocations} relocations")
            if name == "Greedy":
                greedy_cost = result.relocations

    start = perf_counter()
    try:
        optimal = solve_astar(warehouse, max_expansions=max_expansions)
    except (DeadlockError, SearchLimitError) as error:
        print(f"A*: {error} ({perf_counter() - start:.4f} s)")
        return
    print(f"A*: {optimal.relocations} relocations ({perf_counter() - start:.4f} s)")
    if greedy_cost is not None:
        print(f"Greedy gap: {greedy_cost - optimal.relocations} relocations")


if __name__ == "__main__":
    main()
