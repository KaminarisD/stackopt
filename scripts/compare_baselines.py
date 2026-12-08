"""Compare policies on the same generated warehouse instances."""

import argparse
from functools import partial
from math import isfinite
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
    parser.add_argument("--milp", action="store_true", help="Include the optional MILP solver")
    parser.add_argument("--milp-time-limit", type=float, default=5.0, metavar="SECONDS")
    args = parser.parse_args()
    if args.instances < 1:
        parser.error("--instances must be positive")
    if args.max_expansions < 0:
        parser.error("--max-expansions must be non-negative")

    exact_solvers = [("A*", partial(solve_astar, max_expansions=args.max_expansions), SearchLimitError)]
    if args.milp:
        if not isfinite(args.milp_time_limit) or args.milp_time_limit < 0:
            parser.error("--milp-time-limit must be finite and non-negative")
        try:
            from stackopt.algorithms.milp import MilpLimitError, solve_milp
        except ModuleNotFoundError as error:
            if error.name not in {"numpy", "scipy"}:
                raise
            parser.error("Install the MILP extra with: python -m pip install -e '.[milp]'")
        exact_solvers.append(
            ("MILP", partial(solve_milp, time_limit=args.milp_time_limit), MilpLimitError)
        )

    for seed in range(args.seed, args.seed + args.instances):
        try:
            warehouse = generate_instance(args.stacks, args.height, args.boxes, seed=seed)
        except ValueError as error:
            parser.error(str(error))

        print(f"Occupancy: {warehouse.occupancy:.1%} (seed {seed})")
        compare(warehouse, seed, exact_solvers)


def compare(warehouse, seed, exact_solvers):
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

    proven_cost = None
    for name, solver, limit_error in exact_solvers:
        start = perf_counter()
        try:
            optimal = solver(warehouse)
        except DeadlockError:
            print(f"{name}: proven infeasible ({perf_counter() - start:.4f} s)")
        except limit_error:
            print(f"{name}: limit reached, optimum unresolved ({perf_counter() - start:.4f} s)")
        else:
            print(
                f"{name}: {optimal.relocations} relocations, proven optimal "
                f"({perf_counter() - start:.4f} s)"
            )
            proven_cost = optimal.relocations
    if greedy_cost is not None and proven_cost is not None:
        print(f"Greedy gap: {greedy_cost - proven_cost}")


if __name__ == "__main__":
    main()
