"""Compare both baselines on the same generated warehouse."""

import argparse

from stackopt.algorithms import DeadlockError, greedy_policy, random_policy, solve
from stackopt.instances import generate_instance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stacks", type=int, default=4)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--boxes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        warehouse = generate_instance(args.stacks, args.height, args.boxes, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))

    print(f"Occupancy: {warehouse.occupancy:.1%} (seed {args.seed})")
    for name, policy in (("Random", random_policy(args.seed)), ("Greedy", greedy_policy)):
        try:
            result = solve(warehouse, policy)
        except DeadlockError as error:
            print(f"{name}: {error}")
        else:
            print(f"{name}: {result.relocations} relocations")


if __name__ == "__main__":
    main()
