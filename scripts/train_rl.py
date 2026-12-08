"""Train a masked neural relocation policy and evaluate it on fresh seeds."""

import argparse
from statistics import mean

from stackopt.algorithms import greedy_policy, random_policy, solve
from stackopt.algorithms.reinforcement_learning import NeuralPolicy
from stackopt.instances import generate_instance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stacks", type=int, default=4)
    parser.add_argument("--height", type=int, default=3)
    parser.add_argument("--boxes", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--eval-instances", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stacks < 2 or args.height < 1 or args.boxes < 0:
        parser.error("Use at least two stacks, positive height and a non-negative box count.")
    if args.boxes > (args.stacks - 1) * args.height + 1:
        parser.error("Leave at least height - 1 slots free to guarantee feasible episodes.")
    if args.episodes < 1 or args.eval_instances < 1 or args.seed < 0:
        parser.error("Episode and evaluation counts must be positive and the seed non-negative.")

    policy = NeuralPolicy(args.stacks, args.height, seed=args.seed)
    untrained = NeuralPolicy(args.stacks, args.height, seed=args.seed)
    first_eval_seed = args.seed + args.episodes
    for seed in range(args.seed, first_eval_seed):
        warehouse = generate_instance(args.stacks, args.height, args.boxes, seed=seed)
        policy.train_episode(warehouse)

    costs = {"Random": [], "Greedy": [], "Untrained neural": [], "Trained neural": []}
    for seed in range(first_eval_seed, first_eval_seed + args.eval_instances):
        warehouse = generate_instance(args.stacks, args.height, args.boxes, seed=seed)
        for name, candidate in (
            ("Random", random_policy(seed)),
            ("Greedy", greedy_policy),
            ("Untrained neural", untrained),
            ("Trained neural", policy),
        ):
            costs[name].append(solve(warehouse, candidate).relocations)

    print(
        f"Trained on {args.episodes} seeds. Evaluated on {args.eval_instances} seeds "
        f"starting at {first_eval_seed}."
    )
    for name, values in costs.items():
        print(f"{name}: {mean(values):.2f} mean relocations")


if __name__ == "__main__":
    main()
