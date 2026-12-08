"""Benchmark StackOpt across sizes, occupancies, and seeds."""

import argparse
from math import isfinite
from pathlib import Path

from stackopt.benchmark import benchmark, results_csv, summarize


def parse_size(value: str) -> tuple[int, int]:
    try:
        stacks, height = map(int, value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use STACKSxHEIGHT, for example 4x3.") from error
    if stacks < 2 or height < 1:
        raise argparse.ArgumentTypeError("Use at least two stacks and a positive height.")
    return stacks, height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", action="append", type=parse_size, help="Repeat for each size")
    parser.add_argument("--occupancy", action="append", type=float, help="Repeat for each fraction")
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-episodes", type=int, default=300)
    parser.add_argument("--max-expansions", type=int, default=10_000)
    parser.add_argument("--milp-time-limit", type=float, default=1.0)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    occupancies = args.occupancy or [0.50, 0.75]
    if any(not 0 <= occupancy <= 1 for occupancy in occupancies):
        parser.error("Occupancy must be between 0 and 1.")
    if args.seed < 0 or args.instances < 1 or args.training_episodes < 1:
        parser.error("Use a non-negative seed and positive instance and episode counts.")
    if args.max_expansions < 0 or not isfinite(args.milp_time_limit) or args.milp_time_limit < 0:
        parser.error("Solver limits must be finite and non-negative.")

    all_rows = []
    for stacks, height in dict.fromkeys(args.size or [(3, 3), (4, 3)]):
        capacity = stacks * height
        for boxes in dict.fromkeys(round(capacity * occupancy) for occupancy in occupancies):
            rows = benchmark(
                stacks, height, boxes, seed=args.seed, instances=args.instances,
                training_episodes=args.training_episodes, max_expansions=args.max_expansions,
                milp_time_limit=args.milp_time_limit,
            )
            all_rows.extend(rows)
            print(f"\n{stacks} stacks × {height} high | {boxes}/{capacity} boxes ({boxes/capacity:.1%})")
            for row in summarize(rows):
                relocations = format_mean(row["mean_relocations"])
                gap = format_mean(row["mean_gap"])
                print(
                    f'{row["solver"]:7} completed {row["completed"]}/{row["runs"]}, '
                    f'{row["limits"]} limits, {row["deadlocks"]} deadlocks, '
                    f'{row["infeasible"]} infeasible | mean relocations {relocations}, '
                    f'mean gap {gap} (n={row["gap_samples"]}), '
                    f'{row["mean_runtime_ms"]:.2f} ms/run'
                )
    if args.csv:
        args.csv.write_text(results_csv(all_rows), encoding="utf-8")
        print(f"\nWrote {len(all_rows)} solver runs to {args.csv}")


def format_mean(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
