"""Run policies and exact solvers on shared, reproducible warehouse instances."""

import csv
from dataclasses import asdict, dataclass, fields, replace
from io import StringIO
from statistics import mean
from time import perf_counter

from stackopt.algorithms import DeadlockError, greedy_policy, random_policy, solve
from stackopt.algorithms.astar import SearchLimitError, solve_astar
from stackopt.algorithms.milp import MilpLimitError, solve_milp
from stackopt.algorithms.reinforcement_learning import NeuralPolicy
from stackopt.instances import generate_instance


@dataclass(frozen=True)
class BenchmarkResult:
    stacks: int
    height: int
    boxes: int
    occupancy: float
    seed: int
    solver: str
    status: str
    relocations: int | None
    runtime_seconds: float
    optimality_gap: int | None
    training_seconds: float | None
    training_seed: int | None
    training_episodes: int | None
    training_boxes: int | None
    max_expansions: int | None
    milp_time_limit: float | None


def benchmark(
    stacks: int,
    height: int,
    boxes: int,
    *,
    seed: int = 42,
    instances: int = 5,
    training_episodes: int = 300,
    max_expansions: int = 10_000,
    milp_time_limit: float = 1.0,
) -> list[BenchmarkResult]:
    """Benchmark one warehouse size and occupancy on consecutive evaluation seeds."""
    if seed < 0 or instances < 1 or training_episodes < 1:
        raise ValueError("Use a non-negative seed and positive instance and episode counts.")
    first_instance = generate_instance(stacks, height, boxes, seed=seed)
    training_seed = seed + instances
    training_boxes = min(boxes, (stacks - 1) * height + 1)
    start = perf_counter()
    policy = NeuralPolicy(stacks, height, seed=training_seed)
    for episode_seed in range(training_seed, training_seed + training_episodes):
        policy.train_episode(generate_instance(stacks, height, training_boxes, seed=episode_seed))
    training_seconds = perf_counter() - start

    results = []
    for instance_seed in range(seed, seed + instances):
        initial = (
            first_instance
            if instance_seed == seed
            else generate_instance(stacks, height, boxes, seed=instance_seed)
        )
        solvers = (
            ("Random", False, lambda: solve(initial, random_policy(instance_seed))),
            ("Greedy", False, lambda: solve(initial, greedy_policy)),
            ("Neural", False, lambda: solve(initial, policy)),
            ("A*", True, lambda: solve_astar(initial, max_expansions=max_expansions)),
            ("MILP", True, lambda: solve_milp(initial, time_limit=milp_time_limit)),
        )
        rows = []
        for name, exact, run in solvers:
            start = perf_counter()
            relocations = None
            try:
                relocations = run().relocations
            except DeadlockError:
                status = "infeasible" if exact else "deadlock"
            except (SearchLimitError, MilpLimitError):
                status = "limit"
            else:
                status = "optimal" if exact else "completed"
            rows.append(
                BenchmarkResult(
                    stacks, height, boxes, initial.occupancy, instance_seed, name, status,
                    relocations, perf_counter() - start, None,
                    training_seconds if name == "Neural" else None,
                    training_seed if name == "Neural" else None,
                    training_episodes if name == "Neural" else None,
                    training_boxes if name == "Neural" else None,
                    max_expansions if name == "A*" else None,
                    milp_time_limit if name == "MILP" else None,
                )
            )

        optima = {row.relocations for row in rows if row.status == "optimal"}
        completed = [row.relocations for row in rows if row.relocations is not None]
        if len(optima) > 1 or (completed and any(row.status == "infeasible" for row in rows)):
            raise RuntimeError(f"Exact solvers disagree with benchmark results for seed {instance_seed}.")
        if optima:
            optimum = optima.pop()
            if min(completed) < optimum:
                raise RuntimeError(f"A policy beat the proven optimum for seed {instance_seed}.")
            rows = [
                replace(row, optimality_gap=row.relocations - optimum)
                if row.relocations is not None
                else row
                for row in rows
            ]
        results.extend(rows)
    return results


def summarize(results: list[BenchmarkResult]) -> list[dict]:
    """Aggregate one configuration, keeping completion and gap sample sizes visible."""
    summary = []
    for solver in dict.fromkeys(row.solver for row in results):
        rows = [row for row in results if row.solver == solver]
        costs = [row.relocations for row in rows if row.relocations is not None]
        gaps = [row.optimality_gap for row in rows if row.optimality_gap is not None]
        summary.append({
            "solver": solver,
            "runs": len(rows),
            "completed": len(costs),
            "limits": sum(row.status == "limit" for row in rows),
            "infeasible": sum(row.status == "infeasible" for row in rows),
            "deadlocks": sum(row.status == "deadlock" for row in rows),
            "mean_relocations": mean(costs) if costs else None,
            "mean_runtime_ms": 1000 * mean(row.runtime_seconds for row in rows),
            "mean_gap": mean(gaps) if gaps else None,
            "gap_samples": len(gaps),
        })
    return summary


def results_csv(results: list[BenchmarkResult]) -> str:
    """Export one row per solver and instance, including failures and limits."""
    stream = StringIO()
    writer = csv.DictWriter(stream, [field.name for field in fields(BenchmarkResult)])
    writer.writeheader()
    writer.writerows(asdict(row) for row in results)
    return stream.getvalue()
