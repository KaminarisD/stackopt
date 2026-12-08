import csv
from io import StringIO

import pytest

pytest.importorskip("scipy")

from stackopt.benchmark import benchmark, results_csv, summarize


def test_benchmark_uses_shared_seeds_and_proven_costs():
    rows = benchmark(3, 2, 4, seed=21, instances=2, training_episodes=2)
    assert len(rows) == 10
    for seed in (21, 22):
        matching = [row for row in rows if row.seed == seed]
        assert [row.solver for row in matching] == ["Random", "Greedy", "Neural", "A*", "MILP"]
        assert matching[2].training_seed == 23
        assert matching[2].training_episodes == 2
        assert matching[3].relocations == matching[4].relocations
        assert all(row.optimality_gap == row.relocations - matching[3].relocations for row in matching)
    assert all(row["completed"] == 2 for row in summarize(rows))
    exported = list(csv.DictReader(StringIO(results_csv(rows))))
    assert len(exported) == len(rows)
    assert exported[0]["seed"] == "21"


def test_benchmark_preserves_limits_and_missing_gaps():
    rows = benchmark(
        2, 2, 4, seed=42, instances=1, training_episodes=1,
        max_expansions=0, milp_time_limit=0,
    )
    assert [row.status for row in rows] == ["deadlock", "deadlock", "deadlock", "limit", "limit"]
    assert all(row.relocations is None and row.optimality_gap is None for row in rows)
    assert summarize(rows)[3]["limits"] == 1
    assert summarize(rows)[3]["mean_gap"] is None
