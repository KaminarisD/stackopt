# StackOpt

StackOpt compares five ways to retrieve boxes in priority order while minimising relocations. Random, greedy, and a trained neural policy choose where to move blocking boxes. A* and MILP can prove the minimum relocation count within their search budgets.

## Run the dashboard

Requires Python 3.10 or later. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dashboard]'
.venv/bin/python -m streamlit run dashboard/app.py
```

Start with **4 stacks, height 3, and 67% occupancy**. That gives you eight boxes per warehouse. The dashboard compares all five methods on the same starting layouts and lets you inspect each layout and download results.

## Benchmark results

![Grouped bar chart of mean relocations for all five methods across four small warehouse configurations. Greedy matches the exact solvers in each group.](docs/figures/mean-relocations.png)

Greedy matched the proven optimum on all 20 small test warehouses. Each configuration uses five seeded layouts. Lower is better.

![Exact solver completion rates. On small layouts both solvers prove 20 of 20 optima. On the denser layouts A* proves six of six and MILP times out on all six.](docs/figures/exact-solver-coverage.png)

In the denser sweep, A* proved all six optima within 1,000 expansions per warehouse. MILP reached its 0.25-second limit on all six. These are small seeded samples, and the solvers use different budget types.

See the [project guide](docs/guide.md) for the model, algorithms, benchmark commands, and how to interpret the results.
