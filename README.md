# StackOpt

StackOpt models the restricted Block Relocation Problem using boxes in a warehouse.
Boxes have unique integer retrieval priorities. Each stack is stored bottom to top,
and only its top box can move. The next box to retrieve has the lowest remaining
priority. If that box is blocked, the top box on its stack can move to another
stack with free capacity. The objective is to minimise relocations. Retrievals
cost zero.

The simulator includes a four-stack demonstration, a seeded synthetic instance
generator, random and greedy policies, and exact A* search for small instances.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/demo.py
python -m pytest
```

GitHub Actions runs the tests on pushes and pull requests.

## Compare policies against exact search

```sh
python scripts/compare_baselines.py --stacks 4 --height 4 --boxes 10 --seed 42 --instances 3
```

All three algorithms start from the same generated instance. The random policy samples
uniformly among legal relocations. The greedy policy prefers placing a box where
it will not block an earlier retrieval, using the smallest qualifying stack
minimum to preserve more options later. If all available destinations would
introduce a blocker, it chooses the largest stack minimum.

Leaving at least `height - 1` slots free guarantees space outside the target stack
for all boxes above the next target. Denser instances are supported and may
deadlock, which the comparison reports per policy.

A* finds the minimum relocation count when it completes. Its lower bound counts
each box that sits above any earlier-priority box, because each such box must
move at least once. The comparison reports A* runtime and the greedy policy's
extra relocations relative to the optimum. By default the CLI caps A* at 10,000
expanded states per instance. Use `--max-expansions` to change that budget.
A run that reaches the budget reports the limit and leaves the optimality gap
unreported.

## Compare A* with MILP

Install the optional SciPy dependency and run both exact solvers:

```sh
python -m pip install -e '.[dev,milp]'
python scripts/compare_baselines.py --milp --stacks 3 --height 3 --boxes 6 --instances 3
python scripts/compare_baselines.py --milp --stacks 4 --height 4 --boxes 10 --seed 21
```

The MILP uses a time-indexed network of reachable warehouse states. Each
binary variable selects a legal relocation or retrieval between consecutive
layers. Flow constraints select a path from the initial state to a completed
warehouse. Relocations cost one and retrievals cost zero. The model uses
[SciPy's HiGHS interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).

The network enumerates reachable states and can grow quickly. This
formulation is intended for small instances. The default MILP budget is five
seconds across network construction and optimization. Use
`--milp-time-limit SECONDS` to change it. The comparison reports each solver's
runtime and whether it proved optimality or infeasibility, or reached its
limit.

## Train a reinforcement-learning policy

Install the optional NumPy dependency and run the training and evaluation script:

```sh
python -m pip install -e '.[dev,rl]'
python scripts/train_rl.py --episodes 1000 --eval-instances 100 --seed 42
```

The policy is a one-hidden-layer neural network trained with REINFORCE. Its input
contains each box's relative priority and position. The simulator handles
retrievals automatically and masks illegal destinations before the policy
samples a relocation. Each relocation earns a reward of −1, and training uses
undiscounted returns with a running baseline.

Evaluation uses a disjoint range of generator seeds and compares the trained
policy with its initial weights, random, and greedy on the same instances.
The policy is tied to the chosen number and height of stacks. The training
script uses occupancies that guarantee a legal relocation when a box is blocked.

## Run a benchmark sweep

```sh
python -m pip install -e '.[dev,benchmark]'
python scripts/benchmark.py --size 3x3 --size 4x3 --occupancy 0.50 --occupancy 0.75 --csv /tmp/stackopt-benchmark.csv
```

Random, greedy, neural, A*, and MILP start from the same warehouse for each
evaluation seed. The CLI rounds requested occupancy to an integer box count and
reports the resulting occupancy. It trains a separate neural policy for each
configuration on a disjoint range of seeds. For dense evaluation cases,
training uses the same dimensions and caps box count at the occupancy that
guarantees legal moves. The CSV records training settings and training runtime
separately from per-instance solve runtime.

The summary reports completion, deadlocks, exact-solver limits and
infeasibility. Mean relocations use completed runs. Mean gaps use the subset
with a proven optimum from either exact solver. The raw CSV includes every
solver run so results can also be compared on matched subsets.

### Example results

The default sweep covered 20 warehouses across four configurations. All five
solvers completed, and greedy matched the proven optimum on all 20 instances.
A denser sweep used the following limits:

```sh
python scripts/benchmark.py --size 5x4 --size 6x4 --occupancy 0.85 --instances 3 --training-episodes 100 --max-expansions 1000 --milp-time-limit 0.25
```

A* proved all six optima within 1,000 expansions per instance. MILP reached
its 0.25-second budget on all six. Greedy's mean gap was 0.33 relocations at
17 of 20 slots occupied and 0.67 relocations at 20 of 24 slots occupied.
These are small seeded samples, and timing depends on the machine.

## Open the dashboard

```sh
python -m pip install -e '.[dev,dashboard]'
python -m streamlit run dashboard/app.py
```

Choose dimensions, occupancy, and evaluation seeds, then select **Run
benchmark**. The dashboard charts mean relocations, shows the solver summary,
and lets you inspect each starting warehouse and download the run data.
