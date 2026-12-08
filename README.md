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
