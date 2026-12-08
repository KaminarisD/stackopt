# StackOpt

StackOpt models the restricted Block Relocation Problem using boxes in a warehouse.
Boxes have unique integer retrieval priorities. Each stack is stored bottom to top,
and only its top box can move. The next box to retrieve has the lowest remaining
priority. If that box is blocked, the top box on its stack can move to another
stack with free capacity. The objective is to minimise relocations. Retrievals
cost zero.

The simulator includes a four-stack demonstration, a seeded synthetic instance
generator, and random and greedy policies. Exact search and learning-based
policies are future milestones.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/demo.py
python -m pytest
```

GitHub Actions runs the tests on pushes and pull requests.

## Compare the baselines

```sh
python scripts/compare_baselines.py --stacks 4 --height 4 --boxes 10 --seed 42
```

Both policies start from the same generated instance. The random policy samples
uniformly among legal relocations. The greedy policy prefers placing a box where
it will not block an earlier retrieval, using the smallest qualifying stack
minimum to preserve more options later. If all available destinations would
introduce a blocker, it chooses the largest stack minimum.

Leaving at least `height - 1` slots free guarantees space outside the target stack
for all boxes above the next target. Denser instances are supported and may
deadlock, which the comparison reports per policy.
