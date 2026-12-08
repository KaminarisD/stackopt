# StackOpt

StackOpt models the restricted Block Relocation Problem using boxes in a warehouse.
Boxes have unique integer retrieval priorities. Each stack is stored bottom to top,
and only its top box can move. The next box to retrieve has the lowest remaining
priority. If that box is blocked, the top box on its stack can move to another
stack with free capacity. The objective is to minimise relocations. Retrievals
cost zero.

The first milestone includes the simulator, a four-stack demonstration, and tests.
Future milestones cover synthetic instances, random and greedy baselines, exact
search, and learning-based policies.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/demo.py
python -m pytest
```

GitHub Actions runs the tests on pushes and pull requests.
