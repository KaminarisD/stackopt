"""Interactive StackOpt benchmark dashboard."""

from dataclasses import asdict

import streamlit as st

from stackopt.benchmark import benchmark, results_csv, summarize
from stackopt.instances import generate_instance

st.set_page_config(page_title="StackOpt", layout="wide")
st.title("StackOpt")
st.write("Compare relocation strategies on identical warehouse instances.")

with st.sidebar.form("benchmark_settings"):
    st.header("Warehouse")
    stacks = st.number_input("Stacks", min_value=2, max_value=100, value=4, key="stacks")
    height = st.number_input("Maximum stack height", 1, 5, 3)
    occupancy = st.slider("Requested occupancy (%)", 0, 100, 67)
    instances = st.number_input("Evaluation instances", 1, 25, 5, key="instances")
    seed = st.number_input("First evaluation seed", 0, 1_000_000_000, 42)
    with st.expander("Training and solver limits"):
        episodes = st.number_input("Neural training episodes", 1, 2_000, 300, key="training_episodes")
        expansions = st.number_input("A* maximum expansions", 0, 25_000, 10_000)
        milp_limit = st.number_input("MILP seconds per instance", 0.0, 5.0, 1.0, step=0.25)
    submitted = st.form_submit_button("Run benchmark", type="primary")

if submitted:
    boxes = round(stacks * height * occupancy / 100)
    with st.spinner("Training the neural policy and running the solvers…"):
        st.session_state["results"] = benchmark(
            stacks, height, boxes, seed=seed, instances=instances,
            training_episodes=episodes, max_expansions=expansions, milp_time_limit=milp_limit,
        )

rows = st.session_state.get("results")
if not rows:
    st.info("Choose a warehouse configuration and run a benchmark to see the results.")
    st.stop()

first = rows[0]
seeds = list(dict.fromkeys(row.seed for row in rows))
st.subheader(f"{first.stacks} stacks × {first.height} high · {first.occupancy:.1%} occupied")
st.caption(f"{first.boxes} boxes per instance · {len(seeds)} evaluation seeds")
summary = summarize(rows)
completed = [row for row in summary if row["completed"]]
if completed:
    st.bar_chart(
        completed, x="solver", y="mean_relocations",
        x_label="Solver", y_label="Mean relocations",
    )
else:
    st.info("No solver completed an instance.")
for row in summary:
    if row["completed"] == 0:
        counts = (
            (row["limits"], "limit reached"),
            (row["infeasible"], "proven infeasible"),
            (row["deadlocks"], "deadlock"),
        )
        outcomes = ", ".join(f"{count} {label}" for count, label in counts if count)
        st.caption(f'{row["solver"]} completed 0 of {row["runs"]} runs ({outcomes}).')
st.caption("Relocation means use completed runs. Gaps use runs with a proven optimum.")
st.dataframe(summary, hide_index=True)

with st.expander("Inspect an instance", expanded=True):
    selected_seed = st.selectbox("Evaluation seed", seeds)
    warehouse = generate_instance(first.stacks, first.height, first.boxes, seed=selected_seed)
    levels = [
        {
            "Level": level + 1,
            **{
                f"Stack {index + 1}": stack[level] if level < len(stack) else None
                for index, stack in enumerate(warehouse.stacks)
            },
        }
        for level in reversed(range(warehouse.max_height))
    ]
    st.dataframe(levels, hide_index=True)
    st.dataframe(
        [
            {
                key: value for key, value in asdict(row).items()
                if key in {"solver", "status", "relocations", "runtime_seconds", "optimality_gap"}
            }
            for row in rows if row.seed == selected_seed
        ],
        hide_index=True,
    )

st.download_button("Download run data (CSV)", results_csv(rows), "stackopt-benchmark.csv", "text/csv")
