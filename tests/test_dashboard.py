from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("scipy")

from streamlit.testing.v1 import AppTest


def test_dashboard_runs_benchmark_and_inspects_seed():
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not app.exception
    assert app.info
    stacks_input = app.number_input(key="stacks")
    assert stacks_input.proto.max == 100
    stacks_input.set_value(100)
    app.slider[0].set_value(3)
    app.number_input(key="instances").set_value(2)
    app.number_input(key="training_episodes").set_value(2)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 5
    assert "100 stacks" in app.subheader[0].value
    app.selectbox[0].set_value(43).run()
    assert not app.exception
    assert len(app.dataframe[2].value) == 5
    assert len(app.get("download_button")) == 1


def test_dashboard_explains_missing_solver_bars():
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=20).run()
    app.number_input(key="instances").set_value(1)
    app.number_input(key="training_episodes").set_value(1)
    for widget in app.number_input:
        if widget.label in {"A* maximum expansions", "MILP seconds per instance"}:
            widget.set_value(0)
    app.button[0].click().run()
    assert not app.exception
    captions = {caption.value for caption in app.caption}
    assert "A* completed 0 of 1 runs (1 limit reached)." in captions
    assert "MILP completed 0 of 1 runs (1 limit reached)." in captions
