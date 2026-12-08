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
    app.number_input(key="stacks").set_value(7)
    app.slider[0].set_value(50)
    app.number_input(key="instances").set_value(2)
    app.number_input(key="training_episodes").set_value(2)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 5
    assert "7 stacks" in app.subheader[0].value
    app.selectbox[0].set_value(43).run()
    assert not app.exception
    assert len(app.dataframe[2].value) == 5
    assert len(app.get("download_button")) == 1
