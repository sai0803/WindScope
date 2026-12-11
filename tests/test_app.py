"""Smoke test: the dashboard renders every tab on sample data without exceptions."""
from streamlit.testing.v1 import AppTest


def test_app_runs(root):
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 7
    assert at.metric[1].label == "Net AEP P50 (GWh/yr)"


def test_ai_tab_modules_render(root):
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=180)
    at.run()
    for opt in ["Power curve anomalies", "ML gap filling", "Assistant", "Report narrative"]:
        at.radio[0].set_value(opt).run()
        assert not at.exception, (opt, at.exception)
