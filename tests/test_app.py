"""Smoke tests: every workflow page renders on the sample data without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["1. Mast data to WindPRO", "2. WindPRO results to EYA", "3. Check an existing appendix",
         "Resource and yield analysis"]


@pytest.fixture(scope="module")
def app(root):
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=240)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, (page, app.exception)


def test_eya_page_metrics(app):
    app.sidebar.radio[0].set_value(PAGES[1]).run()
    labels = [m.label for m in app.metric]
    assert labels[:6] == ["WTGs", "Capacity (MW)", "Gross (GWh/yr)", "Net P50 (GWh/yr)", "P90 (GWh/yr)", "PLF P50 (%)"]


def test_v1_ai_modules_render(root):
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=240)
    at.run()
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    for opt in ["Power curve anomalies", "ML gap filling", "Assistant", "Report narrative"]:
        next(r for r in at.radio if r.label == "Module").set_value(opt).run()
        assert not at.exception, (opt, at.exception)
