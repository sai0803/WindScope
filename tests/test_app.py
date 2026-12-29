"""Smoke tests: every workflow page renders on the sample data without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["1. Mast data to WindPRO", "2. WindPRO results to EYA", "3. Check an existing appendix",
         "Resource and yield analysis", "AI agent", "Agent scorecard", "Teach it your masts"]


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


@pytest.mark.parametrize("job,first_file", [("Mast file to WindPRO", "mast_clean_timeseries.txt"),
                                            ("PARK results to EYA", "EYA_appendix.xlsx")])
def test_agent_page_runs_to_files(root, monkeypatch, job, first_file):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=240)
    at.run()
    at.sidebar.radio[0].set_value("AI agent").run()
    next(r for r in at.radio if r.label == "Job").set_value(job).run()
    next(b for b in at.button if b.label == "Start").click().run()
    assert at.session_state.agent.status == "waiting" and not at.session_state.agent.ws.files
    for _ in range(12):
        ask = [b for b in at.button if b.key and b.key.startswith("opt_") and not b.key.endswith("fix_first")]
        if not ask:
            break
        ask[0].click().run()
        assert not at.exception, at.exception
    assert at.session_state.agent.status == "done" and first_file in at.session_state.agent.ws.files


def test_uploaded_mast_reaches_every_page(root):
    """An older-format file goes in once; the yield page and the agent then work on it, not on the demo data."""
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
    from test_mast_files import sdr

    lines = (root / "data" / "sample_symphonie_export.txt").read_text().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith("Timestamp"))
    old = sdr(("".join(lines[:i + 1]), lines[i + 1:i + 20001]), "%Y-%m-%d %H:%M:%S")
    f = UploadedFile(UploadedFileRec("x1", "old_logger.txt", "text/plain", old.encode()), None)
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=240)
    at.session_state["_mast_files"] = [f]
    at.run()
    at.sidebar.radio[0].set_value(PAGES[0]).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    assert any("Symphonie Data Retriever" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    assert any(c.label == "Use Demo from the Mast data page" for c in at.checkbox)
    assert any("calendar months" in w.value for w in at.warning)
    at.sidebar.radio[0].set_value(PAGES[4]).run()
    next(b for b in at.button if b.label == "Start").click().run()
    assert not at.exception and at.session_state.agent.ws.export.site["name"] == "Demo"
