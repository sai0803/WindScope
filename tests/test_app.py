"""Both tools in the real app, on the demo data and on an uploaded file."""
import json

import pytest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

from windscope.ai import llm

MAST, EYA = "Mast data validation", "WindPRO results to EYA Excel"


@pytest.fixture(autouse=True)
def clean_home(monkeypatch, tmp_path):
    """No key, and no masts learned on this computer."""
    from windscope.autoqc import learn
    monkeypatch.setattr(learn, "FOLDER", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def start(root, page=MAST, **state):
    at = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    if page != MAST:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    return at


def test_two_tools_and_nothing_else(root):
    at = start(root)
    assert at.sidebar.radio[0].options == [MAST, EYA]
    assert [t.label for t in at.tabs] == ["Result", "What was removed", "Sensors", "Accuracy"]
    assert [b.label for b in at.get("download_button")] == ["Download validated data for WindPRO", "Download QC report"]


def test_eya_page(root):
    at = start(root, EYA)
    assert [m.label for m in at.metric] == ["WTGs", "Capacity (MW)", "Gross (GWh/yr)", "Net P50 (GWh/yr)", "P90 (GWh/yr)", "PLF P50 (%)"]
    assert [b.label for b in at.get("download_button")] == ["Download the EYA Excel"]
    next(r for r in at.radio if r.label == "Uncertainty").set_value("From components").run()
    assert not at.exception


def test_ai_settles_the_doubtful_periods(root, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(llm.Groq, "ask", lambda self, prompt: json.dumps(
        [{"id": p["id"], "decision": "remove", "reason": "The sensor keeps failing."} for p in json.loads(prompt.split("Periods:\n")[1])]))
    at = start(root)
    next(b for b in at.button if b.label == "Let the AI decide these").click().run()
    assert not at.exception and any("The AI decided" in i.value for i in at.info)
    assert any(c.value == "decided by AI" for c in at.caption)


def test_older_logger_file_uploaded(root):
    from test_mast_files import sdr
    lines = (root / "data" / "sample_symphonie_export.txt").read_text().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith("Timestamp"))
    old = sdr(("".join(lines[:i + 1]), lines[i + 1:i + 20001]), "%Y-%m-%d %H:%M:%S")
    f = UploadedFile(UploadedFileRec("x1", "old_logger.txt", "text/plain", old.encode()), None)
    at = start(root, _mast_files=[f])
    assert any("Symphonie Data Retriever" in m.value for m in at.markdown)


def test_a_compared_mast_is_used_and_listed(root, tmp_path):
    from windscope.autoqc import learn, simulate
    from windscope.ingest import mast_file
    df, s, truth, _ = simulate.mast(6001)
    export = mast_file.MastExport({"name": "x"}, s.assign(channel=range(1, len(s) + 1)), df, df[[]])
    learn.Library(tmp_path).add("My mast", export, df[list(truth)].where(truth != 1).round(2))
    at = start(root)
    assert any("learned from 1 of your masts" in m.value for m in at.markdown)
    assert any(h.value == "Accuracy on your masts" for h in at.subheader)
