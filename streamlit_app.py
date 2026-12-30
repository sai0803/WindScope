"""WindScope: two tools around WindPRO. Run: streamlit run streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app import eya_page, mast_page  # noqa: E402

st.set_page_config(page_title="WindScope", layout="wide")

# older versions draw no tables (before 1.49) or put a warning on every chart (before 1.51)
if tuple(int(x) for x in st.__version__.split(".")[:2]) < (1, 52):
    st.error(f"This Python has Streamlit {st.__version__}, and WindScope needs 1.52 or newer. Stop the app with Ctrl + C, then run "
             "these two lines in the WindScope folder:")
    st.code(f'"{sys.executable}" -m pip install -r requirements.txt\n"{sys.executable}" -m streamlit run streamlit_app.py', language="bash")
    st.stop()

PAGES = {
    "Mast data validation": mast_page.render,
    "WindPRO results to EYA Excel": eya_page.render,
}
with st.sidebar:
    st.header("WindScope")
    page = st.radio("Tool", list(PAGES), label_visibility="collapsed")
    st.divider()
PAGES[page]()
