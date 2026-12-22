"""WindScope dashboard. Run: streamlit run streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app import agent_page, scorecard_page, v1_page, mast_page, eya_page, check_page  # noqa: E402

DATA = ROOT / "data"
st.set_page_config(page_title="WindScope", layout="wide")



PAGES = {
    "AI agent": agent_page.render,
    "Agent scorecard": scorecard_page.render,
    "1. Mast data to WindPRO": mast_page.render,
    "2. WindPRO results to EYA": eya_page.render,
    "3. Check an existing appendix": check_page.render,
    "Resource and yield analysis": v1_page.render,
}
with st.sidebar:
    st.header("WindScope")
    st.caption("EYA copilot around WindPRO")
    page = st.radio("Workflow", list(PAGES), label_visibility="collapsed")
    st.divider()
PAGES[page]()
