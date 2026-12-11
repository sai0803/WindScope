"""Workflow 3: scan an existing, hand-built appendix workbook for the errors that slip through review."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from windscope.eya import qa

DATA = Path(__file__).resolve().parents[1] / "data"


def render():
    with st.sidebar:
        st.subheader("Check an existing appendix")
        up = st.file_uploader("Appendix workbook (.xlsx)", type=["xlsx", "xlsm"])
    st.write("Checks every sheet with a per-WTG table: P50/P75/P90 rows labelled with a different turbine than the AEP "
             "row they are computed from, duplicate labels, summary formulas whose ranges miss turbines, capacity and "
             "hours typed inside formulas (compared with the Power Curve sheet), and the uncertainty input used.")
    if up is None:
        st.caption("Showing a synthetic appendix with two planted errors. Upload your own workbook in the sidebar; "
                   "it is read in memory and not stored.")
    f = qa.check_workbook(up if up is not None else DATA / "sample_appendix_flawed.xlsx")
    n_err = int((f["severity"] == "error").sum())
    n_warn = int((f["severity"] == "warning").sum())
    (st.error if n_err else st.warning if n_warn else st.success)(f"{n_err} errors, {n_warn} warnings")
    st.dataframe(f, width="stretch")
