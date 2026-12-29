"""Workflow 3: scan an existing, hand-built appendix workbook for the errors that slip through review."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from windscope.eya import qa
from app import uploads

DATA = Path(__file__).resolve().parents[1] / "data"


def render():
    with st.sidebar:
        st.subheader("Check an existing appendix")
        up = uploads.upload("Appendix workbook (.xlsx)", "appendix_file", type=["xlsx", "xlsm"])
    st.write("Checks every sheet with a per-WTG table: P50/P75/P90 rows labelled with a different turbine than the AEP "
             "row they are computed from, duplicate labels, summary formulas whose ranges miss turbines, capacity and "
             "hours typed inside formulas (compared with the Power Curve sheet), and the uncertainty input used. If the workbook "
             "also holds the WindPRO export, elevation, gross, wake and wind speed are compared with it turbine by turbine.")
    if up is None:
        st.caption("Showing a synthetic appendix with three planted faults (mislabelled P table, a short formula range, a hard-coded capacity constant). Upload your own workbook in the sidebar; "
                   "it is read in memory and not stored.")
    try:
        f = qa.check_workbook(up if up is not None else DATA / "sample_appendix_flawed.xlsx")
    except Exception as e:
        st.error(f"Could not read the workbook. {e}")
        return
    n_err = int((f["severity"] == "error").sum())
    n_warn = int((f["severity"] == "warning").sum())
    (st.error if n_err else st.warning if n_warn else st.success)(f"{n_err} error{'' if n_err == 1 else 's'}, {n_warn} warning{'' if n_warn == 1 else 's'}")
    st.dataframe(f, width="stretch")
