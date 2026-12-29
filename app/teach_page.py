"""Teach the fault model with masts that were already cleaned, and see how good it is."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope.autoqc import learn
from windscope.ingest import mast_file
from app import uploads

MEASURED = Path(__file__).resolve().parents[1] / "docs" / "auto_validation.json"


def _teach():
    if not uploads.on_own_computer():
        st.info("This part works only when WindScope runs on your own computer, because it stores what it learns there.")
        return
    lib = learn.Library()
    st.write("Give one mast at a time: the raw file, and the same mast after you cleaned it in WindPRO. The difference shows the model "
             "what you removed. Only numbers for the model are stored, in the .windscope folder of your home folder. "
             "Nothing is uploaded and nothing goes to GitHub.")
    c = st.columns(2)
    raw = c[0].file_uploader("Raw mast file", type=uploads.MAST_TYPES, accept_multiple_files=True, help=uploads.MAST_HELP)
    clean = c[1].file_uploader("Cleaned file from WindPRO", type=uploads.MAST_TYPES,
                               help="Time series export with the disabled readings left out, same time step as the raw file.")
    name = st.text_input("Name for this mast", help="Used only in the table below.")
    if st.button("Learn from this mast", type="primary", disabled=not (raw and clean and name.strip())):
        try:
            with st.spinner("Comparing the files, testing the model on this mast, then learning from it"):
                r = lib.add(name, mast_file.read(raw), clean)
        except (learn.PairError, mast_file.MastFileError) as e:
            st.error(str(e))
        else:
            for n in r["notes"]:
                st.info(n)
            st.success(f"Learned from {r['mast']}. Before learning from it, the model found {r['found_pct']} % of what you had removed, "
                       f"and removed {r['good_removed_pct']} % of what you had kept. Load your next mast on the Mast data page to use it.")
    s = lib.scores()
    if s.empty:
        st.write("No masts taught yet.")
        return
    st.subheader("How well it does on your masts")
    st.write("Each mast was tested before the model learned from it, so this is what you can expect on a new mast.")
    st.dataframe(s.rename(columns={"learned_from_before": "masts learned before", "engineer_removed": "readings you removed",
                                   "found_pct": "found by the model %", "rules_found_pct": "found by rules only %",
                                   "good_removed_pct": "good readings removed %", "agree_pct": "same answer as you %"})
                 [["mast", "masts learned before", "readings you removed", "found by rules only %", "found by the model %",
                   "good readings removed %", "same answer as you %"]], width="stretch", hide_index=True)
    c = st.columns([2, 1])
    gone = c[0].selectbox("Forget a mast", lib.names())
    if c[1].button("Forget it"):
        lib.remove(gone)
        st.rerun()


def _measured():
    r = json.loads(MEASURED.read_text())
    st.subheader("Starting point: planted faults")
    st.write(f"Before it learns from you, the model knows only made-up masts. These are its results on {r['masts']} other made-up masts, where we "
             "know the right answer for every reading. They are not results for real masts.")
    a = pd.DataFrame(r["sensors"]).T
    st.dataframe(a[["rules_found_pct", "auto_found_pct", "asked_pct", "auto_healthy_removed_pct"]].rename(columns={
        "rules_found_pct": "faulty readings found by rules only %", "auto_found_pct": "found and removed automatically %",
        "asked_pct": "raised as doubtful %", "auto_healthy_removed_pct": "healthy readings removed by mistake %"}), width="stretch")
    st.dataframe(pd.DataFrame(r["faults"]).rename(columns={
        "faulty_readings": "faulty readings", "rules_found_pct": "rules only %", "auto_found_pct": "automatic %", "asked_pct": "doubtful %"}),
        width="stretch", hide_index=True)
    st.caption("Vanes score lower because a mast often has one or two. With one vane there is nothing to compare it with, and two that "
               "disagree do not show which one is wrong.")


def render():
    _teach()
    _measured()
