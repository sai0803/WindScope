"""How accurate is the validation? Measured on masts the engineer already cleaned, which it then learns from."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope.autoqc import learn
from windscope.ingest import mast_file
from app import uploads

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _teach():
    if not uploads.on_own_computer():
        st.info("This part works only when WindScope runs on your own computer, because it stores what it learns there.")
        return
    lib = learn.Library()
    st.write("Give a mast you already cleaned in WindPRO: the raw file and your cleaned file. WindScope first validates the raw file on its own "
             "and compares the result with yours. Then it learns from the difference. Only numbers for the model are stored, in the .windscope folder of your home folder. "
             "Nothing is uploaded and nothing goes to GitHub.")
    c = st.columns(2)
    raw = c[0].file_uploader("Raw mast file", type=uploads.MAST_TYPES, accept_multiple_files=True, help=uploads.MAST_HELP)
    clean = c[1].file_uploader("Cleaned file from WindPRO", type=uploads.MAST_TYPES,
                               help="Time series export with the disabled readings left out, same time step as the raw file.")
    name = st.text_input("Name for this mast", help="Used only in the table below.")
    if st.button("Compare with my cleaning", type="primary", disabled=not (raw and clean and name.strip())):
        try:
            with st.spinner("Comparing the files, testing the model on this mast, then learning from it"):
                r = lib.add(name, mast_file.read(raw), clean)
        except (learn.PairError, mast_file.MastFileError) as e:
            st.error(str(e))
        else:
            for n in r["notes"]:
                st.info(n)
            st.success(f"Learned from {r['mast']}. Before learning from it, the model found {r['found_pct']} % of what you had removed, "
                       f"and removed {r['good_removed_pct']} % of what you had kept. The next mast you validate uses it.")
    s = lib.scores()
    if s.empty:
        st.write("No masts compared yet.")
        return
    st.subheader("Accuracy on your masts")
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
    r = json.loads((DOCS / "real_mast_test.json").read_text())
    p, e = r["planted_faults"], r["engineer_flags"]
    st.markdown("**A real mast it had never seen**")
    st.write(f"The mast is public and comes with its engineer's own flags. WindScope found {e['auto']['found_pct']:g} % of the readings the engineer "
             f"had removed and removed {e['auto']['good_removed_pct']:g} % of the ones the engineer kept. Three sensors that failed for months make up "
             "most of that. Short icing periods were mostly missed.")
    st.write(f"We then planted faults in the healthy part of this mast. The mean speed of a damaged anemometer was off by "
             f"{p['mean_speed_error_pct']['raw']:g} % on average before validation and {p['mean_speed_error_pct']['auto']:g} % after.")
    st.dataframe(pd.DataFrame(p["sensors"]).T.rename(columns={
        "rules_found_pct": "found by rules only %", "auto_found_pct": "found automatically %", "asked_pct": "raised as doubtful %",
        "auto_healthy_removed_pct": "healthy ones removed %"}), width="stretch")
    st.markdown("**Made-up masts**")
    r = json.loads((DOCS / "auto_validation.json").read_text())
    st.write(f"Before it learns from you, the model knows only made-up masts. These are its results on {r['masts']} other made-up masts, where we "
             "know the right answer for every reading. They are not results for real masts.")
    a = pd.DataFrame(r["sensors"]).T
    st.dataframe(a[["rules_found_pct", "auto_found_pct", "asked_pct", "auto_healthy_removed_pct"]].rename(columns={
        "rules_found_pct": "found by rules only %", "auto_found_pct": "found automatically %",
        "asked_pct": "raised as doubtful %", "auto_healthy_removed_pct": "healthy ones removed %"}), width="stretch")
    st.dataframe(pd.DataFrame(r["faults"]).rename(columns={
        "faulty_readings": "faulty readings", "rules_found_pct": "rules only %", "auto_found_pct": "automatic %", "asked_pct": "doubtful %"}),
        width="stretch", hide_index=True)
    st.caption("Vanes score lower because a mast often has one or two. With one vane there is nothing to compare it with, and two that "
               "disagree do not show which one is wrong, unless the anemometers do.")


def render():
    _teach()
    with st.expander("Starting point, before it has seen any of your masts"):
        _measured()
