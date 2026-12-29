"""File inputs shared by the pages.

Streamlit forgets an upload as soon as its page is left. Uploads are kept in the session here, so a mast file loaded on
one page is still there after a visit to another. Nothing is written to disk.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope import pipeline
from windscope.ingest import mast_file

DATA = Path(__file__).resolve().parents[1] / "data"
MAST_TYPES = ["txt", "csv", "dat", "tsv", "log", "xlsx", "xls", "rld", "rwd"]
MAST_HELP = ("NRG SymphoniePRO or Symphonie Data Retriever text export, Windographer or Campbell text, CSV or Excel. "
             "Select several files at once to join monthly exports. Leave empty to use the synthetic demo mast.")


def upload(label: str, slot: str, **kw):
    """A file_uploader whose file survives a change of page. slot names what is kept."""
    key = f"_{slot}_widget"

    def changed():
        st.session_state[f"_{slot}"] = st.session_state[key]
    new = st.file_uploader(label, key=key, on_change=changed, **kw)
    if new:
        st.session_state[f"_{slot}"] = new
        return new
    kept = st.session_state.get(f"_{slot}")
    if not kept:
        return None
    files = kept if isinstance(kept, list) else [kept]
    st.caption("Still using " + ", ".join(f.name for f in files))
    if st.button("Remove file", key=f"_{slot}_clear"):
        st.session_state[f"_{slot}"] = None
        st.rerun()
    return kept


def on_own_computer() -> bool:
    """True when the app runs on the computer it is viewed on. Real masts are stored only then, never on a public demo."""
    host = (st.context.headers.get("Host") or "").split(":")[0].lower()
    return host in ("localhost", "127.0.0.1", "")


def file_id(files) -> str:
    """Changes when the content changes, so edits made for one file are never applied to the next."""
    if not files:
        return "demo"
    files = files if isinstance(files, list) else [files]
    return hashlib.md5("|".join(getattr(f, "file_id", "") + f.name + str(f.size) for f in files).encode()).hexdigest()[:10]


@st.cache_data(show_spinner="Reading the mast file", max_entries=4)
def load_table(files) -> mast_file.LoggerTable:
    return mast_file.load(files if files else DATA / "sample_symphonie_export.txt")


def loaded_mast():
    """(export, name) set by the Mast data page, with the engineer's sensor corrections, or None. The demo does not count."""
    return st.session_state.get("mast_export")


@st.cache_data(show_spinner="Reading the mast file", max_entries=4)
def mast_frame(files) -> tuple[pd.DataFrame, list[str], dict]:
    """Standard columns for the yield page from any mast file."""
    m = mast_file.read(files)
    todo = mast_file.missing(m)
    if not any(c.startswith("WS_") for c in m.data):
        raise ValueError(todo[0].replace("In the Sensors table", "Open the file on the Mast data to WindPRO page, and in its Sensors table"))
    df, notes = pipeline.mast_frame(m)
    return df, m.notes + todo + notes, m.site


@st.cache_data(show_spinner="Reading the reference", max_entries=12)
def reference_frame(file) -> pd.DataFrame:
    """ERA5 / MERRA-2 series from any dated table, in m/s."""
    if file is None:
        file = DATA / "sample_reference.csv"
    m = mast_file.read(file)
    if not any(c.startswith("WS_") for c in m.data):
        raise ValueError("no wind speed column with a height in its name (for example WS_100). Columns: "
                         + ", ".join(str(x) for x in m.sensors["source"].dropna())[:200])
    return m.data
