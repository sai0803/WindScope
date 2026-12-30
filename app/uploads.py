"""File inputs shared by the pages.

Streamlit forgets an upload as soon as its page is left. Uploads are kept in the session here, so a mast file loaded on
one page is still there after a visit to the other. Nothing is written to disk.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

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
