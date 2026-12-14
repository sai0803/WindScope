"""Read the LLM settings from Streamlit secrets or environment variables."""
from __future__ import annotations

import os

import streamlit as st

from windscope.ai import llm

HELP = ("Add a free Groq key to enable this: GROQ_API_KEY in .streamlit/secrets.toml or in the app's Secrets on "
        "Streamlit Cloud (get one at console.groq.com/keys). ANTHROPIC_API_KEY with LLM_PROVIDER = \"anthropic\" also works.")


def _get(name: str):
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return v or os.environ.get(name)


def get_llm():
    """(client, provider, model) or None when no key is set."""
    try:
        return llm.from_settings(_get)
    except Exception as e:  # e.g. anthropic package missing
        st.error(f"LLM setup failed: {e}")
        return None


def caption(cfg) -> None:
    st.caption(f"Model: {cfg[2]} via {cfg[1].capitalize()}")
