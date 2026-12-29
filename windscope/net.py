"""HTTPS that also works on a Mac with Python from python.org, which ships without root certificates."""
from __future__ import annotations

import ssl
import urllib.request
from functools import lru_cache


@lru_cache
def _context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi                    # installed with streamlit
        ctx.load_verify_locations(certifi.where())
    except (ImportError, OSError):
        pass
    return ctx


def urlopen(request, timeout: float = 120):
    return urllib.request.urlopen(request, timeout=timeout, context=_context())
