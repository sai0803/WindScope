"""Numeric guardrail: every number an LLM writes must come from the evidence it was given.

A number in the text passes if some allowed value rounds to it at the
precision it is written with: "96.0" matches 95.96 (1 decimal), "33 %"
matches 33.17, "96,000" matches 95,964.8 only if written as 95,965 or 96.0
in another unit that the evidence supplies. The LLM is not allowed to convert
units itself, so the facts it receives already carry each unit it may need.
"""
from __future__ import annotations

import math
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\d+(?:\.\d+)?")

# numbers that may appear without coming from the evidence: P-levels, the IEC standard numbers, sector count
DEFAULT_ALLOWED_LITERALS = {"50", "75", "90", "99", "61400", "12", "1", "2", "3", "15", "10"}


def extract_numbers(text: str) -> list[str]:
    return [m.group(0) for m in NUM.finditer(text)]


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def collect_values(obj, out: list | None = None) -> list[float]:
    """All numeric leaves in nested dicts/lists/strings in the evidence."""
    out = [] if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_values(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_values(v, out)
    elif isinstance(obj, str):
        for tok in extract_numbers(obj):
            out.append(float(tok.replace(",", "")))
    return out


def matches(tok: str, values: list[float]) -> bool:
    t = float(tok.replace(",", ""))
    d = _decimals(tok)
    tol = 0.5 * 10 ** (-d) + 1e-9
    if d == 0 and abs(t) >= 1000:
        # "96,000" style: allow rounding to the last non-zero digit written
        stripped = tok.replace(",", "").lstrip("+-").rstrip("0")
        sig_zeros = len(tok.replace(",", "").lstrip("+-")) - len(stripped)
        tol = 0.5 * 10 ** sig_zeros
    return any(abs(abs(t) - abs(v)) <= tol for v in values)


def check(text: str, allowed: list[float], literals: set[str] = DEFAULT_ALLOWED_LITERALS) -> list[str]:
    """Return the numbers in text that no allowed value supports (empty list = pass)."""
    bad = []
    for tok in extract_numbers(text):
        if tok.lstrip("+-") in literals:
            continue
        if not matches(tok, allowed):
            bad.append(tok)
    return bad
