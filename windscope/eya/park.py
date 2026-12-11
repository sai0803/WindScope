"""Read per-turbine results from WindPRO (PARK 'Result to file' export) or a simple CSV.

Output columns (one row per WTG):
    label, phase, easting, northing, longitude, latitude, elevation, hub_height,
    free_ws, gross_mwh, wake_pct, park_mwh
gross_mwh is the wake-free yield; park_mwh the wake-reduced PARK result.
WindPRO writes Result (with wake) and Efficiency, so gross = Result / Efficiency.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {
    "label": ["user label", "label", "wtg", "name", "site name", "id"],
    "easting": ["easting", "east", "x", "utm east"],
    "northing": ["northing", "north", "y", "utm north"],
    "longitude": ["longitude", "lon"],
    "latitude": ["latitude", "lat"],
    "elevation": ["z", "elevation", "elevation [m]", "altitude"],
    "hub_height": ["hub height", "hh"],
    "free_ws": ["free mean wind speed", "mean free wind speed", "free_ws", "free ws", "mean wind speed"],
    "park_mwh": ["result", "result-park", "net aep wake", "park_mwh"],
    "efficiency_pct": ["efficiency", "park efficiency"],
    "gross_mwh": ["gross aep", "gross", "gross_mwh", "result free", "free wtgs result"],
    "wake_pct": ["wake loss", "wake", "wake_pct", "wake loss [%]"],
    "phase": ["phase", "group"],
}


def _norm(s) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\[.*?\]|\(.*?\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _find_header_row(raw: pd.DataFrame) -> int:
    for i in range(min(len(raw), 40)):
        vals = {_norm(v) for v in raw.iloc[i].tolist() if pd.notna(v)}
        if vals & {"label", "user label", "site name", "wtg"} and (vals & {"result", "gross aep", "gross", "free mean wind speed", "mean free wind speed"}):
            return i
    return 0


def _coord(v):
    """'78.955778° E' -> 78.955778 (W and S negative); numbers pass through."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    m = re.match(r"\s*([-\d.]+)\s*°?\s*([NSEW])?", str(v))
    if not m:
        return np.nan
    x = float(m.group(1))
    return -x if m.group(2) in ("S", "W") else x


def read_table(source) -> pd.DataFrame:
    name = getattr(source, "name", str(source)).lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        raw = pd.read_excel(source, header=None, sheet_name=0)
    else:
        text = source.read() if hasattr(source, "read") else Path(source).read_text(errors="replace")
        text = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
        sep = "\t" if text.count("\t") > text.count(";") and text.count("\t") > text.count(",") else (";" if text.count(";") > text.count(",") else ",")
        rows = [l.rstrip("\r").split(sep) for l in text.splitlines() if l.strip()]
        width = max(len(r) for r in rows)
        raw = pd.DataFrame([r + [None] * (width - len(r)) for r in rows])   # header lines are ragged
    h = _find_header_row(raw)
    df = raw.iloc[h + 1:].copy()
    df.columns = [_norm(c) for c in raw.iloc[h]]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    return df.dropna(how="all")


def standardise(df: pd.DataFrame, phase_pattern: str = r"_P(\d+)_") -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for key, names in ALIASES.items():
        col = next((c for n in names for c in df.columns if c == n), None)
        if col is not None:
            out[key] = df[col]
    if "label" not in out:
        raise ValueError("No WTG label column found (expected 'User label', 'Label' or 'Site Name')")
    for c in out.columns:
        if c in ("longitude", "latitude"):
            out[c] = out[c].map(_coord)
        elif c not in ("label", "phase"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[out["label"].notna() & (out["label"].astype(str).str.strip() != "")]
    out = out[~out["label"].astype(str).str.lower().isin(["label", "time:", "[m]"])]
    out = out.dropna(subset=[c for c in ("free_ws", "park_mwh", "gross_mwh") if c in out], how="all")
    out["label"] = out["label"].astype(str).str.strip()

    if "gross_mwh" not in out and {"park_mwh", "efficiency_pct"} <= set(out):
        out["gross_mwh"] = out["park_mwh"] / (out["efficiency_pct"] / 100)
    if "wake_pct" not in out:
        if "efficiency_pct" in out:
            out["wake_pct"] = 100 - out["efficiency_pct"]
        elif {"park_mwh", "gross_mwh"} <= set(out):
            out["wake_pct"] = (1 - out["park_mwh"] / out["gross_mwh"]) * 100
    if "park_mwh" not in out and {"gross_mwh", "wake_pct"} <= set(out):
        out["park_mwh"] = out["gross_mwh"] * (1 - out["wake_pct"] / 100)
    if "phase" not in out:
        ph = out["label"].str.extract(phase_pattern, expand=False)
        out["phase"] = ("P" + ph).where(ph.notna(), "All")
    missing = [c for c in ("gross_mwh", "wake_pct") if c not in out]
    if missing:
        raise ValueError(f"Could not derive {missing}; need Result + Efficiency, or Gross + Wake columns")
    return out.reset_index(drop=True)


def read(source, phase_pattern: str = r"_P(\d+)_") -> pd.DataFrame:
    return standardise(read_table(source), phase_pattern)
