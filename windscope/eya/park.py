"""Read per-turbine results from WindPRO (PARK 'Result to file' export) or a simple CSV.

Output columns (one row per WTG):
    label, phase, easting, northing, longitude, latitude, elevation, hub_height,
    free_ws, gross_mwh, wake_pct, park_mwh, utm_zone
Exports with only longitude and latitude also get UTM easting and northing.
gross_mwh is the wake-free yield; park_mwh the wake-reduced PARK result.
WindPRO writes Result (with wake) and Efficiency, so gross = Result / Efficiency.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..geo import to_utm
from ..ingest.mast_file import _bytes, decode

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
    "turbine": ["type-generator", "type", "turbine type", "wtg type"],
    "rated_kw": ["power, rated", "rated power"],
    "rotor_d": ["rotor diameter"],
}


def _norm(s) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\[.*?\]|\(.*?\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _find_header_row(raw: pd.DataFrame) -> int | None:
    for i in range(min(len(raw), 40)):
        vals = {_norm(v) for v in raw.iloc[i].tolist() if pd.notna(v)}
        if vals & {"label", "user label", "site name", "wtg", "name", "id"} and (vals & {"result", "result-park", "gross aep", "gross", "gross_mwh", "park_mwh", "free mean wind speed", "mean free wind speed"}):
            return i
    return None


def _numbers(s: pd.Series) -> pd.Series:
    """Numbers written as 21543.2, 21,543.2 or 21543,2 (decimal comma)."""
    if pd.api.types.is_numeric_dtype(s):
        return s
    t = s.map(lambda v: v if v is None or isinstance(v, (int, float)) else str(v).strip().strip('"').rstrip("%").strip())
    txt = t[t.map(lambda v: isinstance(v, str) and "," in v)]
    if len(txt):
        thousands = txt.str.match(r"^-?\d{1,3}(,\d{2,3})*,\d{3}(\.\d+)?$").all()
        fix = (lambda v: v.replace(",", "")) if thousands else (lambda v: v.replace(".", "").replace(",", "."))
        t = t.map(lambda v: fix(v) if isinstance(v, str) and "," in v else v)
    return pd.to_numeric(t, errors="coerce")


def has_coordinates(d: pd.DataFrame) -> bool:
    return any({a, b} <= set(d) and d[[a, b]].notna().all().all() for a, b in (("easting", "northing"), ("longitude", "latitude")))


def _coord(v):
    """'78.955778° E' -> 78.955778 (W and S negative); numbers pass through."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    m = re.match(r"\s*([-\d.]+)\s*°?\s*([NSEW])?", str(v))
    if not m:
        return np.nan
    x = float(m.group(1))
    return -x if m.group(2) in ("S", "W") else x


def is_export(grid: pd.DataFrame) -> bool:
    """True for a WindPRO result sheet: a label column with Result and Efficiency."""
    h = _find_header_row(grid)
    return h is not None and {"result", "efficiency"} <= {_norm(v) for v in grid.iloc[h]}


def read_grid(source) -> pd.DataFrame:
    """The sheet or text file exactly as exported, one cell per column, no header."""
    name = getattr(source, "name", str(source)).lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        # the results are often not on the first sheet; an appendix workbook also holds the raw export, which has more in it
        sheets = pd.read_excel(source, header=None, sheet_name=None)
        found = [(s, _find_header_row(s)) for s in sheets.values()]
        found = [(s, h) for s, h in found if h is not None]
        if not found:
            raise ValueError("No results table found on any sheet (" + ", ".join(sheets) + "). It needs a header row with a label "
                             "column and Result + Efficiency, or Gross + Wake loss.")
        return next((s for s in sheets.values() if is_export(s)), found[0][0])
    text = decode(_bytes(source)[0])
    if not text.strip():
        raise ValueError("the file is empty")
    sep = "\t" if text.count("\t") > text.count(";") and text.count("\t") > text.count(",") else (";" if text.count(";") > text.count(",") else ",")
    rows = [l.rstrip("\r").split(sep) for l in text.splitlines() if l.strip()]
    width = max(len(r) for r in rows)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in rows])   # header lines are ragged


def _stated_zone(grid: pd.DataFrame, h: int) -> str | None:
    """'44N' from a title line such as 'UTM (north)-WGS84 Zone: 44'."""
    t = " ".join(str(v) for v in grid.iloc[:h + 2].to_numpy().ravel() if pd.notna(v))
    m = re.search(r"UTM.{0,40}?zone\s*:?\s*(\d{1,2})\s*([NS]\b)?", t, re.I)
    if not m:
        return None
    south = (m.group(2) or "").upper() == "S" or re.search(r"UTM\s*\(?\s*south", t, re.I)
    return f"{int(m.group(1))}{'S' if south else 'N'}"


def read_table(source) -> pd.DataFrame:
    return table(read_grid(source))


def table(raw: pd.DataFrame) -> pd.DataFrame:
    h = _find_header_row(raw) or 0
    df = raw.iloc[h + 1:].copy()
    df.columns = [_norm(c) for c in raw.iloc[h]]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].dropna(how="all")
    df.attrs["utm_zone"] = _stated_zone(raw, h)
    return df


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
        elif c not in ("label", "phase", "turbine"):
            out[c] = _numbers(out[c])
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
    out["phase"] = out["phase"].fillna("All").astype(str)
    if out.empty:
        raise ValueError("The table has a header but no turbine rows with numbers")
    missing = [c for c in ("gross_mwh", "wake_pct") if c not in out]
    if missing:
        raise ValueError(f"Could not derive {missing}; need Result + Efficiency, or Gross + Wake columns. "
                         f"The file has: {', '.join(str(c) for c in df.columns if str(c) not in ('', 'nan'))[:300]}")
    zone = df.attrs.get("utm_zone")
    if not {"easting", "northing"} <= set(out) and {"longitude", "latitude"} <= set(out) \
            and out[["longitude", "latitude"]].notna().all().all():
        out["easting"], out["northing"], zone = to_utm(out["longitude"], out["latitude"])
    if zone and "easting" in out:
        out["utm_zone"] = zone
    return out.reset_index(drop=True)


def read(source, phase_pattern: str = r"_P(\d+)_") -> pd.DataFrame:
    return standardise(read_table(source), phase_pattern)
