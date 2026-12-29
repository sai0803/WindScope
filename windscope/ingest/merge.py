"""Combine redundant anemometers at one height, avoiding mast shadow.

A lattice mast slows the wind behind it. With two booms at one height (e.g.
330 and 150 deg), for each record use the anemometer whose boom points into
the wind. When neither is shadowed, average them. When one is invalid, use the
other. This is the standard IEC 61400-12-1 / MEASNET practice and is what you
would otherwise configure by hand in WindPRO or Windographer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def angular_diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def shadowed(wd: pd.Series, boom_bearing: float, half_width: float = 30.0) -> pd.Series:
    """True when the wind blows from behind the mast onto this boom's anemometer."""
    return pd.Series(angular_diff(wd, (boom_bearing + 180) % 360) < half_width, index=wd.index)


def merge_pair(a: pd.Series, b: pd.Series, bearing_a: float, bearing_b: float, wd: pd.Series,
               half_width: float = 30.0) -> tuple[pd.Series, pd.Series]:
    """Return merged series and the source used per record ('a', 'b', 'mean', '')."""
    sa = shadowed(wd, bearing_a, half_width)
    sb = shadowed(wd, bearing_b, half_width)
    va, vb = a.notna(), b.notna()
    out = pd.Series(np.nan, index=a.index)
    src = pd.Series("", index=a.index, dtype=object)
    both = va & vb & ~sa & ~sb
    out[both], src[both] = (a[both] + b[both]) / 2, "mean"
    use_a = va & (~vb | sb) & ~both
    out[use_a], src[use_a] = a[use_a], "a"
    use_b = vb & (~va | sa) & ~both & ~use_a
    out[use_b], src[use_b] = b[use_b], "b"
    return out, src


def merge_redundant(clean: pd.DataFrame, sensors: pd.DataFrame, half_width: float = 30.0) -> tuple[pd.DataFrame, dict]:
    """Replace each pair WS_<h>_<orient> with one WS_<h> column. Returns (frame, report)."""
    out = clean.copy()
    report = {}
    ws = sensors[(sensors["kind"] == "WS") & sensors["column"].notna()]
    vanes = sensors[(sensors["kind"] == "WD") & sensors["column"].notna()]
    for h, grp in ws.groupby("height_m"):
        if len(grp) < 2:
            continue
        g = grp.iloc[:2]
        ca, cb = g["column"].tolist()
        # nearest vane in height, preferring a valid record from any vane as fallback
        vane_cols = (vanes.assign(d=(vanes["height_m"] - h).abs()).sort_values("d")["column"].tolist())
        wd = pd.Series(np.nan, index=out.index)        # without a vane no boom can be called shadowed: average both
        for vc in vane_cols:
            wd = wd.fillna(out[vc])
        merged, src = merge_pair(out[ca], out[cb], g["bearing_deg"].iloc[0], g["bearing_deg"].iloc[1], wd, half_width)
        name = f"WS_{h:g}"
        out[name] = merged
        sd_a, sd_b = out.get(ca + "_SD"), out.get(cb + "_SD")
        if sd_a is not None and sd_b is not None:
            sd = pd.Series(np.nan, index=out.index)
            sd[src == "a"], sd[src == "b"] = sd_a[src == "a"], sd_b[src == "b"]
            sd[src == "mean"] = (sd_a[src == "mean"] + sd_b[src == "mean"]) / 2
            out[name + "_SD"] = sd
        counts = src.value_counts()
        report[name] = {"from": [ca, cb], "used_a_%": 100 * counts.get("a", 0) / len(src),
                        "used_b_%": 100 * counts.get("b", 0) / len(src),
                        "mean_%": 100 * counts.get("mean", 0) / len(src),
                        "ratio_b_over_a_clear": float((out[cb][src == "mean"] / out[ca][src == "mean"]).median())
                        if (src == "mean").any() else None}
    return out, report
