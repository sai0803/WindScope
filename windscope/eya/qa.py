"""Checks on the WindPRO results before they go into the EYA: labels, spacing, outliers, capacity basis.

Each finding has a severity (error / warning / info), the check name, the item and a detail line.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .park import has_coordinates


def _f(sev, check, item, detail):
    return {"severity": sev, "check": check, "item": item, "detail": detail}


def local_xy(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Metres from projected coordinates, or a local equirectangular projection of lon/lat."""
    if {"easting", "northing"} <= set(d) and d[["easting", "northing"]].notna().all().all():
        return d["easting"].to_numpy(float), d["northing"].to_numpy(float)
    lat0 = np.radians(d["latitude"].mean())
    x = np.radians(d["longitude"].to_numpy(float)) * 6371000 * np.cos(lat0)
    y = np.radians(d["latitude"].to_numpy(float)) * 6371000
    return x, y


def spacing_violations(d: pd.DataFrame, rotor_d: float, wind_axis_deg: float = 255.0,
                       along_d: float = 7.0, cross_d: float = 5.0) -> pd.DataFrame:
    """Pairs inside the along x cross ellipse (e.g. 7D x 5D around the prevailing wind axis)."""
    x, y = local_xy(d)
    th = np.radians(wind_axis_deg)
    ux, uy = np.sin(th), np.cos(th)                       # unit vector along the wind axis (bearing)
    rows = []
    lab = d["label"].to_numpy()
    for i in range(len(d)):
        dx, dy = x[i + 1:] - x[i], y[i + 1:] - y[i]
        a = dx * ux + dy * uy
        c = dx * uy - dy * ux
        q = (a / (along_d * rotor_d)) ** 2 + (c / (cross_d * rotor_d)) ** 2
        for j in np.nonzero(q < 1)[0]:
            rows.append({"wtg_a": lab[i], "wtg_b": lab[i + 1 + j], "distance_m": float(np.hypot(dx[j], dy[j])),
                         "along_axis_m": float(abs(a[j])), "cross_axis_m": float(abs(c[j])), "ellipse_ratio": float(np.sqrt(q[j]))})
    return pd.DataFrame(rows, columns=["wtg_a", "wtg_b", "distance_m", "along_axis_m", "cross_axis_m", "ellipse_ratio"])


def _robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    return (x - med) / mad if mad else x * 0


def check_layout(d: pd.DataFrame, rotor_d: float | None = None, wind_axis_deg: float = 255.0,
                 along_d: float = 7.0, cross_d: float = 5.0, hub_height: float | None = None,
                 rated_mw: float | None = None, power_curve_max_mw: float | None = None) -> pd.DataFrame:
    out = []
    dup = d["label"][d["label"].duplicated(keep=False)].unique()
    for lab in dup:
        out.append(_f("error", "duplicate label", lab, "Label appears more than once"))
    for c in ("gross_mwh", "wake_pct", "free_ws"):
        if c in d:
            for lab in d.loc[d[c].isna(), "label"]:
                out.append(_f("error", "missing value", lab, f"{c} is empty"))
    if rotor_d and has_coordinates(d):
        sv = spacing_violations(d, rotor_d, wind_axis_deg, along_d, cross_d)
        for r in sv.itertuples():
            out.append(_f("warning", f"spacing {along_d:g}D x {cross_d:g}D", f"{r.wtg_a} / {r.wtg_b}",
                          f"{r.distance_m:.0f} m apart ({r.along_axis_m:.0f} m along, {r.cross_axis_m:.0f} m across "
                          f"the {wind_axis_deg:g} deg axis); limits {along_d * rotor_d:.0f} m x {cross_d * rotor_d:.0f} m"))
    if "wake_pct" in d and len(d) >= 8:
        z = _robust_z(d["wake_pct"])
        for lab, w, zz in zip(d["label"], d["wake_pct"], z):
            if zz > 3.5:
                out.append(_f("warning", "wake outlier", lab, f"wake {w:.2f} % vs median {d['wake_pct'].median():.2f} %"))
    if {"free_ws", "gross_mwh"} <= set(d) and len(d) >= 8:
        ok = d[["free_ws", "gross_mwh"]].dropna()
        # without a spread of wind speeds there is no trend to compare with
        b, a = np.polyfit(ok["free_ws"], ok["gross_mwh"], 1) if len(ok) > 2 and ok["free_ws"].std() > 1e-6 else (0.0, ok["gross_mwh"].mean())
        resid = d["gross_mwh"] - (a + b * d["free_ws"])
        z = _robust_z(resid)
        for lab, zz, g, ws in zip(d["label"], z, d["gross_mwh"], d["free_ws"]):
            if abs(zz) > 4:
                out.append(_f("warning", "gross vs wind speed", lab,
                              f"gross {g:.0f} MWh does not follow the park's gross-to-wind-speed trend at {ws:.2f} m/s "
                              "(different power curve, hub height or air density for this WTG?)"))
    if hub_height and "hub_height" in d:
        for lab, h in zip(d["label"], d["hub_height"]):
            if pd.notna(h) and abs(h - hub_height) > 0.5:
                out.append(_f("warning", "hub height", lab, f"{h:g} m in the export vs {hub_height:g} m in the report"))
    if rated_mw and "gross_mwh" in d:
        cf = d["gross_mwh"] / (rated_mw * 8766) * 100
        for lab, c in zip(d["label"], cf):
            if c < 15 or c > 60:
                out.append(_f("warning", "gross capacity factor", lab, f"{c:.1f} % on a {rated_mw:g} MW basis"))
    if rated_mw and power_curve_max_mw and abs(power_curve_max_mw - rated_mw) > 0.01:
        out.append(_f("warning", "capacity basis", "all",
                      f"PLF uses {rated_mw:g} MW but the power curve reaches {power_curve_max_mw:g} MW; "
                      f"PLF on the curve maximum would be {rated_mw / power_curve_max_mw * 100 - 100:+.1f} % relative. "
                      "State the basis in the report."))
    if not out:
        out.append(_f("info", "layout", "all", "No issues found"))
    return pd.DataFrame(out)
