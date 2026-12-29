"""QA checks before an EYA goes to the client.

Two entry points:
- check_layout(wtg, ...): checks on the per-WTG results (labels, spacing, outliers, capacity basis).
- check_workbook(file): scans an existing appendix workbook built by hand and finds the
  errors that slip through review: P-table labels not matching the AEP table,
  hard-coded capacity in formulas, formula ranges that stop at different rows.
Each finding has a severity (error / warning / info), the check name, the item and a detail line.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import park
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


# ---------------------------------------------------------------- workbook checker

def _find_table(ws) -> tuple[int, dict] | None:
    """Locate the per-WTG table: the row where 'Site Name' appears at least twice."""
    for r in range(1, min(ws.max_row, 60) + 1):
        hits = {}
        for c in range(1, min(ws.max_column, 40) + 1):
            v = ws.cell(r, c).value
            if isinstance(v, str) and v.strip().lower().startswith("site name"):
                hits[c] = v
        if len(hits) >= 2:
            return r, hits
    return None


# column in the AEP table, field in the WindPRO export, largest difference that is only rounding
COMPARED = [("elevation", "elevation", 1.0, "m"), ("gross", "gross_mwh", 5.0, "MWh"), ("wake", "wake_pct", 0.06, "%"),
            ("mean free wind", "free_ws", 0.02, "m/s")]


def _export_in(wb) -> pd.DataFrame | None:
    """The WindPRO result sheet inside the workbook, one row per label, if there is one."""
    for ws in wb.worksheets:
        grid = pd.DataFrame(list(ws.values))
        if len(grid) and park.is_export(grid):
            try:
                return park.standardise(park.table(grid)).drop_duplicates("label").set_index("label")
            except ValueError:
                continue
    return None


def _against_export(ws, hdr: int, rows: list, labels: list, export: pd.DataFrame) -> list:
    """Table values that differ from the WindPRO export for the same turbine."""
    out = []
    for name, col, tol, unit in COMPARED:
        c = next((c for c in range(1, min(ws.max_column, 40) + 1)
                  if str(ws.cell(hdr, c).value or "").strip().lower().startswith(name)), None)
        if c is None or col not in export:
            continue
        t = pd.DataFrame({"row": rows, "label": [str(x).strip() for x in labels], "here": [ws.cell(r, c).value for r in rows]})
        t = t[t["here"].map(lambda v: isinstance(v, (int, float)))]
        t["export"] = t["label"].map(export[col])
        t = t.dropna()
        if t.empty:
            continue
        gap = (t["here"] - t["export"]).abs().astype(float)
        bad = t[gap > tol]
        if bad.empty:
            continue
        w = t.loc[gap.idxmax()]
        a, b = np.sort(t["here"].to_numpy(float)), np.sort(t["export"].to_numpy(float))
        moved = len(bad) > 1 and np.mean(np.abs(a - b) <= tol) > 0.95
        out.append(_f("error" if moved else "warning", "differs from WindPRO export", ws.title,
                      f"{ws.cell(hdr, c).value.strip()}: {len(bad)} of {len(t)} rows differ from the export sheet for the same turbine. "
                      f"Largest at row {w['row']}, {w['label']}: {w['here']:g} here, {w['export']:g} {unit} in the export. "
                      + ("The column holds the same values in a different order, so it was pasted against the wrong turbines."
                         if moved else "Confirm where this column came from.")))
    return out


def check_workbook(file) -> pd.DataFrame:
    import openpyxl
    wb = openpyxl.load_workbook(file, data_only=False)
    out = []
    export = _export_in(wb)
    pc_max = None
    for ws in wb.worksheets:
        if "power curve" in ws.title.lower():
            vals = [ws.cell(r, 2).value for r in range(1, ws.max_row + 1)]
            nums = [v for v in vals if isinstance(v, (int, float))]
            if nums:
                pc_max = max(nums)
                pc_max = pc_max / 1000 if pc_max > 100 else pc_max   # kW or MW
    for ws in wb.worksheets:
        t = _find_table(ws)
        if not t:
            continue
        hdr, hits = t
        c1, c2 = sorted(hits)[:2]
        start = hdr + 1
        while start <= ws.max_row and not isinstance(ws.cell(start, c1).value, str):
            start += 1
        rows = [r for r in range(start, ws.max_row + 1) if ws.cell(r, c1).value not in (None, "")]
        if not rows:
            continue
        a = [ws.cell(r, c1).value for r in rows]
        b = [ws.cell(r, c2).value for r in rows]
        mism = [(r, x, y) for r, x, y in zip(rows, a, b) if isinstance(y, str) and not y.startswith("=") and x != y]
        if mism:
            r0, x0, y0 = mism[0]
            out.append(_f("error", "P-table labels", ws.title,
                          f"{len(mism)} of {len(rows)} rows have a different WTG label in the P50/P75/P90 table than in "
                          f"the AEP table (first at row {r0}: {x0} vs {y0}). The P-values are computed from the AEP row, "
                          "so they are reported under the wrong turbine name."))
        if len(set(a)) != len(a):
            out.append(_f("error", "duplicate label", ws.title, f"{len(a) - len(set(a))} duplicate WTG labels"))
        if export is not None:
            out += _against_export(ws, hdr, rows, a, export)
        # formulas: hard-coded capacity basis and inconsistent ranges
        consts, ranges = set(), []
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
            for cell in row:
                v = cell.value
                if isinstance(v, str) and v.startswith("="):
                    for m in re.finditer(r"\(\s*([\d.]+)\s*\*\s*(8760|8766)\s*\)", v):
                        consts.add((float(m.group(1)), int(m.group(2))))
                    if cell.row < start:
                        for m in re.finditer(r"([A-Z]+)(\d+):([A-Z]+)(\d+)", v):
                            ranges.append((cell.coordinate, int(m.group(2)), int(m.group(4))))
        for cap, hrs in sorted(consts):
            msg = f"Formulas divide by ({cap:g}*{hrs}): capacity and hours are typed inside formulas, not referenced."
            sev = "info"
            if pc_max and abs(pc_max - cap) > 0.01:
                msg += f" The Power Curve sheet peaks at {pc_max:g} MW; confirm the PLF basis."
                sev = "warning"
            out.append(_f(sev, "hard-coded capacity", ws.title, msg))
        if ranges:
            ranges = [x for x in ranges if x[1] >= start - 1]          # only ranges over the WTG table
        if ranges:
            ends = pd.Series({c: e for c, s, e in ranges})
            if ends.nunique() > 1 and ends.min() < rows[-1]:
                common = ends.mode().iloc[0]
                odd = ends[ends != common]
                out.append(_f("warning", "formula ranges", ws.title,
                              f"Summary formulas stop at different rows: most end at row {common}, but "
                              + ", ".join(f"{c} ends at {e}" for c, e in odd.items())
                              + f". Data ends at row {rows[-1]}."))
            if ends.max() < rows[-1]:
                out.append(_f("error", "formula ranges", ws.title,
                              f"Summary formulas end at row {ends.max()} but WTG rows go to {rows[-1]}: turbines left out of totals."))
        for r in range(1, start):
            for c in range(1, 20):
                v = ws.cell(r, c).value
                if isinstance(v, str) and v.strip().lower() == "uncertainty":
                    u = ws.cell(r, c + 1).value
                    out.append(_f("info", "uncertainty", ws.title, f"Total uncertainty input: {u}"))
    if not out:
        out.append(_f("info", "workbook", "all", "No appendix table found or no issues found"))
    return pd.DataFrame(out)
