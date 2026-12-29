"""Write the EYA appendix workbook with live Excel formulas.

Layout follows the common appendix sheet: header block, losses block, overall
summary, uncertainty / P-table summary, then one row per WTG with gross, wake,
array loss, net, PLF and P50/P75/P90. Two deliberate improvements over a
hand-built sheet:
- the P-table label column is a formula (=B20), so P-values can never be
  attached to the wrong turbine after rows are sorted or pasted;
- capacity basis and hours are cells, not numbers typed inside formulas.
Values are also computed in Python (cascade.py) and the tests check that the
formulas reproduce them.
"""
from __future__ import annotations

import io
import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from .cascade import EYAInputs, HOURS

BOLD = Font(bold=True)
LOSS_LABELS = {"availability": "Availability", "electrical": "Electrical", "turbine_performance": "Turbine Performance",
               "environmental": "Environmental", "curtailment": "Curtailment", "other": "Other"}


def _sheet(wb: Workbook, title: str, d: pd.DataFrame, inp: EYAInputs):
    ws = wb.create_sheet(re.sub(r"[\\/*?:\[\]]", "-", str(title))[:31])
    losses = [(k, v) for k, v in inp.losses_pct.items()]
    n = len(d)
    first = max(20, 13 + len(losses) + 4)
    hdr = first - 2
    last = first + n - 1
    rng = lambda col: f"{col}{first}:{col}{last}"

    head = [("Site Name", inp.site_name), ("Turbine Model", inp.turbine), ("Turbine Hub Height [m]", inp.hub_height),
            ("No of Turbines", f"=COUNTA({rng('B')})"), ("Plant Capacity [MW]", "=C5*C8"),
            ("Site Air Density [kg/m³]", inp.air_density), ("Capacity basis per WTG [MW]", inp.rated_mw)]
    for i, (k, v) in enumerate(head, start=2):
        ws[f"B{i}"], ws[f"C{i}"] = k, v
    ws["E8"], ws["F8"] = "Hours per year", HOURS

    ws["B10"] = "Losses in %"
    ws["B10"].font = BOLD
    ws["B11"], ws["C11"] = "Wake Effect", f"=AVERAGE({rng('G')})"
    r = 12
    for k, v in losses:
        ws[f"B{r}"], ws[f"C{r}"], ws[f"D{r}"] = LOSS_LABELS.get(k, k.replace("_", " ").title()), v, f"=1-C{r}/100"
        r += 1
    tot = r
    ws[f"B{tot}"] = "Total"
    ws[f"C{tot}"] = "=1-K14/K13"
    ws[f"D{tot}"] = f"=PRODUCT(D12:D{tot - 1})" if losses else 1
    ws[f"C{tot}"].number_format = "0.0%"

    ws["G11"] = "Overall Summary"
    ws["G11"].font = BOLD
    summ = [("Average Mean Free Wind Speed [m/s]", f"=AVERAGE({rng('E')})"),
            ("Gross Annual Energy Production [GWh]", f"=SUM({rng('F')})/1000"),
            ("Net Annual Energy Production [GWh]", f"=SUM({rng('I')})/1000"),
            ("Plant Load factor [%]", f"=AVERAGE({rng('J')})")]
    for i, (k, v) in enumerate(summ, start=12):
        ws[f"G{i}"], ws[f"K{i}"] = k, v

    ws["M10"], ws["N10"] = "Uncertainty", inp.sigma()
    ws["N10"].number_format = "0.0%"
    ws["N12"], ws["O12"] = "AEP [GWh]", "PLF[%]"
    for i, (lab, cn, cq) in enumerate([("P50", "N", "Q"), ("P75", "O", "R"), ("P90", "P", "S")], start=13):
        ws[f"M{i}"], ws[f"N{i}"], ws[f"O{i}"] = lab, f"=SUM({rng(cn)})", f"=AVERAGE({rng(cq)})"

    cols = {"B": "Site Name", "C": "Easting", "D": "Northing", "E": "Mean Free Wind Speed [m/s]", "F": "Gross AEP [MWh]",
            "G": "Wake loss [%]", "H": "Array Loss [%]", "I": "Net AEP [MWh]", "J": "PLF [%]", "K": "Elevation [m]",
            "M": "Site Name", "N": "Net AEP [GWh] P50", "O": "P75", "P": "P90", "Q": "PLF [%] P50", "R": "P75", "S": "P90"}
    for c, t in cols.items():
        ws[f"{c}{hdr}"] = t
        ws[f"{c}{hdr}"].font = BOLD
        ws[f"{c}{hdr}"].alignment = Alignment(wrap_text=True)
    D = f"$D${tot}"
    for i, (_, w) in enumerate(d.iterrows()):
        row = first + i
        vals = {"B": w["label"], "C": w.get("easting"), "D": w.get("northing"), "E": w.get("free_ws"),
                "F": w["gross_mwh"], "G": w["wake_pct"], "K": w.get("elevation")}
        for c, v in vals.items():
            ws[f"{c}{row}"] = None if pd.isna(v) else v
        ws[f"H{row}"] = f"=100-((1-G{row}/100)*{D})*100"
        ws[f"I{row}"] = f"=(1-(H{row}/100))*F{row}"
        ws[f"J{row}"] = f"=I{row}*100/($C$8*$F$8)"
        ws[f"M{row}"] = f"=B{row}"
        ws[f"N{row}"] = f"=I{row}/1000"
        ws[f"O{row}"] = f"=NORMINV(1-0.75,N{row},($N$10*N{row}))"
        ws[f"P{row}"] = f"=NORMINV(1-0.9,N{row},($N$10*N{row}))"
        for src, dst in (("N", "Q"), ("O", "R"), ("P", "S")):
            ws[f"{dst}{row}"] = f"={src}{row}*100000/($C$8*$F$8)"
        for c, fmt in (("F", "0.0"), ("G", "0.00"), ("H", "0.00"), ("I", "0.0"), ("J", "0.00"), ("N", "0.000"),
                       ("O", "0.00"), ("P", "0.00"), ("Q", "0.00"), ("R", "0.00"), ("S", "0.00")):
            ws[f"{c}{row}"].number_format = fmt
    for c in "BCDEFGHIJKMNOPQRS":
        ws.column_dimensions[c].width = 14 if c not in "BGM" else 18
    ws.freeze_panes = f"C{first}"
    return ws, {"first": first, "last": last, "total_row": tot}


def build(d: pd.DataFrame, inp: EYAInputs, qa: pd.DataFrame | None = None, narrative: str = "",
          power_curve: pd.DataFrame | None = None) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    _sheet(wb, f"AEP and P Table {inp.hub_height:g}HH", d, inp)
    if "phase" in d and d["phase"].nunique() > 1:
        for ph, g in d.groupby("phase", sort=True):
            _sheet(wb, f"{ph}_AEP and P Table {inp.hub_height:g}HH", g, inp)
    if power_curve is not None:
        ws = wb.create_sheet("Power Curve")
        ws["A1"] = f"Power Curve {inp.turbine}"
        ws.append(list(power_curve.columns))
        for row in power_curve.itertuples(index=False):
            ws.append(list(row))
    if qa is not None:
        ws = wb.create_sheet("QA checks")
        ws.append(list(qa.columns))
        for row in qa.astype(str).itertuples(index=False):
            ws.append(list(row))
        for i, c in enumerate(qa.columns, start=1):
            ws.column_dimensions[get_column_letter(i)].width = 18 if c != "detail" else 90
    if narrative:
        ws = wb.create_sheet("Summary text")
        ws["A1"] = narrative
        ws["A1"].alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions["A"].width = 120
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
