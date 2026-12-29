"""Write the EYA appendix workbook in the usual consultant layout, with live Excel formulas.

One sheet for the whole site and one per phase, each with the header block (B2), losses (B9), overall summary (G10),
P-values (M9), the per-WTG AEP table (B18) and the P50/P75/P90 table (M18), then the power curve with its chart and the
WindPRO export the numbers came from. It prints as the report appendix: AEP pages, then P-table pages.

Deliberate differences from a hand-built sheet:
- the P-table labels are formulas (=B20), so P-values can never sit beside the wrong turbine after a sort or paste;
- capacity basis and hours are cells (column V), not numbers typed inside formulas;
- phase sheets take losses, uncertainty and turbine data from the first sheet, so one edit changes every sheet.
Each formula is stored with its value from cascade.py, so previews and Excel's Protected View show numbers, not blanks.
The tests check that the formulas reproduce those values.
"""
from __future__ import annotations

import io
import re

import pandas as pd
import xlsxwriter

from .cascade import EYAInputs, HOURS, summary

LOSS_LABELS = {"availability": "Availability", "electrical": "Electrical", "turbine_performance": "Turbine Performance",
               "environmental": "Environmental", "curtailment": "Curtailment", "other": "Other"}
OPTIONAL_LOSSES = ("curtailment", "other")        # listed only when they are not zero
FILL = "#DDEBF7"
WIDTHS = {"A": 9, "B": 40.6, "C": 29, "D": 27.5, "E": 29.4, "F": 22.5, "G": 22.6, "H": 22.9, "I": 22.6, "J": 20, "K": 22.6,
          "L": 12.7, "M": 27.2, "N": 26.8, "O": 24.7, "P": 20.4, "Q": 25, "R": 24, "S": 20.5, "T": 9, "U": 46, "V": 18}
LOGO_BOX = (700, 165)                             # pixels free above the summary block
LOGO_SPAN = 800                                   # width of the columns it is centred on


class _Book:
    def __init__(self):
        self.buf = io.BytesIO()
        self.wb = xlsxwriter.Workbook(self.buf, {"in_memory": True})
        self._fmt = {}

    def fmt(self, nf="General", bold=False, fill=False, align="center", box=(1, 1, 1, 1), wrap=False):
        """box = left, top, right, bottom border: 0 none, 1 thin, 2 medium."""
        key = (nf, bold, fill, align, box, wrap)
        if key not in self._fmt:
            p = {"font_name": "Times New Roman", "font_size": 20, "num_format": nf, "bold": bold, "align": align,
                 "valign": "vcenter", "text_wrap": wrap, "left": box[0], "top": box[1], "right": box[2], "bottom": box[3]}
            if fill:
                p["bg_color"] = FILL
            self._fmt[key] = self.wb.add_format(p)
        return self._fmt[key]


def _name(title: str) -> str:
    return re.sub(r"[\\/*?:\[\]]", "-", str(title))[:31]


def _phase_order(p):
    m = re.search(r"\d+", str(p))
    return (int(m.group()) if m else 10 ** 6, str(p))


def _shown_losses(inp: EYAInputs) -> list:
    return [(k, v) for k, v in inp.losses_pct.items() if v or k not in OPTIONAL_LOSSES]


def _logo(logo: bytes | None):
    """(PNG bytes, scale to fit the box, left offset that centres it), or None."""
    if not logo:
        return None
    from PIL import Image
    im = Image.open(io.BytesIO(logo)).convert("RGBA")
    b = io.BytesIO()
    im.save(b, "PNG")                             # no dpi tag, so 1 px is 1/96 inch
    k = min(LOGO_BOX[0] / im.width, LOGO_BOX[1] / im.height)
    return b.getvalue(), k, (LOGO_SPAN - k * im.width) / 2


def _sheet(bk: _Book, title: str, site: str, d: pd.DataFrame, inp: EYAInputs, main: str | None, logo):
    ws = bk.wb.add_worksheet(_name(title))
    f = bk.fmt
    S = summary(d, inp)
    losses = _shown_losses(inp)
    tot = 11 + len(losses)
    hdr = max(18, tot + 3)
    first, last = hdr + 2, hdr + 1 + len(d)
    rng = lambda c: f"{c}{first}:{c}{last}"
    ref = lambda cell: f"='{main}'!{cell}"

    def put(cell, value, fm):
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            ws.write_blank(cell, None, fm)
        elif isinstance(value, str):
            ws.write_string(cell, value, fm)
        else:
            ws.write_number(cell, float(value), fm)

    def calc(cell, formula, value, fm):
        ws.write_formula(cell, formula, fm, "" if value is None or pd.isna(value) else value)

    def given(cell, value, fm):
        """An input: typed on the first sheet, linked on the phase sheets."""
        if main and value is not None:
            calc(cell, ref(cell), value, fm)
        else:
            put(cell, value, fm)

    for c, w in WIDTHS.items():
        ws.set_column(f"{c}:{c}", w)
    ws.set_default_row(26)
    ws.set_row(hdr - 1, 37.5)
    ws.set_row(hdr, 35)

    # header block
    head = [("Site Name", site, None), ("Turbine Model", inp.turbine, None), ("Turbine Hub Height [m]", inp.hub_height, None),
            ("No of Turbines", len(d), f"=COUNTA({rng('B')})"), ("Plant Capacity [MW]", S["capacity_mw"], "=C5*V11"),
            ("Site Air Density [kg/m³]", inp.air_density, None)]
    for i, (k, v, formula) in enumerate(head):
        r, t, b = i + 2, 2 if i == 0 else 1, 2 if i == len(head) - 1 else 1
        ws.write_string(f"B{r}", k, f(bold=True, fill=True, align="left", box=(2, t, 1, b)))
        fm = f("General" if i < 4 else ("0.0##" if i == 4 else "0.000"), fill=True, box=(1, t, 2, b))
        ws.merge_range(f"C{r}:E{r}", "", fm)
        if formula:
            calc(f"C{r}", formula, v, fm)
        elif i == 0:
            put(f"C{r}", v, fm)
        else:
            given(f"C{r}", v, fm)

    if logo:
        for cell in ("G2", "O2"):
            ws.insert_image(cell, "logo.png", {"image_data": io.BytesIO(logo[0]), "x_scale": logo[1], "y_scale": logo[1],
                                               "x_offset": logo[2], "object_position": 1, "description": "Company logo"})

    # losses
    ws.merge_range("B9:C9", "Losses in %", f(bold=True, fill=True, box=(2, 2, 2, 2)))
    ws.write_string("B10", "Wake Effect", f(align="left", box=(2, 1, 1, 1)))
    calc("C10", f"=AVERAGE({rng('G')})", S["mean_wake_pct"], f("0.00", box=(1, 1, 2, 1)))
    for r, (k, v) in enumerate(losses, start=11):
        ws.write_string(f"B{r}", LOSS_LABELS.get(k, k.replace("_", " ").title()), f(align="left", box=(2, 1, 1, 1)))
        given(f"C{r}", v, f("0.00", box=(1, 1, 2, 1)))
    ws.write_string(f"B{tot}", "Total", f(bold=True, align="left", box=(2, 1, 1, 2)))
    calc(f"C{tot}", "=1-K13/K12", S["total_loss_pct"] / 100, f("0.0%", bold=True, box=(1, 1, 2, 2)))

    # overall summary
    ws.merge_range("G10:K10", "Overall Summary", f(bold=True, fill=True, box=(2, 2, 2, 2)))
    ws_mean = S["mean_free_ws"] if S["mean_free_ws"] is not None and pd.notna(S["mean_free_ws"]) else None
    rows = [("Average Mean Free Wind Speed [m/s]", f"=AVERAGE({rng('E')})", ws_mean, "0.000"),
            ("Gross Annual Energy Production [GWh]", f"=SUM({rng('F')})/1000", S["gross_gwh"], "0.00"),
            ("Net Annual Energy Production [GWh]", f"=SUM({rng('I')})/1000", S["net_gwh"], "0.00"),
            ("Plant Load factor [%]", f"=AVERAGE({rng('J')})", S["plf_pct"], "0.00")]
    for r, (k, formula, v, nf) in enumerate(rows, start=11):
        b = 2 if r == 14 else 1
        ws.merge_range(f"G{r}:J{r}", k, f(align="left", box=(2, 1, 1, b)))
        fm = f(nf, box=(1, 1, 2, b))
        if v is None:
            ws.write_string(f"K{r}", "not given", fm)
        else:
            calc(f"K{r}", formula, v, fm)

    # uncertainty and P-values
    ws.write_string("M9", "Uncertainty", f(bold=True, fill=True, box=(2, 2, 2, 2)))
    unc = f("0.0%", bold=True, fill=True, box=(2, 2, 2, 2))
    ws.merge_range("N9:O9", "", unc)
    comps = {k: v for k, v in (inp.uncertainty_components_pct or {}).items() if pd.notna(v)}
    if main:
        calc("N9", ref("N9"), inp.sigma(), unc)
    elif comps:
        calc("N9", f"=SQRT(SUMSQ(V16:V{15 + len(comps)}))/100", inp.sigma(), unc)
    else:
        put("N9", inp.sigma(), unc)
    ws.write_blank("M11", None, f(box=(2, 2, 1, 1)))
    ws.write_string("N11", "AEP [GWh]", f(bold=True, box=(1, 2, 1, 1)))
    ws.write_string("O11", "PLF [%]", f(bold=True, box=(1, 2, 2, 1)))
    for r, x, cn, cq in ((12, 50, "N", "Q"), (13, 75, "O", "R"), (14, 90, "P", "S")):
        b = 2 if x == 90 else 1
        ws.write_string(f"M{r}", f"P{x}", f(bold=True, box=(2, 1, 1, b)))
        calc(f"N{r}", f"=SUM({rng(cn)})", S[f"p{x}_gwh"], f("0.00", box=(1, 1, 1, b)))
        calc(f"O{r}", f"=AVERAGE({rng(cq)})", S[f"p{x}_plf_pct"], f("0.00", box=(1, 1, 2, b)))

    # inputs the formulas need but the printed page does not show
    side = lambda bold=False, nf="General": f(nf, bold=bold, align="left", box=(1, 1, 1, 1))
    ws.merge_range("U10:V10", "Calculation inputs (not printed)", f(bold=True, fill=True, box=(1, 1, 1, 1)))
    ws.write_string("U11", "Capacity basis per WTG [MW]", side())
    given("V11", inp.rated_mw, side())
    ws.write_string("U12", "Hours per year", side())
    given("V12", HOURS, side())
    ws.write_string("U13", "Remaining after other losses", side())
    prod = "*".join(f"(1-C{r}/100)" for r in range(11, tot))
    calc("V13", "=" + (prod or "1"), inp.other_efficiency(), side(nf="0.0000"))
    if comps and not main:
        ws.merge_range("U15:V15", "Uncertainty components [%]", f(bold=True, fill=True, box=(1, 1, 1, 1)))
        for r, (k, v) in enumerate(comps.items(), start=16):
            ws.write_string(f"U{r}", str(k).replace("_", " ").capitalize(), side())
            ws.write_number(f"V{r}", float(v), side(nf="0.0"))

    # table headers
    h = lambda box=(2, 2, 2, 2): f(bold=True, fill=True, wrap=True, box=box)
    zone = d["utm_zone"].iloc[0] if "utm_zone" in d and len(d) else None
    for c, t in {"B": "Site Name", "E": "Mean Free Wind Speed [m/s]", "F": "Gross AEP [MWh]", "G": "Wake loss [%]",
                 "H": "Array Loss [%]", "I": "Net AEP [MWh]", "J": "PLF [%]", "K": "Elevation [m]", "M": "Site Name"}.items():
        ws.merge_range(f"{c}{hdr}:{c}{hdr + 1}", t, h())
    ws.merge_range(f"C{hdr}:D{hdr}", f"Coordinates (UTM-WGS84-{zone})" if zone else "Coordinates [m]", h())
    ws.merge_range(f"N{hdr}:P{hdr}", "Net AEP [GWh]", h())
    ws.merge_range(f"Q{hdr}:S{hdr}", "PLF [%]", h())
    for c, t in {"C": "Easting", "D": "Northing", "N": "P50", "O": "P75", "P": "P90", "Q": "P50", "R": "P75", "S": "P90"}.items():
        ws.write_string(f"{c}{hdr + 1}", t, h())

    # one row per WTG
    for i, w in enumerate(d.to_dict("records")):
        r = first + i
        b = 2 if r == last else 1
        cell = lambda nf="General", l=1, rt=1: f(nf, box=(l, 1, rt, b))
        put(f"B{r}", w["label"], cell(l=2))
        put(f"C{r}", w.get("easting"), cell("0"))
        put(f"D{r}", w.get("northing"), cell("0"))
        put(f"E{r}", w.get("free_ws"), cell("0.00"))
        put(f"F{r}", w["gross_mwh"], cell("0.00"))
        put(f"G{r}", w["wake_pct"], cell("0.00"))
        calc(f"H{r}", f"=100-((1-G{r}/100)*$V$13)*100", w["array_loss_pct"], cell("0.00"))
        calc(f"I{r}", f"=(1-(H{r}/100))*F{r}", w["net_mwh"], cell("0.00"))
        calc(f"J{r}", f"=I{r}*100/($V$11*$V$12)", w["plf_pct"], cell("0.00"))
        put(f"K{r}", w.get("elevation"), cell("0", rt=2))
        calc(f"M{r}", f"=B{r}", w["label"], cell(l=2))
        calc(f"N{r}", f"=I{r}/1000", w["p50_gwh"], cell("0.000"))
        calc(f"O{r}", f"=NORMINV(1-0.75,N{r},($N$9*N{r}))", w["p75_gwh"], cell("0.00"))
        calc(f"P{r}", f"=NORMINV(1-0.9,N{r},($N$9*N{r}))", w["p90_gwh"], cell("0.00"))
        for src, dst, x in (("N", "Q", 50), ("O", "R", 75), ("P", "S", 90)):
            calc(f"{dst}{r}", f"={src}{r}*100000/($V$11*$V$12)", w[f"p{x}_plf_pct"], cell("0.00", rt=2 if x == 90 else 1))

    ws.set_zoom(60)
    ws.set_paper(9)
    ws.set_print_scale(32)
    ws.print_area(f"A1:S{last}")
    ws.repeat_rows(hdr - 1, hdr)
    ws.set_v_pagebreaks([12])                     # AEP table on its own pages, then the P table
    return ws.get_name()


def _power_curve_sheet(bk: _Book, pc: pd.DataFrame, turbine: str):
    ws = bk.wb.add_worksheet("Power Curve")
    f = bk.fmt
    cols = [("ws", "Speed [m/s]", "0.0", 1), ("power_kw", "Power [MW]", "0.000", 1000)]
    if "ct" in pc and pc["ct"].notna().any():
        cols.append(("ct", "Ct", "0.000", 1))
    ws.set_default_row(26)
    ws.set_column(0, len(cols) - 1, 26)
    ws.merge_range(0, 0, 0, len(cols) - 1, f"Power Curve {turbine}".strip(), f(bold=True, box=(2, 2, 2, 2)))
    n = len(pc)
    for j, (k, title, nf, div) in enumerate(cols):
        l, r = (2 if j == 0 else 1), (2 if j == len(cols) - 1 else 1)
        ws.write_string(1, j, title, f(bold=True, box=(l, 2, r, 2)))
        for i, v in enumerate(pc[k]):
            fm = f(nf, box=(l, 1, r, 2 if i == n - 1 else 1))
            if pd.isna(v):
                ws.write_blank(2 + i, j, None, fm)
            else:
                ws.write_number(2 + i, j, float(v) / div, fm)
    ch = bk.wb.add_chart({"type": "line"})
    x = ["Power Curve", 2, 0, 1 + n, 0]
    ch.add_series({"name": ["Power Curve", 1, 1], "categories": x, "values": ["Power Curve", 2, 1, 1 + n, 1],
                   "line": {"color": "#FF0000", "width": 1.75}})
    font = {"name": "Times New Roman", "size": 14}
    if len(cols) == 3:
        ch.add_series({"name": ["Power Curve", 1, 2], "categories": x, "values": ["Power Curve", 2, 2, 1 + n, 2],
                       "y2_axis": True, "line": {"color": "#000000", "width": 1.75}})
        ch.set_y2_axis({"name": "Ct", "name_font": font, "num_font": font, "min": 0, "max": 1, "num_format": "0.0"})
    grid = {"visible": True, "line": {"color": "#D9D9D9", "width": 0.75}}
    ch.set_x_axis({"name": "Wind speed [m/s]", "name_font": font, "num_font": font, "interval_unit": 2, "num_format": "0.0",
                   "position_axis": "on_tick", "major_gridlines": grid})
    ch.set_y_axis({"name": "Power [MW]", "name_font": font, "num_font": font, "min": 0, "num_format": "0.0", "major_gridlines": grid})
    ch.set_legend({"position": "top", "font": font})
    ch.set_size({"width": 1000, "height": 500})
    ws.insert_chart(1, len(cols) + 1, ch)
    ws.set_zoom(70)
    ws.set_paper(9)
    ws.set_landscape()
    ws.fit_to_pages(1, 1)


def _plain_sheet(bk: _Book, title: str, rows, widths=None):
    ws = bk.wb.add_worksheet(_name(title))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if v is None or (not isinstance(v, str) and pd.isna(v)) or v == "":
                continue
            if isinstance(v, str):
                ws.write_string(i, j, v)
            elif isinstance(v, (int, float)) or hasattr(v, "dtype"):
                ws.write_number(i, j, float(v))
            else:
                ws.write_string(i, j, str(v))
    for j, w in (widths or {}).items():
        ws.set_column(j, j, w)
    return ws


def _numeric(v):
    """Text exports hold numbers as text; write them as numbers so they can be used in Excel."""
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", v):
        return float(v)
    return v


def build(d: pd.DataFrame, inp: EYAInputs, qa: pd.DataFrame | None = None, narrative: str = "",
          power_curve: pd.DataFrame | None = None, source: pd.DataFrame | None = None, logo: bytes | None = None) -> bytes:
    """source is the WindPRO export as read by park.read_grid; qa and narrative are internal sheets, left out when not given."""
    bk = _Book()
    img = _logo(logo)
    hh = f"AEP and P Table {inp.hub_height:g}HH"
    main = _sheet(bk, hh, inp.site_name, d, inp, None, img)
    if "phase" in d and d["phase"].nunique() > 1:
        for ph in sorted(d["phase"].unique(), key=_phase_order):
            m = re.fullmatch(r"P(\d+)", str(ph))
            site = f"{inp.site_name}-" + (f"Phase-{m.group(1)}" if m else ("Other" if ph == "All" else str(ph)))
            _sheet(bk, f"{'Other' if ph == 'All' else ph}_{hh}", site, d[d["phase"] == ph], inp, main, img)
    if power_curve is not None:
        _power_curve_sheet(bk, power_curve, inp.turbine)
    if source is not None:
        _plain_sheet(bk, "WindPRO export", [[_numeric(v) for v in row] for row in source.itertuples(index=False)])
    if qa is not None:
        _plain_sheet(bk, "QA checks", [list(qa.columns)] + qa.astype(str).values.tolist(),
                     {i: 90 if c == "detail" else 22 for i, c in enumerate(qa.columns)})
    if narrative:
        ws = bk.wb.add_worksheet("Summary text")
        ws.set_column(0, 0, 120)
        ws.write_string(0, 0, narrative, bk.wb.add_format({"text_wrap": True, "valign": "top"}))
    bk.wb.close()
    return bk.buf.getvalue()
