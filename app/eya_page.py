"""Workflow 2: WindPRO per-WTG results -> losses, uncertainty, P-values, QA, Excel appendix, draft text."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from windscope import powercurve
from windscope.eya import park, cascade, excel, qa
from windscope.ai import narrative
from app import charts, uploads
from app.llm_config import HELP, caption, get_llm

DATA = Path(__file__).resolve().parents[1] / "data"


@st.cache_data
def _read(upload, pattern):
    return park.read(upload if upload is not None else DATA / "sample_park_result.txt", pattern)


@st.cache_data
def _grid(upload):
    return park.read_grid(upload if upload is not None else DATA / "sample_park_result.txt")


def defaults(up) -> dict:
    """Turbine details for the sidebar: from the export when it has them, so a real layout does not start on demo values."""
    v = {"site": "Demo site", "turbine": "Generic 5.0 MW", "rated": 5.0, "rotor": 170.0, "hub": 140.0}
    if up is None:
        return {**v, "assumed": []}
    v["assumed"] = ["capacity", "rotor diameter", "hub height"]
    v["site"], v["turbine"] = Path(up.name).stem, ""
    try:
        d = _read(up, r"_P(\d+)_")
    except Exception:
        return v                          # the page reports the reading error itself
    if "turbine" in d and d["turbine"].notna().any():
        v["turbine"] = str(d["turbine"].mode().iloc[0])
    for key, col, scale, lo, hi in (("rated", "rated_kw", 1000, 0.5, 20), ("rotor", "rotor_d", 1, 50, 300), ("hub", "hub_height", 1, 50, 250)):
        x = d[col].median() / scale if col in d else None
        if x is not None and lo <= x <= hi:
            v[key] = float(x)
            v["assumed"].remove({"rated": "capacity", "rotor": "rotor diameter", "hub": "hub height"}[key])
    return v


def assumed_text(v) -> str:
    return (f"The file does not state {', '.join(v['assumed'])}. The sidebar shows placeholders, so set the real values: "
            "the load factor depends on them.")


def _layout_map(d: pd.DataFrame, findings: pd.DataFrame) -> go.Figure:
    x, y = qa.local_xy(d)
    flagged = set()
    for it in findings["item"]:
        flagged |= set(str(it).split(" / "))
    fig = go.Figure(go.Scattergl(
        x=x, y=y, mode="markers", text=d["label"],
        marker=dict(size=9, color=d["wake_pct"], colorscale=[[0, "#cce3fd"], [1, "#1757ac"]],
                    colorbar=dict(title="wake %"),
                    line=dict(width=[2 if l in flagged else 0 for l in d["label"]], color=charts.STATUS["critical"])),
        hovertemplate="%{text}<br>wake %{marker.color:.2f} %<extra></extra>"))
    fig.update_yaxes(scaleanchor="x", title="northing (m)")
    fig.update_xaxes(title="easting (m)")
    fig.update_layout(hovermode="closest")
    return charts.style(fig, "Layout coloured by wake loss (red ring: QA finding)", height=520, legend=False)


def render():
    with st.sidebar:
        st.subheader("WindPRO results to EYA")
        up = uploads.upload("PARK result export (.txt/.csv/.xlsx)", "park_file", type=["txt", "csv", "xlsx"],
                              help="WindPRO PARK 'Result to file', or any table with label, gross and wake (or Result and Efficiency).")
        pattern = st.text_input("Phase pattern in labels (regex)", r"_P(\d+)_")
        v = defaults(up)
        site = st.text_input("Site name", v["site"])
        turbine = st.text_input("Turbine model", v["turbine"])
        rated = st.number_input("Capacity basis per WTG (MW)", 0.5, 20.0, v["rated"], 0.1,
                                help="Starts at the rated power in the export. Change it if the report uses another basis.")
        rotor = st.number_input("Rotor diameter (m)", 50.0, 300.0, v["rotor"])
        hub = st.number_input("Hub height (m)", 50.0, 250.0, v["hub"])
        rho = st.number_input("Site air density (kg/m3)", 1.0, 1.3, 1.140, 0.001, format="%.3f")
        pc_up = uploads.upload("Power curve (optional: wind speed, power, ct)", "eya_curve_file", type=["csv", "txt", "xlsx"])
        logo = uploads.upload("Company logo for the Excel (optional)", "eya_logo_file", type=["png", "jpg", "jpeg"])
    try:
        re.compile(pattern)
        if re.compile(pattern).groups != 1:
            raise ValueError("The phase pattern needs exactly one pair of brackets around the phase number, as in _P(\\d+)_")
        d0 = _read(up, pattern)
    except Exception as e:
        st.error(f"Could not read the results file: {e}")
        return
    if v["assumed"]:
        st.warning(assumed_text(v))
    fid = uploads.file_id(up)             # a draft belongs to one file
    if up is None:
        st.caption("Showing a synthetic 48-WTG PARK export. Upload your own in the sidebar.")

    c = st.columns([1, 1, 1])
    with c[0]:
        st.write("Losses (%)")
        loss_df = st.data_editor(pd.DataFrame({"loss": list(cascade.DEFAULT_LOSSES), "pct": list(cascade.DEFAULT_LOSSES.values())}),
                                 num_rows="dynamic", width="stretch", key="losses")
    with c[1]:
        mode = st.radio("Uncertainty", ["Single total", "Components (RSS)"])
        if mode == "Single total":
            unc, comps = st.number_input("Total uncertainty (%)", 0.0, 40.0, 10.0, 0.5), None
        else:
            comp_df = st.data_editor(pd.DataFrame({"component": ["measurement", "long-term", "vertical extrapolation",
                                                                 "flow model", "power curve", "losses", "inter-annual"],
                                                   "pct": [2.5, 3.0, 2.0, 4.0, 3.0, 2.0, 6.0]}),
                                     num_rows="dynamic", width="stretch", key="unc")
            unc, comps = None, dict(zip(comp_df["component"], comp_df["pct"]))
    with c[2]:
        axis = st.number_input("Prevailing wind axis (deg)", 0.0, 360.0, 255.0)
        along = st.number_input("Spacing along axis (D)", 1.0, 15.0, 7.0)
        cross = st.number_input("Spacing across axis (D)", 1.0, 15.0, 5.0)

    losses = {str(k): float(v) for k, v in zip(loss_df["loss"], loss_df["pct"]) if pd.notna(k) and pd.notna(v)}
    inp = cascade.EYAInputs(site_name=site, turbine=turbine, rated_mw=rated, hub_height=hub, air_density=rho,
                            losses_pct=losses, uncertainty_pct=unc, uncertainty_components_pct=comps)
    d = cascade.per_wtg(d0, inp)
    phases = cascade.by_phase(d, inp)
    S = phases["All"]
    pc = None
    pc_max = None
    if pc_up is not None:
        try:
            pc = powercurve.curve_table(pc_up)
            pc_max = pc["power_kw"].max() / 1000
        except Exception as e:
            st.error(f"Could not read the power curve. {e}")
    elif up is None:
        pc = powercurve.curve_table(DATA / "power_curves" / "Generic_5.0MW_D170.csv")
    findings = qa.check_layout(d, rotor_d=rotor, wind_axis_deg=axis, along_d=along, cross_d=cross, hub_height=hub,
                               rated_mw=rated, power_curve_max_mw=pc_max)

    k = st.columns(3)
    k[0].metric("WTGs", f"{S['n_wtg']}")
    k[1].metric("Capacity (MW)", f"{S['capacity_mw']:,.1f}")
    k[2].metric("Gross (GWh/yr)", f"{S['gross_gwh']:,.1f}")
    k = st.columns(3)
    k[0].metric("Net P50 (GWh/yr)", f"{S['net_gwh']:,.1f}")
    k[1].metric("P90 (GWh/yr)", f"{S['p90_gwh']:,.1f}")
    k[2].metric("PLF P50 (%)", f"{S['plf_pct']:.2f}")

    t = st.tabs(["Summary", "Per WTG", "QA checks", "Draft text", "Download"])
    with t[0]:
        ph = pd.DataFrame(phases).T[["n_wtg", "capacity_mw", "mean_free_ws", "mean_wake_pct", "total_loss_pct",
                                     "gross_gwh", "net_gwh", "plf_pct", "p75_gwh", "p90_gwh", "p75_plf_pct", "p90_plf_pct"]]
        st.dataframe(ph.astype(float).round(2), width="stretch")
        wf = [("Gross", S["gross_gwh"] * 1e3), ("wake", -S["gross_gwh"] * 1e3 * S["mean_wake_pct"] / 100)]
        e = S["gross_gwh"] * 1e3 * (1 - S["mean_wake_pct"] / 100)
        for name, v in losses.items():
            wf.append((name, -e * v / 100))
            e *= 1 - v / 100
        wf.append(("Net", S["net_gwh"] * 1e3))
        a, b = st.columns(2)
        a.plotly_chart(charts.waterfall(wf, "Gross to net (wake shown at park average)"), width="stretch")
        b.plotly_chart(charts.exceedance({"P50": S["p50_gwh"] * 1e3, "P75": S["p75_gwh"] * 1e3, "P90": S["p90_gwh"] * 1e3,
                                          "sigma_%": S["uncertainty_pct"]}, "Exceedance"), width="stretch")
    with t[1]:
        show = ["label", "phase", "easting", "northing", "free_ws", "gross_mwh", "wake_pct", "array_loss_pct", "net_mwh",
                "plf_pct", "p50_gwh", "p75_gwh", "p90_gwh", "elevation"]
        st.dataframe(d[[c for c in show if c in d]].round(3), width="stretch", height=420)
    with t[2]:
        if park.has_coordinates(d):
            st.plotly_chart(_layout_map(d, findings[findings["severity"] != "info"]), width="stretch")
        else:
            st.info("The file has no complete set of coordinates, so there is no map and turbine spacing is not checked.")
        st.dataframe(findings, width="stretch")
    with t[3]:
        facts = narrative.round_facts({"overall": S, "phases": {k: v for k, v in phases.items() if k != "All"},
                                       "losses_pct": losses, "qa_findings": findings[findings["severity"] != "info"][["check", "item"]].to_dict("records")[:15]})
        with st.expander("Facts given to the model"):
            st.json(facts)
        llm_cfg = get_llm()
        if not llm_cfg:
            st.info(HELP)
        elif st.button("Draft report sections"):
            caption(llm_cfg)
            with st.spinner("Writing"):
                try:
                    st.session_state[f"eya_text_{fid}"] = narrative.generate({}, client=llm_cfg[0], model=llm_cfg[2],
                                                                   prompt=narrative.EYA_PROMPT, facts=facts)
                except Exception as e:
                    st.error(f"Draft error: {e}")
        n = st.session_state.get(f"eya_text_{fid}")
        if n:
            if n.unverified_numbers:
                st.warning(f"Unverified numbers after {n.attempts} attempts: {', '.join(n.unverified_numbers)}")
            else:
                st.success(f"All numbers verified against the results (attempt {n.attempts}).")
            st.markdown(n.text)
    with t[4]:
        n = st.session_state.get(f"eya_text_{fid}")
        with_export = st.checkbox("Include the WindPRO export as a sheet", True,
                                  help="The export can contain folder paths from the computer that ran WindPRO.")
        internal = st.checkbox("Include internal sheets (QA checks and draft text)", False,
                               help="For your own review. Leave off for the copy that goes to the client.")
        if pc is None:
            st.info("Add a power curve in the sidebar to get the Power Curve sheet with its chart.")
        try:
            book = excel.build(d, inp, qa=findings if internal else None, narrative=n.text if n and internal else "",
                               power_curve=pc, source=_grid(up) if with_export else None, logo=logo.getvalue() if logo else None)
        except OSError:                   # Pillow: not a picture
            st.error("Could not read the logo. Use a PNG or JPG picture.")
            return
        st.download_button("EYA report tables (.xlsx)", book, file_name=f"{re.sub(r'[^A-Za-z0-9_-]+', '_', site) or 'EYA'}_EYA.xlsx")
        st.caption("The first sheet covers the whole site, then one sheet per phase, the power curve and the WindPRO export. "
                   "Change losses, uncertainty (N9) or the capacity basis (V11) on the first sheet and every sheet follows. "
                   "To get the report pages, print or save the first sheet as PDF: the AEP table and the P table come out on A4.")
