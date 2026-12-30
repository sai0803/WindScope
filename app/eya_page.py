"""Tool 2: WindPRO PARK results -> losses, uncertainty and P-values -> the EYA report tables in Excel."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from windscope import powercurve
from windscope.eya import park, cascade, excel, qa
from app import charts, uploads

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
                    line=dict(width=[2 if l in flagged else 0 for l in d["label"]], color=charts.CRITICAL)),
        hovertemplate="%{text}<br>wake %{marker.color:.2f} %<extra></extra>"))
    fig.update_yaxes(scaleanchor="x", title="northing (m)")
    fig.update_xaxes(title="easting (m)")
    fig.update_layout(hovermode="closest")
    return charts.style(fig, "Layout coloured by wake loss (red ring: listed above)", height=520, legend=False)


def _sidebar():
    """Everything the tables need, as (upload, phase pattern, values)."""
    with st.sidebar:
        up = uploads.upload("WindPRO PARK result (.txt, .csv, .xlsx)", "park_file", type=["txt", "csv", "xlsx"],
                            help="PARK 'Result to file', or any table with label, gross and wake (or Result and Efficiency).")
        slot = st.container()
        with st.expander("Phases and layout checks"):
            pattern = st.text_input("Phase number in the labels (regex)", r"_P(\d+)_")
            v = defaults(up)
            v["rotor"] = st.number_input("Rotor diameter (m)", 50.0, 300.0, v["rotor"])
            v["axis"] = st.number_input("Prevailing wind axis (deg)", 0.0, 360.0, 255.0)
            v["along"] = st.number_input("Smallest spacing along the axis (D)", 1.0, 15.0, 7.0)
            v["cross"] = st.number_input("Smallest spacing across the axis (D)", 1.0, 15.0, 5.0)
        with slot:
            v["site"] = st.text_input("Site name", v["site"])
            v["turbine"] = st.text_input("Turbine model", v["turbine"])
            v["rated"] = st.number_input("Capacity basis per WTG (MW)", 0.5, 20.0, v["rated"], 0.1,
                                         help="Starts at the rated power in the export. Change it if the report uses another basis.")
            v["hub"] = st.number_input("Hub height (m)", 50.0, 250.0, v["hub"])
            v["rho"] = st.number_input("Site air density (kg/m3)", 1.0, 1.3, 1.140, 0.001, format="%.3f")
            v["curve"] = uploads.upload("Power curve (optional: wind speed, power, ct)", "eya_curve_file", type=["csv", "txt", "xlsx"])
            v["logo"] = uploads.upload("Company logo (optional)", "eya_logo_file", type=["png", "jpg", "jpeg"])
    return up, pattern, v


def _assumptions():
    """(losses, total uncertainty or None, uncertainty components or None), all in percent."""
    a, b = st.columns(2)
    with a:
        t = st.data_editor(pd.DataFrame({"loss": list(cascade.DEFAULT_LOSSES), "%": list(cascade.DEFAULT_LOSSES.values())}),
                           num_rows="dynamic", width="stretch", key="losses", hide_index=True)
    losses = {str(k): float(x) for k, x in zip(t["loss"], t["%"]) if pd.notna(k) and pd.notna(x)}
    with b:
        if st.radio("Uncertainty", ["One total", "From components"], horizontal=True) == "One total":
            return losses, st.number_input("Total uncertainty (%)", 0.0, 40.0, 10.0, 0.5), None
        u = st.data_editor(pd.DataFrame({"component": ["measurement", "long-term", "vertical extrapolation", "flow model", "power curve",
                                                       "losses", "inter-annual"], "%": [2.5, 3.0, 2.0, 4.0, 3.0, 2.0, 6.0]}),
                           num_rows="dynamic", width="stretch", key="unc", hide_index=True)
    return losses, None, {str(k): float(x) for k, x in zip(u["component"], u["%"]) if pd.notna(k) and pd.notna(x)}


def _curve(v, demo):
    if v["curve"] is not None:
        try:
            return powercurve.curve_table(v["curve"])
        except Exception as e:
            st.error(f"Could not read the power curve. {e}")
    elif demo:
        return powercurve.curve_table(DATA / "power_curves" / "Generic_5.0MW_D170.csv")
    return None


def _download(d, inp, pc, v, up):
    with_export = st.checkbox("Include the WindPRO export as a sheet", True,
                              help="The export can contain folder paths from the computer that ran WindPRO.")
    if pc is None:
        st.caption("Add a power curve in the sidebar to get the Power Curve sheet with its chart.")
    try:
        book = excel.build(d, inp, power_curve=pc, source=_grid(up) if with_export else None,
                           logo=v["logo"].getvalue() if v["logo"] else None)
    except OSError:                       # Pillow: not a picture
        st.error("Could not read the logo. Use a PNG or JPG picture.")
        return
    st.download_button("Download the EYA Excel", book, type="primary",
                       file_name=f"{re.sub(r'[^A-Za-z0-9_-]+', '_', v['site']) or 'EYA'}_EYA.xlsx",
                       help="One sheet for the whole site, one per phase, the power curve and the export. Losses, uncertainty (N9) and "
                            "the capacity basis (V11) on the first sheet drive every sheet. It prints on A4.")


def render():
    up, pattern, v = _sidebar()
    try:
        if re.compile(pattern).groups != 1:
            raise ValueError("The phase pattern needs exactly one pair of brackets around the phase number, as in _P(\\d+)_")
        d0 = _read(up, pattern)
    except Exception as e:
        st.error(f"Could not read the results file: {e}")
        return
    if up is None:
        st.caption("Showing a made-up 48-WTG result. Upload your own in the sidebar.")
    if v["assumed"]:
        st.warning(assumed_text(v))
    losses, unc, comps = _assumptions()
    inp = cascade.EYAInputs(site_name=v["site"], turbine=v["turbine"], rated_mw=v["rated"], hub_height=v["hub"], air_density=v["rho"],
                            losses_pct=losses, uncertainty_pct=unc, uncertainty_components_pct=comps)
    d = cascade.per_wtg(d0, inp)
    phases = cascade.by_phase(d, inp)
    S = phases["All"]
    pc = _curve(v, demo=up is None)
    findings = qa.check_layout(d, rotor_d=v["rotor"], wind_axis_deg=v["axis"], along_d=v["along"], cross_d=v["cross"], hub_height=v["hub"],
                               rated_mw=v["rated"], power_curve_max_mw=None if pc is None else pc["power_kw"].max() / 1000)
    n_find = int((findings["severity"] != "info").sum())

    k = st.columns(3)
    k[0].metric("WTGs", f"{S['n_wtg']}")
    k[1].metric("Capacity (MW)", f"{S['capacity_mw']:,.1f}")
    k[2].metric("Gross (GWh/yr)", f"{S['gross_gwh']:,.1f}")
    k = st.columns(3)
    k[0].metric("Net P50 (GWh/yr)", f"{S['net_gwh']:,.1f}")
    k[1].metric("P90 (GWh/yr)", f"{S['p90_gwh']:,.1f}")
    k[2].metric("PLF P50 (%)", f"{S['plf_pct']:.2f}")
    if n_find:
        st.warning(f"{n_find} point{'' if n_find == 1 else 's'} to look at before this goes out. See the Checks tab.")
    _download(d, inp, pc, v, up)

    t = st.tabs(["By phase", "Per WTG", "Checks"])
    with t[0]:
        ph = pd.DataFrame(phases).T[["n_wtg", "capacity_mw", "mean_free_ws", "mean_wake_pct", "total_loss_pct",
                                     "gross_gwh", "net_gwh", "plf_pct", "p75_gwh", "p90_gwh", "p75_plf_pct", "p90_plf_pct"]]
        st.dataframe(ph.astype(float).round(2), width="stretch")
    with t[1]:
        show = ["label", "phase", "easting", "northing", "free_ws", "gross_mwh", "wake_pct", "array_loss_pct", "net_mwh",
                "plf_pct", "p50_gwh", "p75_gwh", "p90_gwh", "elevation"]
        st.dataframe(d[[c for c in show if c in d]].round(3), width="stretch", height=420, hide_index=True)
    with t[2]:
        st.dataframe(findings, width="stretch", hide_index=True)
        if park.has_coordinates(d):
            st.plotly_chart(_layout_map(d, findings[findings["severity"] != "info"]), width="stretch")
        else:
            st.info("The file has no complete set of coordinates, so there is no map and turbine spacing is not checked.")
