"""V1 page: resource and yield analysis from a clean mast CSV (synthetic demo or your own)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from windscope import io, qc, resource, weibull, aep, scenarios, pipeline, powercurve as pcm
from windscope.ingest import reference
from app import charts, ai_tab, uploads

DATA = Path(__file__).resolve().parents[1] / "data"

# ---------- cached loaders ----------
@st.cache_data
def load_mast(file) -> pd.DataFrame:
    return io.load_csv(file)


@st.cache_data(show_spinner="Combining the booms", max_entries=2)
def from_mast_page(_export, key: str):
    return pipeline.mast_frame(_export)


@st.cache_data
def prepare(raw: pd.DataFrame, qc_kwargs: dict) -> dict:
    return pipeline.prepare(raw, qc.QCConfig(**qc_kwargs))


@st.cache_data
def oedb_types() -> list[str]:
    from windpowerlib import get_turbine_types
    t = get_turbine_types(print_out=False, filter_=True)
    return sorted(t["turbine_type"].unique().tolist())


def get_curve(choice: str, upload, diameter: float) -> pcm.PowerCurve:
    if choice == "Upload my own":
        if upload is None:
            raise ValueError("upload the power curve file in the sidebar, or pick a curve from the list")
        return pcm.load_curve(upload, name=Path(upload.name).stem, rotor_diameter=diameter)
    if choice.startswith("windpowerlib: "):
        return pcm.from_windpowerlib(choice.removeprefix("windpowerlib: "))
    d = {"Generic_3.3MW_D140": 140, "Generic_5.0MW_D170": 170}[choice]
    return pcm.load_curve(DATA / "power_curves" / f"{choice}.csv", rotor_diameter=d)




def render():
    # ---------- sidebar ----------
    with st.sidebar:
        st.subheader("Resource and yield analysis")

        st.subheader("Data")
        ready = uploads.loaded_mast()
        use_ready = bool(ready) and st.checkbox(f"Use {ready[0].site['name']} from the Mast data page", True,
                                                help="Includes the corrections you made in its Sensors table.")
        mast_file = None
        if not use_ready:
            mast_file = uploads.upload("Mast data file", "mast_files", type=uploads.MAST_TYPES, accept_multiple_files=True,
                                       help=uploads.MAST_HELP)
        own = bool(use_ready or mast_file)
        ref_file = uploads.upload("Long-term reference (hourly, in UTC)", "ref_file", type=["csv", "txt", "xlsx"],
                                  help="Reanalysis node, e.g. ERA5. Wind speed and direction with the height in the name, such as WS_100, WD_100.")
        use_lt = st.checkbox("Long-term correct (variance ratio MCP)", value=True)
        gap_fill = st.checkbox("ML gap filling of top anemometer", value=False,
                               help="Gradient boosting from lower sensors, direction, hour and reference. See the AI tab for its evaluation.")

        st.subheader("Turbine")
        local = ["Generic_3.3MW_D140", "Generic_5.0MW_D170"]
        try:
            lib = ["windpowerlib: " + t for t in oedb_types()]
        except Exception:
            lib = []
        choice = st.selectbox("Power curve", local + ["Upload my own"] + lib)
        pc_upload, diam = None, 140.0
        if choice == "Upload my own":
            pc_upload = st.file_uploader("Power curve (wind speed, power)", type=["csv", "txt", "xlsx"])
            diam = st.number_input("Rotor diameter (m)", 50.0, 250.0, 140.0)
        hub = st.number_input("Hub height (m)", 60.0, 200.0, 140.0, step=5.0)
        n_wtg = st.number_input("Number of turbines", 1, 500, 10)
        dens = st.selectbox("Density correction", ["iec", "windpro", "none"],
                            help="IEC 61400-12-1 (1/3 exponent) or WindPRO variable exponent")

        with st.expander("Losses (%)"):
            L = {k: st.number_input(k.replace("_", " "), 0.0, 50.0, v * 100, 0.5) / 100 for k, v in aep.Losses().as_dict().items()}
        with st.expander("Uncertainty (% of energy)"):
            u0 = aep.Uncertainty()
            U = {k: st.number_input(k.replace("_", " "), 0.0, 30.0, float(getattr(u0, k)), 0.5)
                 for k in ["measurement", "long_term", "vertical_extrapolation", "horizontal_extrapolation",
                           "power_curve", "losses", "interannual_variability"]}
            years = st.number_input("Lifetime horizon (years)", 1, 30, 10)
        with st.expander("QC thresholds"):
            q0 = qc.QCConfig()
            qk = {"flatline_n": st.number_input("flatline records", 2, 50, q0.flatline_n),
                  "spike_sigma": st.number_input("spike threshold (robust sigma)", 3.0, 20.0, q0.spike_sigma),
                  "max_shear_jump": st.number_input("vertical consistency (m/s)", 1.0, 15.0, q0.max_shear_jump)}

    try:
        notes, site = [], {}
        if use_ready:
            raw, notes = from_mast_page(ready[0], ready[1])
            site = ready[0].site
        elif mast_file:
            raw, notes, site = uploads.mast_frame(mast_file)
        else:
            raw = load_mast(DATA / "sample_mast.csv")
        # the demo reference belongs to the demo mast: never correct a real mast with it
        ref = uploads.reference_frame(ref_file) if use_lt and (ref_file is not None or not own) else None
        if ref is not None and not io.channels(ref, "WD"):
            raise ValueError("the reference has no wind direction column, which the long-term correction needs")
        if ref is not None and own:       # the mast stays in local time, so that day and night shear stay where they belong
            tz = site.get("time_zone") or "UTC+5:30"
            ref = ref.set_axis(ref.index + (ref.index[:1] - reference.to_utc(ref.index[:1], tz))[0], axis=0)
            notes = notes + [f"Long-term reference: {ref_file.name}, moved from UTC to the mast's time zone ({tz})."]
        curve = get_curve(choice, pc_upload, diam)
    except Exception as e:  # show the reason, not a stack trace
        st.error(f"Could not load the input: {e}")
        return

    prep = prepare(raw, qk)
    ref_ws = max(io.channels(ref, "WS").items())[1] if ref is not None else "WS_100"
    ref_wd = max(io.channels(ref, "WD").items())[1] if ref is not None else "WD_100"
    cfg = pipeline.AssessmentConfig(curve=curve, hub_height=hub, n_turbines=int(n_wtg), losses=aep.Losses(**L),
                                    uncertainty=aep.Uncertainty(**U), density_method=dens, use_longterm=use_lt,
                                    ref_ws=ref_ws, ref_wd=ref_wd, lifetime_years=int(years), gap_fill=gap_fill, site_elevation=site.get("elevation") or 0.0)
    try:
        res = pipeline.run(raw, cfg, ref, prepared=prep)
    except Exception as e:
        st.error(f"Could not run the assessment: {e}")
        return
    S = res["summary"]
    st.session_state["result"] = res
    st.session_state["config"] = cfg

    for n in notes:
        st.info(n)
    if own and use_lt and ref is None:
        st.info("Not long-term corrected: no reference is loaded. Upload an ERA5 or MERRA-2 series in the sidebar to correct for a windy or calm year.")
    if S.get("season_note"):
        st.warning(S["season_note"])
    if not own:
        st.caption("Showing synthetic sample data (South-India-like site). Upload a mast CSV in the sidebar to use your own.")

    tabs = st.tabs(["Overview", "Data & QC", "Wind resource", "Weibull & shear", "Energy yield", "Scenarios", "AI analytics"])

    # ---------- overview ----------
    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Hub wind speed (m/s)", f"{(S['mean_ws_hub_longterm'] or S['mean_ws_hub_measured']):.2f}",
                    help="Long-term corrected if enabled")
        c[1].metric("Net AEP P50 (GWh/yr)", f"{S['net_aep_mwh'] / 1e3:,.1f}")
        c[2].metric("P90 1-yr (GWh/yr)", f"{S['p90_1y_mwh'] / 1e3:,.1f}")
        c[3].metric("Net CF (%)", f"{S['net_cf_%']:.1f}")
        c[4].metric("Recovery top (%)", f"{S['recovery_top_%']:.1f}")
        st.markdown(
            f"{S['n_turbines']} x {S['turbine']} ({S['capacity_mw']:.1f} MW) at {S['hub_height_m']:g} m. "
            f"Measurement {S['period_start']} to {S['period_end']}, top anemometer {S['top_height_m']:g} m. "
            f"Shear alpha {S['shear_alpha']:.3f}, Weibull k {S['weibull_k']:.2f} / A {S['weibull_A']:.2f} m/s at hub, "
            f"air density {S['air_density']:.3f} kg/m3. "
            + (f"Long-term factor {S['lt_factor']:.3f} (R2 {S['lt_r2']:.2f}). " if S["lt_factor"] else "Not long-term corrected. ")
        )
        a, b = st.columns(2)
        a.plotly_chart(charts.waterfall(res["net"]["waterfall"], "Gross to net energy"), width="stretch")
        b.plotly_chart(charts.exceedance(res["p_1y"], "Exceedance (1-year)"), width="stretch")
        st.dataframe(pd.Series({k: (round(v, 3) if isinstance(v, float) else v) for k, v in S.items()}, name="value").astype(str).to_frame(), width="stretch")

    # ---------- data & qc ----------
    with tabs[1]:
        rec = qc.recovery(prep["raw"], prep["clean"])
        a, b = st.columns([1, 1])
        a.subheader("Recovery by channel")
        a.dataframe(rec, width="stretch")
        b.subheader("Flagged records by check")
        b.dataframe(qc.flag_summary(prep["flags"]), width="stretch")
        ch = st.selectbox("Channel", list(prep["raw"].columns))
        st.plotly_chart(charts.qc_overview(prep["raw"][ch], prep["clean"][ch], f"{ch}: raw vs removed by QC"),
                        width="stretch")
        st.caption("Vertical consistency compares adjacent anemometers only where both passed their own checks, "
                   "so a stuck sensor does not get its healthy neighbour removed as well.")

    # ---------- wind resource ----------
    with tabs[2]:
        clean = prep["clean"]
        ws = res["ws_channels"]
        top = clean[ws[res["h_top"]]]
        st.plotly_chart(charts.timeseries(clean, list(ws.values()), "Daily mean wind speed", "m/s"), width="stretch")
        a, b = st.columns(2)
        mm = top.groupby(top.index.month).mean()
        a.plotly_chart(charts.monthly_bar(mm, f"Monthly mean at {res['h_top']:g} m", "m/s"), width="stretch")
        b.plotly_chart(charts.heatmap(resource.month_hour_matrix(top), "Month x hour mean", "m/s"), width="stretch")
        if res["wd"] is not None:
            a, b = st.columns(2)
            a.plotly_chart(charts.rose(resource.wind_rose(top, res["wd"]), "Wind rose (12 sectors)"), width="stretch")
            b.subheader("Sector statistics")
            b.dataframe(resource.sector_stats(top, res["wd"]).round(2), width="stretch")
        sd_col = ws[res["h_top"]] + "_SD"
        if sd_col in clean:
            ti = resource.ti_by_bin(top, clean[sd_col])
            st.plotly_chart(charts.line_xy(ti.index, ti["rep_ti"], "Representative TI (mean + 1.28 sd)", "wind speed bin (m/s)", "TI"),
                            width="stretch")

    # ---------- weibull & shear ----------
    with tabs[3]:
        v_hub = res["v_hub"]
        fits = {m: weibull.fit(v_hub, m) for m in ["mle", "moments", "wasp"]}
        a, b = st.columns(2)
        a.plotly_chart(charts.weibull_hist(v_hub, fits, f"Hub height ({hub:g} m) distribution, measured period"),
                       width="stretch")
        b.plotly_chart(charts.profile(res["means"], res["alpha"], hub, "Vertical profile"), width="stretch")
        a, b = st.columns(2)
        ah = res["alpha_hour"]
        a.plotly_chart(charts.line_xy(ah.index, ah.values, "Median shear exponent by hour", "hour", "alpha"),
                       width="stretch")
        b.dataframe(pd.DataFrame({m: {"k": k, "A": A, "mean_ws": weibull.mean_speed(k, A),
                                      "power_density_W/m2": weibull.power_density(k, A, S["air_density"])}
                                  for m, (k, A) in fits.items()}).T.round(3), width="stretch")
        b.caption("Hub-height series uses the diurnal shear profile, not one fixed alpha, because night-time shear "
                  "is much higher than daytime shear at most inland Indian sites.")

    # ---------- energy ----------
    with tabs[4]:
        a, b = st.columns(2)
        a.plotly_chart(charts.power_curve(curve, f"Power curve: {curve.name}"), width="stretch")
        b.plotly_chart(charts.monthly_bar(res["monthly_energy"] * cfg.n_turbines / 1e3, "Monthly gross energy (measured period)", "GWh"),
                       width="stretch")
        rows = {"Gross, measured (calendar wtd)": res["gross_measured"]["aep_mwh"],
                "Gross, Weibull integration": res["gross_weibull"]["aep_mwh"],
                "Gross, long-term" if S["lt_factor"] else "Gross used": res["gross"]["aep_mwh"],
                "Net P50": res["net"]["net_mwh"], "P75 (1 yr)": res["p_1y"]["P75"], "P90 (1 yr)": res["p_1y"]["P90"],
                f"P90 ({years} yr)": res["p_ny"]["P90"]}
        st.dataframe(pd.Series(rows, name="MWh/yr").round(0).to_frame(), width="stretch")
        st.caption(f"Energy sensitivity to wind speed: {S['energy_sensitivity']:.2f} % energy per 1 % wind speed. "
                   f"Total uncertainty {S['uncertainty_1y_%']:.1f} % (1 yr).")

    # ---------- scenarios ----------
    with tabs[5]:
        st.write("Same site, different turbine and hub height choices. Each scenario runs the full chain "
                 "(diurnal shear, density, long-term correction, losses), so it is comparable with the overview.")
        opts = local + lib
        picks = st.multiselect("Turbines", opts, default=local)
        hubs = st.multiselect("Hub heights (m)", [100, 110, 120, 130, 140, 150, 160], default=[120, 140, 160])
        if picks and hubs:
            def short(p):
                return p.replace("windpowerlib: ", "").replace("Generic_", "")
            scs = [scenarios.Scenario(f"{short(p)} @ {h} m", get_curve(p, None, 0), h) for p in picks for h in hubs]
            tab = scenarios.run(raw, cfg, scs, ref, prepared=prep)
            st.dataframe(tab.round(2), width="stretch")
            a, b = st.columns(2)
            a.plotly_chart(charts.scenario_bars(tab.assign(net_gwh=tab["net_mwh"] / 1e3), "net_gwh", "Net AEP P50", "GWh/yr"),
                           width="stretch")
            b.plotly_chart(charts.scenario_bars(tab, "net_cf_%", "Net capacity factor", "%"), width="stretch")

    # ---------- AI ----------
    with tabs[6]:
        ai_tab.render(raw, cfg, ref, prep, res)
