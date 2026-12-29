"""Workflow 1: raw logger export -> automatic validation -> merged series -> reference screening -> WindPRO files."""
from __future__ import annotations

import re

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope import io as wio, qc, resource, longterm
from windscope.ai.llm import LLMError
from windscope.autoqc import learn, review
from windscope.autoqc.validate import CAUSES, validate
from windscope.ingest import mast_file, merge, reference
from windscope.export import windpro
from app import charts, uploads
from app.llm_config import HELP, get_llm

DATA = Path(__file__).resolve().parents[1] / "data"


@st.cache_resource(show_spinner="Preparing the fault model", max_entries=2)
def _models(taught):
    return learn.Library().models()


def _validate(raw, sensors, cfg_kwargs, key):
    """Kept in the session, because the answers on doubtful periods belong to it."""
    taught = tuple(learn.Library().names()) if uploads.on_own_computer() else ()
    key = (key, tuple(cfg_kwargs.items()), taught)
    if st.session_state.get("validation_key") != key:
        models = _models(taught) if taught else None
        with st.spinner("Checking every reading"):
            st.session_state["validation"] = validate(raw, sensors, models, qc.QCConfig(**cfg_kwargs))
        st.session_state["validation_key"] = key
    return st.session_state["validation"], len(taught)


def _doubtful(v, key):
    """The few periods that are not clear. Each has a suggested answer, so nothing here has to be filled in."""
    if not v.doubtful:
        st.write("No doubtful periods. Nothing needs a decision from you.")
        return
    left = [p for p in v.doubtful if p.decided_by == "suggestion"]
    st.subheader(f"Doubtful periods: {len(v.doubtful)}")
    st.write("Long periods where the evidence is not clear. The suggested answer is already used in the files, so change one only if "
             "you disagree.")
    if left:
        cfg = get_llm()
        if cfg:
            if st.button("Let the AI decide these"):
                try:
                    with st.spinner("Asking the AI"):
                        r = review.review(v, cfg[0], cfg[2])
                    st.session_state["ai_note"] = f"The AI decided {r['decided']} and was unsure about {r['left']}."
                    st.rerun()
                except (LLMError, OSError) as e:
                    st.error(str(e))
            st.caption(f"Sends the measured evidence below to {cfg[1].capitalize()}: sensor type, height, month, hours and error. The data, "
                       "site name, coordinates and exact dates stay here.")
            with st.expander("Show exactly what is sent"):
                st.json(review.payload(v))
        else:
            st.caption("With an AI key, the AI can settle these for you. " + HELP)
    if st.session_state.get("ai_note"):
        st.info(st.session_state.pop("ai_note"))
    for p in v.doubtful:
        with st.container(border=True):
            c = st.columns([4, 1])
            c[0].write(f"**{p.channel}**, {p.start:%d %b %Y} to {p.end:%d %b %Y}, {p.hours:,.0f} h: {CAUSES[p.cause]}")
            c[0].write(p.reason if not p.note else f"AI: {p.note}")
            now = "Remove" if p.remove else "Keep"
            pick = c[1].radio("Decision", ["Remove", "Keep"], index=0 if p.remove else 1, horizontal=True,
                              key=f"doubt_{key}_{p.id}_{p.decided_by}_{now}")
            c[1].caption({"suggestion": "suggested", "AI": "decided by AI", "you": "decided by you"}[p.decided_by])
            if pick != now:
                v.decide(p.id, pick == "Remove")
                st.rerun()


@st.cache_data(show_spinner="Fetching ERA5 from Open-Meteo")
def _fetch(lat, lon, start, end):
    return reference.fetch_open_meteo(lat, lon, start, end)


def render():
    with st.sidebar:
        st.subheader("Mast data to WindPRO")
        up = uploads.upload("Mast data file", "mast_files", type=uploads.MAST_TYPES, accept_multiple_files=True, help=uploads.MAST_HELP)
    fid = uploads.file_id(up)
    try:
        table = uploads.load_table(up)
    except Exception as e:
        st.session_state["mast_export"] = None
        st.error(f"Could not read the file. {e}")
        return
    if not up:
        st.caption("Showing the synthetic demo export. Upload your mast file in the sidebar.")
    for n in table.notes:
        st.info(n)
    c = st.columns([2, 1, 1, 1])
    name = c[0].text_input("Site name", table.site["name"], key=f"site_{fid}")
    lat = c[1].number_input("Latitude", -90.0, 90.0, table.site["latitude"], format="%.5f", key=f"lat_{fid}")
    lon = c[2].number_input("Longitude", -180.0, 180.0, table.site["longitude"], format="%.5f", key=f"lon_{fid}")
    tz = c[3].text_input("Time zone", table.site["time_zone"] or "UTC+5:30", key=f"tz_{fid}")
    if not table.site["time_zone"]:
        st.caption("The file does not state a time zone, so Indian time is assumed. Change it if that is wrong.")
    if not mast_file.tz_text(tz):
        st.error("Write the time zone as UTC+5:30.")
        return
    st.write(f"Read as: {table.layout}. Records {table.data.index[0]} to {table.data.index[-1]}.")

    result, *tabs = st.tabs(["Result", "Sensors", "What was removed", "Combined series", "Reference", "Exports"])
    with tabs[0]:
        st.write("Read from the file header or the column names. Correct a kind, height or bearing here and the rest of the "
                 "workflow follows. Kinds: WS wind speed, WD direction, T temperature, P pressure, RH humidity, X not used. "
                 "The offset is what a dead sensor reads; changing it does not recalibrate the data.")
        edited = st.data_editor(table.sensor_table(), width="stretch", key=f"sensors_{fid}",
                                disabled=["channel", "type", "description", "slope", "units", "serial", "effective", "source"],
                                column_order=["channel", "kind", "height_m", "bearing_deg", "offset", "source", "type", "description",
                                              "slope", "units", "serial", "effective"],
                                column_config={"kind": st.column_config.SelectboxColumn(options=mast_file.KINDS, required=True)})
        m = mast_file.build(table, edited, {"name": name or "mast", "latitude": lat, "longitude": lon, "time_zone": mast_file.tz_text(tz)})
        s, sensors, todo = m.site, m.sensor_table(), mast_file.missing(m)
        used = sensors.dropna(subset=["column"])
        st.caption("Columns in use: " + (", ".join(used["column"]) or "none"))
        ws_used = used[used["kind"] == "WS"]
        two = ws_used[ws_used["height_m"].duplicated(keep=False)]
        if two["bearing_deg"].isna().any():
            st.warning("Two anemometers share a height but the file gives no boom bearing. Fill bearing_deg so the one in the "
                       "mast shadow is left out; until then both are averaged.")
    for t in todo:
        st.warning(t)
    if not any(c.startswith("WS_") for c in m.data):
        st.session_state["mast_export"] = None
        return

    st.session_state["mast_export"] = (m, f"{fid}-{hash(str(sensors.to_dict()) + str(s))}") if up else None
    raw = wio.regularise(m.data)
    with st.sidebar.expander("Rule limits"):
        q0 = qc.QCConfig()
        qk = {"flatline_n": st.number_input("flatline records", 2, 50, q0.flatline_n),
              "spike_sigma": st.number_input("spike threshold (robust sigma)", 3.0, 20.0, q0.spike_sigma),
              "offset_others_min": st.number_input("dead-sensor test: other anemometer above (m/s)", 0.5, 10.0,
                                                   q0.offset_others_min)}
    key = f"{fid}-{hash(str(sensors.to_dict()))}"
    v, taught = _validate(raw, sensors, qk, key)

    with result:
        top, files, questions = st.container(), st.container(), st.container()
    with questions:
        _doubtful(v, key)
    with top:
        flags, clean, why = v.flags, v.clean, v.log()
        log = qc.flag_log(flags, min_records=1)
        st.subheader("Validated data")
        auto = why[(why["result"] == "removed") & ~why["decided_by"].isin(["suggestion", "AI", "you"])]
        st.write(f"{auto['hours'].sum():,.0f} sensor hours were removed automatically, each with a reason. Checked with a model that has "
                 + (f"learned from {taught} of your masts." if taught else "not yet learned from any of your masts. See Teach it your masts."))
        rec = v.recovery()
        main = why[why["result"] == "removed"].groupby(["channel", "problem"])["hours"].sum().reset_index().sort_values("hours")
        main = main[main["hours"] >= 24]
        main = main.drop_duplicates("channel", keep="last").set_index("channel")["problem"]
        st.dataframe(pd.DataFrame({"recorded %": rec["raw_valid_%"], "validated %": rec["clean_valid_%"],
                                   "main problem (24 h or more)": main.reindex(rec.index).fillna("none")}).round(1), width="stretch")
        st.caption("MEASNET asks for at least 90 % valid wind speed and direction over 12 consecutive months. "
                   "Two sensors at one height can cover for each other: see Combined series.")

    with tabs[1]:
        st.write("Every period that was removed or questioned, with the reason. The same list is in the QC report.")
        st.dataframe(why[(why["hours"] >= 1)], width="stretch", hide_index=True, height=320)
        st.caption(f"{(why['hours'] < 1).sum()} more periods are shorter than 1 h. They are in the report.")
        ch = st.selectbox("Channel", list(rec.index))
        st.plotly_chart(charts.qc_overview(raw[ch], clean[ch], f"{ch}: kept and removed"), width="stretch")
        with st.expander("Removed records by check"):
            st.dataframe(qc.flag_summary(flags).fillna(0).astype(int), width="stretch")

    merged, rep = merge.merge_redundant(clean, sensors)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        why.assign(start=why["start"].astype(str), end=why["end"].astype(str)).to_excel(xw, sheet_name="Validation", index=False)
        log.assign(start=log["start"].astype(str), end=log["end"].astype(str)).to_excel(xw, sheet_name="QC log", index=False)
        qc.flag_summary(flags).to_excel(xw, sheet_name="Flag summary")
        qc.recovery(raw, clean).to_excel(xw, sheet_name="Recovery")
        sensors.to_excel(xw, sheet_name="Sensor config", index=False)
        if rep:
            pd.DataFrame(rep).T.to_excel(xw, sheet_name="Boom merge")
    cols = [c for c in merged.columns if wio.STD_PATTERN.match(c)]
    fname = re.sub(r"[^\w-]+", "_", s["name"]).strip("_") or "mast"
    with files:
        c = st.columns(2)
        c[0].download_button("Download validated data for WindPRO", windpro.timeseries_txt(merged, cols), type="primary",
                             file_name=f"{fname}_clean_timeseries.txt")
        c[1].download_button("Download QC report", buf.getvalue(), file_name=f"{fname}_QC_report.xlsx")

    with tabs[2]:
        if rep:
            st.write("Redundant anemometers combined per record: the boom facing the wind is used, the shadowed one "
                     "dropped, both averaged when neither is shadowed.")
            st.dataframe(pd.DataFrame(rep).T, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("used_a_%", "used_b_%", "mean_%", "ratio_b_over_a_clear")})
        else:
            st.write("No redundant anemometers at one height.")
        ws = wio.channels(merged, "WS")
        means = {h: merged[c].mean() for h, c in ws.items()}
        st.dataframe(pd.DataFrame({"column": ws, "mean_ws": means, "valid_%": {h: merged[c].notna().mean() * 100 for h, c in ws.items()}}).round(2),
                     width="stretch")
        top = ws[max(ws)]
        mm = merged[top].groupby(merged.index.month).mean()
        st.plotly_chart(charts.monthly_bar(mm, f"Monthly mean {top} (calendar months over the record)", "m/s"), width="stretch")

    with tabs[3]:
        st.write("Screen long-term references against the mast. The mast is converted to UTC first using the time zone in "
                 "the export; the lag column shows if a time shift still improves the correlation.")
        src = st.radio("Source", ["Fetch ERA5 nodes (Open-Meteo)", "Upload reference CSVs"], horizontal=True)
        refs = st.session_state.setdefault("refs", {})
        if src.startswith("Fetch"):
            c = st.columns(3)
            n = c[0].number_input("Nearest ERA5 nodes", 1, 9, 4)
            start = c[1].text_input("Start", "2000-01-01")
            end = c[2].text_input("End", str((pd.Timestamp.today() - pd.Timedelta(days=10)).date()))
            st.caption("Open-Meteo's free API is for non-commercial use. For company projects use its paid tier, "
                       "or download ERA5 / MERRA-2 yourself and upload the files.")
            if s["latitude"] is None or s["longitude"] is None:
                st.info("Fill in the latitude and longitude above to fetch ERA5.")
            elif st.button("Fetch"):
                for la, lo in reference.era5_grid_nodes(s["latitude"], s["longitude"], int(n)):
                    try:
                        refs[f"ERA5 {la:.2f}N {lo:.2f}E"] = _fetch(la, lo, start, end)
                    except Exception as e:
                        st.error(f"ERA5 {la},{lo}: {e}")
        else:
            files = st.file_uploader("Reference files (time in UTC, wind speed and direction with the height in the name, "
                                     "for example WS_100)", type=["csv", "txt", "xlsx"], accept_multiple_files=True)
            for f in files or []:
                try:
                    refs[Path(f.name).stem] = uploads.reference_frame(f)
                except Exception as e:
                    st.error(f"{f.name}: {e}")
        if refs:
            if st.button("Clear references"):
                refs.clear()
                st.rerun()
            site_utc = merged[top].copy()
            site_utc.index = reference.to_utc(site_utc.index, s["time_zone"])
            ref_ws = {k: max(wio.channels(v, "WS").items())[1] for k, v in refs.items()}
            tables = []
            for k, v in refs.items():
                t = reference.screen(site_utc, {k: v}, ref_ws=ref_ws[k])
                tables.append(t)
            table = pd.concat(tables).sort_values("r2_daily", ascending=False)
            st.dataframe(table.astype(float).round(3), width="stretch")
            for w in reference.lag_warning(table):
                st.warning(w)
            pick = st.selectbox("Reference for the long-term estimate", list(table.index))
            r = refs[pick]
            rws, rwd = ref_ws[pick], wio.channels(r, "WD")
            conc = longterm.concurrent(site_utc, r, rws, rwd[max(rwd)]) if rwd else None
            if conc is None:
                st.warning(f"{pick} has no wind direction column, which the long-term estimate needs.")
            elif len(conc) < 24 * 30:
                st.warning(f"{pick} overlaps the mast record for only {len(conc) / 24:.0f} days; at least 30 are needed. "
                           f"It runs {r.index[0].date()} to {r.index[-1].date()}.")
            else:
                lt = longterm.predict(r, rws, rwd[max(rwd)], longterm.fit(conc))
                info = longterm.lt_summary(conc, lt)
                st.write(f"Variance-ratio MCP on {info['concurrent_hours']} concurrent hours: long-term mean at {max(ws):g} m "
                     f"{info['long_term_mean']:.2f} m/s vs {info['measured_mean']:.2f} m/s concurrent "
                     f"(factor {info['lt_factor']:.3f}, R2 {info['r2_all']:.2f}, {info['lt_years']:.1f} years). "
                     "Use this as a check on the MCP you run in WindPRO.")

    with tabs[4]:
        pick = st.multiselect("Columns for the WindPRO time series", list(merged.columns), default=cols)
        st.download_button("Clean time series for WindPRO (.txt, tab separated, local time)",
                           windpro.timeseries_txt(merged, pick), file_name=f"{fname}_clean_timeseries.txt")
        wd_cols = wio.channels(merged, "WD")
        h_tab = st.selectbox("Height for the WAsP .tab", list(ws), index=len(ws) - 1)
        if wd_cols:
            wdc = wd_cols[min(wd_cols, key=lambda h: abs(h - h_tab))]
            try:
                tab = windpro.wasp_tab(merged[ws[h_tab]], merged[wdc], s["latitude"], s["longitude"], h_tab,
                                       f"{s['name']} {h_tab:g} m, WindScope QC")
                st.download_button("Observed wind climate (.tab)", tab, file_name=f"{fname}_{h_tab:g}m.tab")
            except ValueError as e:
                st.info(f"No .tab file: {e}.")
        else:
            st.info("No .tab file: the mast has no wind direction column.")
        st.download_button("QC report (.xlsx: log, summary, recovery, sensor config)", buf.getvalue(),
                           file_name=f"{fname}_QC_report.xlsx")
        st.caption("WindPRO: Meteo object > Import > generic ASCII, map each column once and save the import filter.")
