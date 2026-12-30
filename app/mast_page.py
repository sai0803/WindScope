"""Tool 1: raw logger file -> automatic validation -> clean file for WindPRO and a QC report."""
from __future__ import annotations

import io
import os
import re

import pandas as pd
import streamlit as st

from windscope import io as wio, qc
from windscope.ai import llm
from windscope.autoqc import learn, review
from windscope.autoqc.validate import CAUSES, validate
from windscope.export import windpro
from windscope.ingest import mast_file, merge
from app import accuracy_tab, charts, uploads


def _groq():
    """The language model, or None when no key is set."""
    def setting(name):
        try:
            return st.secrets.get(name) or os.environ.get(name)
        except Exception:                 # no secrets file
            return os.environ.get(name)
    key = setting("GROQ_API_KEY")
    return llm.Groq(key, setting("LLM_MODEL")) if key else None


@st.cache_resource(show_spinner="Preparing the fault model", max_entries=2)
def _models(taught):
    return learn.Library().models()


def _validate(raw, sensors, key):
    """Kept in the session, because the answers on doubtful periods belong to it. Returns it with the number of masts learned from."""
    # the scores are part of the key, so comparing a mast again also refreshes the model
    lib = learn.Library()
    taught = tuple((n, (lib.folder / f"{n}.npz").stat().st_mtime) for n in lib.names()) if uploads.on_own_computer() else ()
    if st.session_state.get("validation_key") != (key, taught):
        models = _models(taught) if taught else None
        with st.spinner("Checking every reading"):
            st.session_state["validation"] = validate(raw, sensors, models)
        st.session_state["validation_key"] = (key, taught)
    return st.session_state["validation"], len(taught)


def _doubtful(v, key):
    """The few periods that are not clear. Each has a suggested answer, so nothing here has to be filled in."""
    if not v.doubtful:
        st.write("No doubtful periods. Nothing needs a decision from you.")
        return
    st.subheader(f"Doubtful periods: {len(v.doubtful)}")
    st.write("Long periods where the evidence is not clear. The suggested answer is already used in the files, so change one only if "
             "you disagree.")
    if any(p.decided_by == "suggestion" for p in v.doubtful):
        client = _groq()
        if client is None:
            st.caption("With a free Groq key the AI can settle these for you: put GROQ_API_KEY in .streamlit/secrets.toml and restart.")
        else:
            if st.button("Let the AI decide these"):
                try:
                    with st.spinner("Asking the AI"):
                        r = review.review(v, client)
                    st.session_state["ai_note"] = f"The AI decided {r['decided']} and was unsure about {r['left']}."
                    st.rerun()
                except (llm.LLMError, OSError) as e:
                    st.error(str(e))
            with st.expander("Show exactly what is sent to Groq"):
                st.caption("Only this measured evidence. The data, site name, coordinates and exact dates stay here.")
                st.json(review.payload(v))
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


def _report(v, raw, clean, why, sensors, pairs) -> bytes:
    buf = io.BytesIO()
    log = qc.flag_log(v.flags)
    with pd.ExcelWriter(buf) as xw:
        for name, t in (("Validation", why), ("QC log", log)):
            t.assign(start=t["start"].astype(str), end=t["end"].astype(str)).to_excel(xw, sheet_name=name, index=False)
        qc.flag_summary(v.flags).to_excel(xw, sheet_name="Flag summary")
        qc.recovery(raw, clean).to_excel(xw, sheet_name="Recovery")
        sensors.to_excel(xw, sheet_name="Sensor config", index=False)
        if pairs:
            pd.DataFrame(pairs).T.to_excel(xw, sheet_name="Boom merge")
    return buf.getvalue()


def _sensors(table, fid):
    """The editable sensor table. Returns the mast built from it."""
    st.write("Read from the file. Correct a kind, height or bearing here if one is wrong. "
             "Kinds: WS wind speed, WD direction, T temperature, P pressure, RH humidity, X not used.")
    edited = st.data_editor(table.sensor_table(), width="stretch", key=f"sensors_{fid}",
                            disabled=["channel", "description", "source"],
                            column_order=["channel", "kind", "height_m", "bearing_deg", "offset", "source", "description"],
                            column_config={"kind": st.column_config.SelectboxColumn(options=mast_file.KINDS, required=True),
                                           "offset": st.column_config.NumberColumn(help="What the sensor reads when it is dead. "
                                                                                        "Changing it does not recalibrate the data.")})
    m = mast_file.build(table, edited, table.site)
    s = m.sensor_table().dropna(subset=["column"])
    ws = s[s["kind"] == "WS"]
    if ws.loc[ws["height_m"].duplicated(keep=False), "bearing_deg"].isna().any():
        st.warning("Two anemometers share a height but the file gives no boom bearing. Fill bearing_deg so the one in the "
                   "mast shadow is left out; until then both are averaged.")
    return m


def _result(v, taught, clean, why, sensors, raw, name, key):
    st.subheader("Validated data")
    auto = why[(why["result"] == "removed") & ~why["decided_by"].isin(["suggestion", "AI", "you"])]
    st.write(f"{auto['hours'].sum():,.0f} sensor hours were removed automatically, each with a reason. "
             + (f"The model has learned from {taught} of your masts." if taught else
                "The model has not seen any of your masts yet. The Accuracy tab shows how to test it on one."))
    rec = v.recovery()
    main = why[why["result"] == "removed"].groupby(["channel", "problem"])["hours"].sum().reset_index().sort_values("hours")
    main = main[main["hours"] >= 24].drop_duplicates("channel", keep="last").set_index("channel")["problem"]
    st.dataframe(pd.DataFrame({"recorded %": rec["raw_valid_%"], "validated %": rec["clean_valid_%"],
                               "main problem (24 h or more)": main.reindex(rec.index).fillna("none")}).round(1), width="stretch")
    merged, pairs = merge.merge_redundant(clean, sensors)
    if pairs:
        st.caption("Two anemometers at one height are combined into one column, without the one in the mast shadow: "
                   + "; ".join(f"{k} from {' and '.join(p['from'])}" for k, p in pairs.items()) + ".")
    fname = re.sub(r"[^\w-]+", "_", name).strip("_") or "mast"
    c = st.columns(2)
    c[0].download_button("Download validated data for WindPRO",
                         windpro.timeseries_txt(merged, [c for c in merged.columns if wio.STD_PATTERN.match(c)]), type="primary",
                         file_name=f"{fname}_clean_timeseries.txt",
                         help="In WindPRO: Meteo object > Import > generic ASCII. Map each column once and save the import filter.")
    c[1].download_button("Download QC report", _report(v, raw, clean, why, sensors, pairs), file_name=f"{fname}_QC_report.xlsx")
    _doubtful(v, key)


def _removed(why, raw, clean, channels):
    st.write("Every period that was removed or questioned, with the reason. The same list is in the QC report.")
    st.dataframe(why[why["hours"] >= 1], width="stretch", hide_index=True, height=320)
    st.caption(f"{(why['hours'] < 1).sum()} more periods are shorter than 1 h. They are in the report.")
    ch = st.selectbox("Channel", channels)
    st.plotly_chart(charts.qc_overview(raw[ch], clean[ch], f"{ch}: kept and removed"), width="stretch")


def render():
    with st.sidebar:
        up = uploads.upload("Raw mast file", "mast_files", type=uploads.MAST_TYPES, accept_multiple_files=True, help=uploads.MAST_HELP)
    fid = uploads.file_id(up)
    try:
        table = uploads.load_table(up)
    except Exception as e:
        st.error(f"Could not read the file. {e}")
        return
    if not up:
        st.caption("Showing a made-up demo mast. Upload your raw mast file in the sidebar.")
    for n in table.notes:
        st.info(n)
    st.write(f"{table.site['name'] or 'Mast'}: {table.data.index[0]:%d %b %Y} to {table.data.index[-1]:%d %b %Y}. Read as: {table.layout}.")

    result, removed, sensor_tab, accuracy = st.tabs(["Result", "What was removed", "Sensors", "Accuracy"])
    with accuracy:
        accuracy_tab.render()
    with sensor_tab:
        m = _sensors(table, fid)
    for t in mast_file.missing(m):
        st.warning(t)
    if not any(c.startswith("WS_") for c in m.data):
        return
    sensors = m.sensor_table()
    raw = wio.regularise(m.data)
    key = f"{fid}-{hash(str(sensors.to_dict()))}"
    v, taught = _validate(raw, sensors, key)
    clean, why = v.clean, v.log()
    with result:
        _result(v, taught, clean, why, sensors, raw, table.site["name"] or "mast", key)
    with removed:
        _removed(why, raw, clean, list(v.recovery().index))
