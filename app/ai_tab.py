"""AI analytics tab: anomaly detection, gap filling evaluation, assistant, report narrative."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope.ai import anomaly, gapfill, narrative
from windscope.ai.assistant import Assistant
from windscope.ai.tools import ToolContext, present_summary
from app import charts

DATA = Path(__file__).resolve().parents[1] / "data"


@st.cache_data
def _scada(file):
    return pd.read_csv(file if file is not None else DATA / "sample_scada.csv", parse_dates=[0], index_col=0)


@st.cache_data
def _detect(df, rated, contamination):
    return anomaly.detect(df, rated, anomaly.AnomalyConfig(contamination=contamination))


@st.cache_data
def _gap_eval(clean, target, ref, ref_ws):
    return gapfill.evaluate(clean, target, ref, ref_ws)


def _api_key() -> str | None:
    try:
        return st.secrets.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY")


def render(raw, cfg, ref, prep, res):
    sec = st.radio("Module", ["Power curve anomalies", "ML gap filling", "Assistant", "Report narrative"], horizontal=True)

    if sec == "Power curve anomalies":
        st.write("Turbine SCADA: empirical power curve, residual z-scores, IsolationForest and rules for downtime, "
                 "curtailment, underperformance and sensor issues. Sample data is synthetic with known labels.")
        c = st.columns(3)
        up = c[0].file_uploader("SCADA CSV (timestamp, wind_speed, power_kw, optional pitch_deg, rotor_rpm)", type="csv")
        rated = c[1].number_input("Rated power (kW)", 100.0, 20000.0, 3300.0)
        cont = c[2].slider("IsolationForest contamination", 0.005, 0.10, 0.03, 0.005)
        r = _detect(_scada(up), rated, cont)
        st.plotly_chart(charts.anomaly_scatter(r, "Power curve with detected anomalies"), width="stretch")
        a, b = st.columns(2)
        a.subheader("Lost energy by category")
        a.dataframe(anomaly.lost_energy(r).round(1), width="stretch")
        if "truth" in r:
            b.subheader("Detector score vs known labels")
            b.dataframe(anomaly.score(r).round(3), width="stretch")
            b.caption("Precision: share of flagged records that were truly that fault. Recall: share of true fault records found.")

    elif sec == "ML gap filling":
        target = res["ws_channels"][res["h_top"]]
        st.write(f"Blocks of 6 h of valid {target} data are hidden, then filled by the classic ratio method and by gradient "
                 "boosting. Scores are on the hidden truth.")
        ev = _gap_eval(prep["clean"], target, ref, cfg.ref_ws if ref is not None else None)
        st.dataframe(ev.round(3), width="stretch")
        st.caption("Turn on 'ML gap filling' in the sidebar to use the filled series in the assessment. "
                   f"Records filled in the current run: {res['summary']['gap_filled_records']}.")

    elif sec == "Assistant":
        st.write("Ask about this site. The assistant only calls tested WindScope functions; every number it quotes is "
                 "checked against the tool results.")
        if not _api_key():
            st.info("Set ANTHROPIC_API_KEY (environment or .streamlit/secrets.toml) to enable the assistant.")
            return
        ctx = ToolContext(raw, cfg, ref, prep, res)
        if "assistant" not in st.session_state:
            st.session_state.assistant = Assistant(ctx)
            st.session_state.chat = []
        st.session_state.assistant.ctx = ctx      # follow sidebar changes
        for role, msg, extra in st.session_state.chat:
            with st.chat_message(role):
                st.markdown(msg)
                if extra:
                    _trace(extra)
        q = st.chat_input("e.g. What is the P90 with the 5 MW turbine at 160 m and 8 % wake loss?")
        if q:
            st.session_state.chat.append(("user", q, None))
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"), st.spinner("Working"):
                try:
                    turn = st.session_state.assistant.ask(q)
                except Exception as e:
                    st.error(f"Assistant error: {e}")
                    return
                st.markdown(turn.answer)
                _trace(turn)
            st.session_state.chat.append(("assistant", turn.answer, turn))

    else:
        st.write("The executive summary is written by the LLM from the computed results only. Any number not present in "
                 "the results fails the check and the draft is regenerated.")
        facts = present_summary(res["summary"])
        with st.expander("Facts given to the model"):
            st.json(facts)
        if not _api_key():
            st.info("Set ANTHROPIC_API_KEY to generate the narrative.")
        elif st.button("Generate summary"):
            with st.spinner("Writing"):
                st.session_state.narrative = narrative.generate(res["summary"])
        n = st.session_state.get("narrative")
        if n:
            if n.unverified_numbers:
                st.warning(f"Unverified numbers after {n.attempts} attempts: {', '.join(n.unverified_numbers)}")
            else:
                st.success(f"All numbers verified against the results (attempt {n.attempts}).")
            st.markdown(n.text)
        st.download_button("Download report (Markdown)", report_markdown(res, n.text if n else ""),
                           file_name="windscope_eya_report.md")


def _trace(turn):
    if turn.unverified_numbers:
        st.warning(f"Numbers not found in tool results: {', '.join(turn.unverified_numbers)}")
    elif turn.tool_calls:
        st.caption("All numbers verified against tool results.")
    if turn.tool_calls:
        with st.expander(f"Tool calls ({len(turn.tool_calls)})"):
            for name, args, out in turn.tool_calls:
                st.markdown(f"`{name}({args})`")
                st.json(out, expanded=False)


def report_markdown(res, summary_text: str) -> str:
    S = present_summary(res["summary"])
    lines = ["# Energy yield assessment", "", "Generated by WindScope.", ""]
    if summary_text:
        lines += ["## Executive summary", "", summary_text, ""]
    lines += ["## Key results", "", "| Item | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in S.items()]
    lines += ["", "## Loss waterfall (MWh/yr)", "", "| Step | MWh |", "|---|---|"]
    lines += [f"| {name} | {val:,.0f} |" for name, val in res["net"]["waterfall"]]
    lines += ["", "Methodology: see docs/METHODOLOGY.md in the WindScope repository."]
    return "\n".join(lines)
