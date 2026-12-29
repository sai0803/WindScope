"""AI agent: runs the workflow step by step and stops for the engineer's decisions."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from windscope import io as wio
from windscope.agent import standin
from windscope.agent.agent import Agent
from windscope.agent.workspace import EYAWorkspace, MastWorkspace, Project
from windscope.ai import narrative
from windscope.eya import park
from windscope.ingest import mast_file
from app import uploads
from app import eya_page
from app.llm_config import HELP, caption, get_llm

DATA = Path(__file__).resolve().parents[1] / "data"
JOBS = {"Mast file to WindPRO": "mast", "PARK results to EYA": "eya"}
TOOL_LABEL = {"inspect_mast": "Read the mast file", "run_qc": "Ran quality control", "compare_sensors": "Compared the sensors",
              "export_windpro": "Created the WindPRO files", "inspect_results": "Read the PARK results",
              "check_results": "Checked the layout and results", "calculate_yield": "Calculated net energy and P-values",
              "build_appendix": "Built the Excel appendix"}
MIME = {"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "csv": "text/csv"}


def _reference(upload):
    df = uploads.reference_frame(upload)
    return df[max(wio.channels(df, "WS").items())[1]]


def _mast(files):
    m = mast_file.build(uploads.load_table(files))
    if not any(c.startswith("WS_") for c in m.data):
        raise ValueError("No wind speed column with a height was recognised. Open the file on the Mast data to WindPRO page, "
                         "complete its Sensors table, and come back: the agent then uses that table.")
    return m


def _mast_workspace():
    ready = uploads.loaded_mast()
    use_ready = False
    if ready:
        use_ready = st.checkbox(f"Use {ready[0].site['name']} from the Mast data page", True,
                                help="Includes the corrections you made in its Sensors table.")
    up = None
    if not use_ready:
        up = uploads.upload("Mast data file", "mast_files", type=uploads.MAST_TYPES, accept_multiple_files=True, help=uploads.MAST_HELP)
    ref = st.file_uploader("Reference file in UTC (optional: time, WS_100)", type=["csv", "txt", "xlsx"],
                           help="ERA5 or MERRA-2. Used only to check the mast clock.")
    demo_ref = (not use_ready and not up) or ref is not None              # never compare a real mast with the demo reference
    key = ready[1] if use_ready else uploads.file_id(up)
    return (key, ref), lambda: MastWorkspace(ready[0] if use_ready else _mast(up), _reference(ref) if demo_ref else None)


def _eya_workspace(llm_cfg):
    up = uploads.upload("PARK result export (.txt/.csv/.xlsx)", "park_file", type=["txt", "csv", "xlsx"], help="Leave empty for the demo layout.")
    v = eya_page.defaults(up)
    if v["assumed"]:
        st.warning(eya_page.assumed_text(v))
    p = Project(site_name=st.text_input("Site name", v["site"]), turbine=st.text_input("Turbine model", v["turbine"]),
                rated_mw=st.number_input("Capacity basis per WTG (MW)", 0.5, 20.0, v["rated"], 0.1),
                power_curve_max_mw=st.number_input("Highest power on the curve (MW)", 0.5, 20.0, v["rated"], 0.1),
                hub_height=st.number_input("Hub height (m)", 50.0, 250.0, v["hub"]),
                rotor_d=st.number_input("Rotor diameter (m)", 50.0, 300.0, v["rotor"]),
                air_density=st.number_input("Air density (kg/m3)", 1.0, 1.3, 1.140, 0.001, format="%.3f"),
                wind_axis_deg=st.number_input("Prevailing wind axis (deg)", 0.0, 360.0, 255.0))
    writer = None
    if llm_cfg:
        writer = lambda facts: narrative.generate({}, client=llm_cfg[0], model=llm_cfg[2], prompt=narrative.EYA_PROMPT, facts=facts)
    return (up, tuple(p.__dict__.values())), lambda: EYAWorkspace(
        park.read(up if up is not None else DATA / "sample_park_result.txt"), p, writer=writer)


def _drive(action):
    """Run the agent and show a model or network error as a message instead of a crash."""
    try:
        with st.spinner("Working"):
            action()
        st.session_state.agent_error = None
    except Exception as e:
        st.session_state.agent_error = str(e)


def _show_step(s):
    if s.kind == "user":
        st.markdown(f"**You:** {s.title}")
    elif s.kind == "tool":
        with st.expander(TOOL_LABEL.get(s.title, s.title)):
            st.json(s.detail, expanded=2)
    elif s.kind == "refused":
        with st.expander(f"The approval rules stopped a step: {TOOL_LABEL.get(s.title, 'question')}"):
            st.write(s.detail)
    elif s.kind == "question" and not s.detail.open:
        d = s.detail
        st.markdown(f"**{d.issue.replace('_', ' ').capitalize()}** ({d.target}): {d.reason}  \n"
                    f"You chose: {d.options[d.choice]}." + (f" Note: {d.note}" if d.note else ""))


def _show_question(agent, d):
    with st.container(border=True):
        st.markdown(f"**{d.issue.replace('_', ' ').capitalize()}: {d.target}**")
        st.write(d.reason)
        if d.unverified_numbers:
            st.warning(f"Check by hand, not found in any result: {', '.join(d.unverified_numbers)}")
        if d.start:
            st.caption(f"Period {d.start} to {d.end}")
        if d.issue == "time_zone":
            st.caption(f"Time zone that fits: {d.other}")
        values = None
        if d.values:
            cols = st.columns(min(len(d.values), 3))
            values = {k: cols[i % len(cols)].number_input(k.replace("_", " "), value=float(v), key=f"val_{d.id}_{k}")
                      for i, (k, v) in enumerate(d.values.items())}
        note = st.text_input("Note for the decision log (optional)", key=f"note_{d.id}")
        cols = st.columns(len(d.options))
        for col, (key, effect) in zip(cols, d.options.items()):
            label = effect.capitalize() + (" (recommended)" if key == d.recommended and len(d.options) > 1 else "")
            if col.button(label, key=f"opt_{d.id}_{key}", type="primary" if key == d.recommended else "secondary"):
                _drive(lambda: agent.answer(d.id, key, note, values))
                st.rerun()


def render():
    llm_cfg = get_llm()
    with st.sidebar:
        st.subheader("AI agent")
        job = JOBS[st.radio("Job", list(JOBS))]
        planner = "Stand-in rules (no AI)"
        if llm_cfg:
            planner = st.radio("Who plans the steps", ["AI model", "Stand-in rules (no AI)"])
        use_ai = planner == "AI model"
        inputs, make = _mast_workspace() if job == "mast" else _eya_workspace(llm_cfg if use_ai else None)
    st.write("The agent decides what to check next, runs WindScope's tested functions, and explains what it finds. You make "
             "the engineering decisions: it cannot change data, losses or uncertainty, or create files, until you have answered.")
    if use_ai:
        caption(llm_cfg)
    else:
        st.info("Running on fixed rules, not AI, so you can try the workflow without a key." + ("" if llm_cfg else " " + HELP))

    key = (job, use_ai, tuple(getattr(x, "file_id", x) for x in inputs))
    if st.session_state.get("agent_key") != key:         # another job or other files: start clean
        st.session_state.agent_key, st.session_state.agent, st.session_state.agent_error = key, None, None
    agent = st.session_state.agent

    if st.button("Start" if agent is None else "Start again", type="primary" if agent is None else "secondary"):
        try:
            ws = make()
        except Exception as e:
            st.error(f"Could not read the file. {e}")
            return
        client, model = (llm_cfg[0], llm_cfg[2]) if use_ai else (standin.RulesClient(), standin.MODEL)
        agent = st.session_state.agent = Agent(ws, client, model)
        _drive(agent.start)
        st.rerun()
    if agent is None:
        return

    for s in agent.steps:
        _show_step(s)
    if st.session_state.agent_error:
        st.error(st.session_state.agent_error)
        if agent.status == "running" and st.button("Try this step again"):
            _drive(agent.resume)
            st.rerun()
    waiting = agent.ws.open_decisions()
    if waiting:
        st.subheader(f"{len(waiting)} question{'' if len(waiting) == 1 else 's'} for you")
        for d in waiting:
            _show_question(agent, d)
        return
    if agent.status == "done":
        st.subheader("Summary")
        st.markdown(agent.summary)
        if agent.unverified_numbers:
            st.warning(f"Check by hand, not found in any result: {', '.join(agent.unverified_numbers)}")
    if agent.ws.files:
        st.subheader("Files")
        for name, data in agent.ws.files.items():
            st.download_button(name, data, file_name=name, mime=MIME.get(name.rsplit(".", 1)[-1], "text/plain"), key=f"dl_{name}")
    if agent.usage.calls and use_ai:
        st.caption(f"{agent.usage.calls} model calls, {agent.usage.input_tokens + agent.usage.output_tokens:,} tokens")
    if use_ai and agent.status == "done":
        q = st.chat_input("Ask about this run, for example: why did you want to remove that sensor?")
        if q:
            _drive(lambda: agent.send(q))
            st.rerun()
