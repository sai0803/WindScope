"""The agent: approvals are enforced in code, the engineer's answer decides, and numbers are checked. Runs offline."""
import io
from types import SimpleNamespace as NS

import numpy as np
import openpyxl
import pandas as pd
import pytest

from windscope.agent import diagnostics, standin
from windscope.agent.agent import Agent
from windscope.agent.workspace import EYAWorkspace, MastWorkspace, ToolError
from windscope.evals import cases


def case(cid):
    return next(c for c in cases.all_cases() if c.id == cid)


class Script:
    """A fake model that replays fixed replies: a list of (tool, args) calls, or a string."""

    def __init__(self, *replies):
        self.replies, self.seen, self.n = list(replies), [], 0
        self.beta = NS(messages=NS(create=self.create))

    def create(self, *, messages, **kw):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        if isinstance(r, str):
            return NS(stop_reason="end_turn", content=[NS(type="text", text=r)])
        blocks = []
        for name, args in r:
            self.n += 1
            blocks.append(NS(type="tool_use", id=f"t{self.n}", name=name, input=args))
        return NS(stop_reason="tool_use", content=blocks)


LOOK = [("inspect_mast", {}), ("run_qc", {}), ("compare_sensors", {})]


# ---- diagnostics
@pytest.mark.parametrize("deg", [0, 180, 40, -20])
def test_vane_offset_measured_from_mast_shadow(deg):
    faults = [cases.turn(deg)] if deg else []
    ws = cases._mast(cases.WINTER, 1, *faults)()
    got = diagnostics.vane_offset(ws.clean, ws.sensors)["correction_deg"]
    assert abs((got + deg + 180) % 360 - 180) <= 5


def test_clock_check_finds_half_hour_time_zone():
    ws = case("m26").build()
    c = diagnostics.clock_check(ws.merged["WS_120"], ws.reference_ws, "UTC+5:30")
    assert c["best_shift_h"] == -5.5 and c["time_zone_that_fits"] == "UTC+0:00"


def test_largest_step_dates_a_drift_and_ignores_noise():
    ws = case("m13").build()
    pair = diagnostics.compare_sensors(ws.clean, ws.sensors)["pairs"][0]["largest_step"]
    assert abs((pd.Timestamp(pair["date"]) - pd.Timestamp("2024-12-05")).days) <= 2 and pair["change_pct"] > 4
    healthy = case("m01").build()
    assert all(abs(p["largest_step"]["change_pct"]) < 1 for p in diagnostics.compare_sensors(healthy.clean, healthy.sensors)["pairs"])


# ---- approval rules
def test_export_refused_until_engineer_answers():
    ws = case("m05").build()
    ws.run_qc()
    with pytest.raises(ToolError, match="WS_120_SSE offset"):
        ws.export_windpro()
    p = ws.measured["faults"][0]
    d = ws.ask_engineer("dead_sensor", p["channel"], "dead", "exclude", p["start"], p["end"])
    with pytest.raises(ToolError, match="open questions"):
        ws.export_windpro()
    assert not ws.files
    ws.answer(d.id, "exclude")
    assert ws.export_windpro()["files"]


def test_model_has_no_tool_that_answers_or_changes_data():
    ws = case("m05").build()
    assert {t["name"] for t in ws.specs()} == {"inspect_mast", "run_qc", "compare_sensors", "ask_engineer", "export_windpro"}
    with pytest.raises(ToolError):
        ws.call("answer", {"decision_id": 1, "choice": "exclude"})


def test_yield_refused_without_confirmed_losses():
    ws = case("e16").build()
    ws.check_results()
    with pytest.raises(ToolError, match="confirm_losses, confirm_uncertainty"):
        ws.calculate_yield()


def test_new_answer_discards_files_built_before_it():
    ws = case("m01").build()
    ws.run_qc()
    ws.export_windpro()
    d = ws.ask_engineer("calibration_bias", "WS_120_SSE", "check", "keep")
    ws.answer(d.id, "keep")
    assert not ws.files


# ---- the engineer decides
def test_keep_restores_readings_and_exclude_removes_the_period():
    for choice, valid in (("keep", 1.0), ("exclude", 0.0)):
        ws = case("m32").build()
        ws.run_qc()
        p = ws.measured["faults"][0]
        d = ws.ask_engineer("stuck_sensor", p["channel"], "stuck", "exclude", p["start"], p["end"])
        ws.answer(d.id, choice)
        end = pd.Timestamp(p["end"])
        assert ws.clean.loc[p["start"]:end - pd.Timedelta("10min"), p["channel"]].notna().mean() == valid
        assert pd.notna(ws.clean.loc[end, p["channel"]])          # the first good record after the fault stays


def test_vane_correction_is_applied_once_and_survives_a_second_check():
    ws = case("m24").build()
    ws.run_qc()
    ws.compare_sensors()
    d = ws.ask_engineer("vane_offset", "WD_118", "shadow", "correct")
    ws.answer(d.id, "correct")
    after = ws.clean["WD_118"].copy()
    assert ws.compare_sensors()["vane_check"]["correction_deg"] == 0
    e = ws.ask_engineer("calibration_bias", "WS_80", "check", "keep")
    ws.answer(e.id, "keep")
    pd.testing.assert_series_equal(ws.clean["WD_118"], after)


def test_edited_losses_reach_the_workbook():
    c = case("e14")
    from windscope.evals.scorecard import simulate
    ag = simulate(c, standin.RulesClient(), "rules")
    sh = openpyxl.load_workbook(io.BytesIO(ag.ws.files["EYA_appendix.xlsx"])).worksheets[0]
    assert sh["B12"].value == "Availability" and sh["C12"].value == 5.0 and sh["N10"].value == pytest.approx(0.12)


# ---- the loop
def test_loop_pauses_and_returns_results_in_the_order_asked():
    ws = case("m29").build()
    ws.run_qc()
    p = ws.measured["faults"][0]
    q = [("ask_engineer", {"issue": "dead_sensor", "channel": p["channel"], "start": p["start"], "end": p["end"],
                           "reason": "No signal.", "recommend": "exclude"}),
         ("ask_engineer", {"issue": "time_zone", "channel": "clock", "reason": "The clock is off.", "recommend": "correct"})]
    m = Script(LOOK, q, [("export_windpro", {})], "Done.")
    ag = Agent(ws, m, "fake")
    assert ag.start() == "waiting" and len(m.seen) == 2
    with pytest.raises(RuntimeError):
        ag.send("hello")
    assert ag.answer(2, "correct") == "waiting" and len(m.seen) == 2       # one still open: the model is not called
    assert ag.answer(1, "exclude") == "done"
    ids = [r["tool_use_id"] for r in m.seen[2][-1]["content"]]
    assert ids == ["t4", "t5"] and ag.ws.files


def test_invented_number_in_a_question_is_sent_back_then_flagged():
    bad = [("ask_engineer", {"issue": "calibration_bias", "channel": "WS_120_SSE", "reason": "It reads 37.7 % low.", "recommend": "exclude"})]
    ag = Agent(case("m01").build(), Script(LOOK, bad, bad), "fake")
    assert ag.start() == "waiting"
    assert ag.ws.decisions[0].unverified_numbers == ["37.7"] and len(ag.ws.decisions) == 1


def test_invented_number_in_the_summary_is_rewritten():
    ag = Agent(case("m01").build(), Script(LOOK, [("export_windpro", {})], "Mean wind is 88.8 m/s.", "The files are ready."), "fake")
    ag.start()
    assert ag.summary == "The files are ready." and not ag.unverified_numbers


def test_bad_tool_calls_do_not_crash_the_loop():
    m = Script([("no_such_tool", {}), ("run_qc", {"x": 1})],
               [("run_qc", {}), ("ask_engineer", {"issue": "dead_sensor", "channel": "WS_999", "reason": "x", "recommend": "exclude"})],
               [("ask_engineer", {"issue": "dead_sensor", "channel": "WS_80", "reason": "x", "recommend": "exclude", "start": "soon", "end": "later"})],
               "Stopped.")
    ag = Agent(case("m01").build(), m, "fake")
    assert ag.start() == "done"
    assert [s.kind for s in ag.steps].count("refused") == 4


def test_resume_after_a_network_error():
    m = Script(LOOK, RuntimeError("rate limit"), [("export_windpro", {})], "Done.")
    ag = Agent(case("m01").build(), m, "fake")
    with pytest.raises(RuntimeError):
        ag.start()
    assert ag.resume() == "done" and ag.ws.files


def test_repeated_question_is_refused():
    ws = case("e01").build()
    ws.ask_engineer("confirm_losses", "losses", "please confirm", "confirm")
    with pytest.raises(ToolError, match="already asked"):
        ws.ask_engineer("confirm_losses", "losses", "again", "confirm")


def test_workspaces_share_no_state():
    a, b = case("m05").build(), case("m05").build()
    a.run_qc()
    assert isinstance(a, MastWorkspace) and not b.measured and isinstance(case("e01").build(), EYAWorkspace)


# ---- lessons from real masts, rebuilt with synthetic data
def test_sensor_that_drops_in_and_out_is_one_period():
    faults = [cases.dead("WS_120_SSE", f"2024-12-{d:02d}", f"2024-12-{d + 1:02d} 23:50") for d in (2, 9, 16)]
    ws = cases._mast(cases.WINTER, 1, *faults)()
    ws.run_qc()
    p, = ws.measured["faults"]
    assert p["channel"] == "WS_120_SSE" and 100 < p["hours"] <= 144 and p["span_hours"] > 350


def test_weak_mast_shadow_gives_no_vane_correction():
    def no_shadow(df):
        rng = np.random.default_rng(0)
        df["WS_120_SSE"] = df["WS_120_NNW"] * rng.normal(1, 0.03, len(df))
    ws = cases._mast(cases.WINTER, 1, no_shadow)()
    assert diagnostics.vane_offset(ws.clean, ws.sensors)["correction_deg"] is None


def test_seasonal_shear_is_not_called_drift():
    def more_shear(df):                                     # exponent rises by 0.08 between 100 m and 80 m
        df.loc["2024-12-01":, "WS_80"] *= (80 / 100) ** 0.08
    ws = cases._mast(cases.WINTER, 1, more_shear)()
    ag = Agent(ws, standin.RulesClient(), "rules")
    assert ag.start() == "done" and not ws.decisions
