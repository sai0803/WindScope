"""AI layer tests with a fake Claude client, so they run offline and cost nothing.

They check the loop mechanics and the guardrail, not the model's prose.
"""
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from windscope import io, pipeline, powercurve as pcm
from windscope.ai import anomaly, gapfill, narrative
from windscope.ai.assistant import Assistant
from windscope.ai.tools import ToolContext


def text(t):
    return NS(type="text", text=t)


def tool_use(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


@pytest.fixture(scope="module")
def ctx(root):
    raw = io.load_csv(root / "data" / "sample_mast.csv")
    ref = io.load_csv(root / "data" / "sample_reference.csv")
    pc = pcm.load_curve(root / "data" / "power_curves" / "Generic_3.3MW_D140.csv", rotor_diameter=140)
    cfg = pipeline.AssessmentConfig(curve=pc, hub_height=140, n_turbines=10)
    prep = pipeline.prepare(raw)
    return ToolContext(raw, cfg, ref, prep, pipeline.run(raw, cfg, ref, prepared=prep))


def test_assistant_loop_and_guardrail(ctx):
    S = ctx.get_assessment_summary()
    good = f"Net AEP P50 is {S['net_aep_gwh']} GWh/yr."
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[tool_use("t1", "get_assessment_summary", {})]),
        NS(stop_reason="end_turn", content=[text(good + " That is roughly 123.4 GWh more than expected.")]),
    ])
    turn = Assistant(ctx, client=fake).ask("What is the P50?")
    assert turn.tool_calls[0][0] == "get_assessment_summary"
    assert turn.unverified_numbers == ["123.4"]
    assert fake.calls[0]["tools"][0]["strict"] is True


def test_scenario_tool_overrides_losses(ctx):
    out = ctx.run_scenario("Generic_5.0MW_D170", 160, 5, 8.0, None)
    assert out["n_turbines"] == 5 and out["losses_used_%"]["wake"] == 8.0
    assert out["net_aep_gwh"] == pytest.approx(out["net_aep_mwh"] / 1e3, abs=0.01)


def test_unknown_tool_is_reported_not_raised(ctx):
    a = Assistant(ctx, client=FakeClient([]))
    out, err = a._execute("delete_everything", {})
    assert err and "unknown tool" in out["error"]


def test_narrative_retries_then_passes(ctx):
    S = ctx.result["summary"]
    f = narrative.facts_from_summary(S)
    fake = FakeClient([
        NS(stop_reason="end_turn", content=[text("Net energy is 99.9 GWh.")]),
        NS(stop_reason="end_turn", content=[text(f"Net energy is {f['net_aep_gwh']} GWh.")]),
    ])
    n = narrative.generate(S, client=fake)
    assert n.attempts == 2 and n.unverified_numbers == []


def test_explain_method_retrieves_relevant_section(ctx):
    assert "variance ratio" in ctx.explain_method("long-term MCP correction")["sections"][0].lower()


def test_anomaly_detector_scores_on_labelled_data(root):
    df = pd.read_csv(root / "data" / "sample_scada.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    r = anomaly.detect(df, 3300)
    s = anomaly.score(r)
    assert s.loc["downtime", "recall"] > 0.95 and s.loc["curtailment", "precision"] > 0.9
    assert s.loc["any_anomaly", "recall"] > 0.8
    assert anomaly.lost_energy(r).loc["downtime", "lost_mwh"] > 0


def test_gapfill_beats_ratio_baseline(ctx):
    ev = gapfill.evaluate(ctx.prepared["clean"], "WS_120", ctx.ref, "WS_100")
    assert ev.loc["gradient_boosting", "rmse"] < ev.loc["ratio_baseline", "rmse"]
