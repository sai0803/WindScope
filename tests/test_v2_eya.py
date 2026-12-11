import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
from pycel import ExcelCompiler

from windscope.eya import park, cascade, excel, qa

LOSSES = {"availability": 4.0, "electrical": 4.0, "turbine_performance": 3.0, "environmental": 2.0}


@pytest.fixture(scope="module")
def wtg(root):
    return park.read(root / "data" / "sample_park_result.txt")


def test_park_import_derives_gross_and_wake(wtg):
    assert len(wtg) == 48 and set(wtg["phase"]) == {"P1", "P2", "P3"}
    r = wtg.iloc[0]
    assert r["gross_mwh"] * (1 - r["wake_pct"] / 100) == pytest.approx(r["park_mwh"], rel=1e-9)


def test_cascade_arithmetic_by_hand():
    d = pd.DataFrame({"label": ["A"], "gross_mwh": [20000.0], "wake_pct": [6.0]})
    inp = cascade.EYAInputs(rated_mw=5.0, uncertainty_pct=15, losses_pct=LOSSES)
    r = cascade.per_wtg(d, inp).iloc[0]
    net = 20000 * 0.94 * 0.96 * 0.96 * 0.97 * 0.98
    assert r["net_mwh"] == pytest.approx(net)
    assert r["array_loss_pct"] == pytest.approx((1 - net / 20000) * 100)
    assert r["plf_pct"] == pytest.approx(net * 100 / (5 * 8766))
    assert r["p90_gwh"] == pytest.approx(net / 1e3 * (1 - 1.2815516 * 0.15), rel=1e-6)


def test_rss_uncertainty_option():
    inp = cascade.EYAInputs(uncertainty_components_pct={"a": 6, "b": 8})
    assert inp.sigma() == pytest.approx(0.10)


def test_excel_formulas_reproduce_python(wtg, tmp_path, root):
    import sys
    sys.path.insert(0, str(root / "tests"))
    inp = cascade.EYAInputs(site_name="Demo", turbine="Generic 5 MW", rated_mw=5.0, hub_height=140,
                            uncertainty_pct=12, losses_pct=LOSSES)
    d = cascade.per_wtg(wtg, inp)
    S = cascade.summary(d, inp)
    path = tmp_path / "app.xlsx"
    path.write_bytes(excel.build(d, inp))
    xl = ExcelCompiler(str(path), plugins=("xl_plugin",))
    sh = openpyxl.load_workbook(path).sheetnames[0]
    first = next(r for r in range(1, 60) if openpyxl.load_workbook(path)[sh][f"B{r}"].value == d["label"].iloc[0])
    ev = lambda c: xl.evaluate(f"'{sh}'!{c}")
    assert ev("K14") == pytest.approx(S["net_gwh"], rel=1e-9)
    assert ev("N15") == pytest.approx(S["p90_gwh"], rel=1e-9)
    assert ev(f"J{first}") == pytest.approx(d["plf_pct"].iloc[0], rel=1e-9)
    assert ev(f"R{first + 5}") == pytest.approx(d["p75_plf_pct"].iloc[5], rel=1e-9)
    assert ev(f"M{first + 7}") == d["label"].iloc[7]


def test_phase_sheets(wtg):
    inp = cascade.EYAInputs(rated_mw=5.0)
    wb = openpyxl.load_workbook(io.BytesIO(excel.build(cascade.per_wtg(wtg, inp), inp)))
    assert len(wb.sheetnames) == 4


def test_layout_qa_finds_planted_issues(wtg):
    f = qa.check_layout(wtg, rotor_d=170, hub_height=140, rated_mw=5.0, power_curve_max_mw=5.5)
    assert ((f["check"] == "spacing 7D x 5D") & (f["item"] == "DEMO_P1_T05 / DEMO_P1_T06")).any()
    assert ((f["check"] == "gross vs wind speed") & (f["item"] == "DEMO_P2_T15")).any()
    assert (f["check"] == "capacity basis").any()


def test_spacing_ellipse_geometry():
    d = pd.DataFrame({"label": ["a", "b", "c"], "easting": [0, 1000, 0], "northing": [0, 0, 800]})
    # wind axis 270: a-b are 1000 m along (limit 7D=1288 for D=184), a-c 800 m across (limit 5D=920)
    sv = qa.spacing_violations(d, 184, wind_axis_deg=270)
    assert set(map(tuple, sv[["wtg_a", "wtg_b"]].values)) == {("a", "b"), ("a", "c")}
    d.loc[1, "easting"] = 1300
    d.loc[2, "northing"] = 930
    assert qa.spacing_violations(d, 184, wind_axis_deg=270).empty


def test_workbook_checker_finds_planted_errors(root):
    f = qa.check_workbook(root / "data" / "sample_appendix_flawed.xlsx")
    assert ((f["check"] == "P-table labels") & (f["severity"] == "error")).any()
    assert (f["check"] == "formula ranges").any()
    assert (f["check"] == "hard-coded capacity").any()


def test_workbook_checker_clean_on_own_output(wtg, tmp_path):
    inp = cascade.EYAInputs(rated_mw=5.0)
    p = tmp_path / "ok.xlsx"
    p.write_bytes(excel.build(cascade.per_wtg(wtg, inp), inp))
    f = qa.check_workbook(p)
    assert not (f["severity"] == "error").any() and not (f["check"] == "hard-coded capacity").any()


def test_eya_narrative_guardrail():
    from types import SimpleNamespace as NS
    from windscope.ai import narrative

    facts = narrative.round_facts({"net_p50_gwh": 512.3456, "p90_gwh": 448.1, "wtg_count": 48})
    bad = NS(stop_reason="end_turn", content=[NS(type="text", text="Net P50 is 512.346 GWh, P90 is 450 GWh.")])
    good = NS(stop_reason="end_turn", content=[NS(type="text", text="Net P50 is 512.3 GWh and P90 is 448.1 GWh for 48 WTGs.")])
    calls = []

    def create(**kw):
        calls.append(kw)
        return [bad, good][len(calls) - 1]

    client = NS(beta=NS(messages=NS(create=create)))
    n = narrative.generate({}, client=client, prompt=narrative.EYA_PROMPT, facts=facts)
    assert not n.unverified_numbers and n.attempts == 2
    assert "450" in calls[1]["messages"][-1]["content"]
