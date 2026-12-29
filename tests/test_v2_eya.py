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
    assert ev("K13") == pytest.approx(S["net_gwh"], rel=1e-9)
    assert ev("N14") == pytest.approx(S["p90_gwh"], rel=1e-9)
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


def _wide(wtg, **kw):
    inp = cascade.EYAInputs(site_name="Demo", turbine="Generic 5 MW", rated_mw=5.0, air_density=1.14, **kw)
    return cascade.per_wtg(wtg, inp), inp


def _book(b, **kw):
    return openpyxl.load_workbook(io.BytesIO(b), **kw)


def test_excel_layout_and_stored_values(wtg):
    """Fixed cells of the usual appendix, and values readable without recalculating (previews, Protected View)."""
    d, inp = _wide(wtg)
    S = cascade.summary(d, inp)
    ws = _book(excel.build(d, inp), data_only=True).worksheets[0]
    assert [ws[c].value for c in ("B2", "B9", "G10", "M9", "B18", "M18", "C19", "S19")] == [
        "Site Name", "Losses in %", "Overall Summary", "Uncertainty", "Site Name", "Site Name", "Easting", "P90"]
    assert [ws[f"B{r}"].value for r in range(10, 16)] == ["Wake Effect", "Availability", "Electrical", "Turbine Performance", "Environmental", "Total"]
    assert ws["C18"].value == "Coordinates (UTM-WGS84-44N)"
    assert ws["B20"].value == ws["M20"].value == d["label"].iloc[0]
    assert ws["C5"].value == 48 and ws["C6"].value == pytest.approx(240)
    assert ws["K13"].value == pytest.approx(S["net_gwh"]) and ws["O14"].value == pytest.approx(S["p90_plf_pct"])
    assert ws.print_title_rows == "$18:$19" and ws.print_area.endswith(f"$S${19 + len(d)}")


def test_phase_sheets_follow_the_first_sheet(wtg, tmp_path):
    d, inp = _wide(wtg, uncertainty_pct=None, uncertainty_components_pct={"a": 6.0, "b": 8.0},
                   losses_pct={**LOSSES, "curtailment": 1.5, "grid": 0.5})
    p = tmp_path / "b.xlsx"
    p.write_bytes(excel.build(d, inp))
    wb = openpyxl.load_workbook(p)
    assert wb.worksheets[1]["C2"].value == "Demo-Phase-1" and wb.worksheets[1]["C11"].value.endswith("!C11")
    # two more losses push the table down
    assert wb.worksheets[0]["B17"].value == "Total" and wb.worksheets[0]["B22"].value == d["label"].iloc[0]
    xl = ExcelCompiler(str(p), plugins=("xl_plugin",))
    P2 = cascade.by_phase(d, inp)["P2"]
    ev = lambda c: xl.evaluate(f"'{wb.sheetnames[2]}'!{c}")
    assert ev("N9") == pytest.approx(0.10)
    assert ev("K13") == pytest.approx(P2["net_gwh"], rel=1e-9) and ev("N14") == pytest.approx(P2["p90_gwh"], rel=1e-9)


def test_power_curve_export_logo_and_internal_sheets(wtg, root):
    from PIL import Image
    from windscope import powercurve
    d, inp = _wide(wtg)
    pc = powercurve.curve_table(root / "data" / "power_curves" / "Generic_5.0MW_D170.csv").assign(ct=0.8)
    logo = io.BytesIO()
    Image.new("RGB", (300, 60), "navy").save(logo, "PNG")
    grid = park.read_grid(root / "data" / "sample_park_result.txt")
    wb = _book(excel.build(d, inp, power_curve=pc, source=grid, logo=logo.getvalue()))
    assert wb.sheetnames[-2:] == ["Power Curve", "WindPRO export"] and "QA checks" not in wb.sheetnames
    assert wb["Power Curve"]["B2"].value == "Power [MW]" and len(wb["Power Curve"]._charts) == 1
    assert max(c.value for c in wb["Power Curve"]["B"][2:]) == pytest.approx(5.0)
    assert len(wb.worksheets[0]._images) == 2


def test_own_workbook_reads_back(wtg, root):
    d, inp = _wide(wtg)
    b = io.BytesIO(excel.build(d, inp, source=park.read_grid(root / "data" / "sample_park_result.txt")))
    b.name = "mine.xlsx"
    r = park.read(b)
    assert np.allclose(r["gross_mwh"], wtg["gross_mwh"]) and np.allclose(r["easting"], wtg["easting"])


def test_blank_inputs_still_make_a_workbook():
    d = pd.DataFrame({"label": ["A", "B"], "gross_mwh": [20000.0, 21000.0], "wake_pct": [6.0, 5.0], "phase": "All"})
    inp = cascade.EYAInputs(rated_mw=5.0, losses_pct={})
    ws = _book(excel.build(cascade.per_wtg(d, inp), inp), data_only=True).worksheets[0]
    assert ws["K11"].value == "not given" and ws["C18"].value == "Coordinates [m]" and ws["C7"].value is None
    assert ws["K13"].value == pytest.approx((20000 * 0.94 + 21000 * 0.95) / 1000)


def test_longitude_latitude_export_gets_utm():
    from windscope import geo
    # reference values from pyproj 3 (EPSG 32644, 32643, 32719)
    for lon, lat, e, n, z in ((78.5, 11.0, 226809.468, 1217117.209, "44N"), (75.0, 24.0, 500000.0, 2654226.538, "43N"),
                              (-70.0, -33.0, 406582.222, 6348269.026, "19S")):
        got = geo.to_utm(lon, lat)
        assert got[0] == pytest.approx(e, abs=0.002) and got[1] == pytest.approx(n, abs=0.002) and got[2] == z
    txt = ("Name:\tX\tGeo [deg]-WGS84\nLabel\tLongitude\tLatitude\tUser label\tResult\tEfficiency\n"
           "1\t78.500000° E\t11.000000° N\tA_P1_1\t18000\t90\n2\t78.510000° E\t11.000000° N\tA_P1_2\t18100\t91\n")
    b = io.BytesIO(txt.encode())
    b.name = "park.txt"
    r = park.read(b)
    assert r["easting"].iloc[0] == pytest.approx(226809.47, abs=0.01) and set(r["utm_zone"]) == {"44N"}


def test_checker_compares_table_with_the_export_sheet(wtg, root):
    d, inp = _wide(wtg)
    grid = park.read_grid(root / "data" / "sample_park_result.txt")
    wb = _book(excel.build(d, inp, source=grid))
    ws = wb.worksheets[0]
    z = [ws[f"K{20 + i}"].value for i in range(48)]
    for i in range(48):                            # elevations pasted in another turbine order
        ws[f"K{20 + i}"] = z[(i + 16) % 48]
    ws["F25"] = ws["F25"].value * 1.05             # one gross value overtyped
    b = io.BytesIO()
    wb.save(b)
    f = qa.check_workbook(b)
    f = f[f["check"] == "differs from WindPRO export"].set_index("severity")["detail"]
    assert "wrong turbines" in f["error"] and f["error"].startswith("Elevation")
    assert f["warning"].startswith("Gross AEP") and "1 of 48" in f["warning"]
