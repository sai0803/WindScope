import pytest
from windscope import io, pipeline, powercurve as pcm


@pytest.fixture(scope="module")
def result(root):
    raw = io.load_csv(root / "data" / "sample_mast.csv")
    ref = io.load_csv(root / "data" / "sample_reference.csv")
    pc = pcm.load_curve(root / "data" / "power_curves" / "Generic_3.3MW_D140.csv", rotor_diameter=140)
    cfg = pipeline.AssessmentConfig(curve=pc, hub_height=140, n_turbines=10)
    return pipeline.run(raw, cfg, ref)


def test_summary_is_consistent(result):
    s = result["summary"]
    assert s["p90_1y_mwh"] < s["p75_1y_mwh"] < s["p50_mwh"] == pytest.approx(s["net_aep_mwh"])
    assert s["net_aep_mwh"] < s["gross_aep_mwh"]
    assert s["mean_ws_hub_measured"] > s["mean_ws_top_measured"]       # 140 m above 120 m mast
    assert 0.1 < s["shear_alpha"] < 0.35
    assert 15 < s["net_cf_%"] < 50


def test_weibull_and_timeseries_routes_agree(result):
    a = result["gross_measured"]["aep_mwh"]
    b = result["gross_weibull"]["aep_mwh"]
    assert abs(a / b - 1) < 0.08   # bimodal monsoon climate, single Weibull is only approximate


def test_gap_fill_option(root):
    raw = io.load_csv(root / "data" / "sample_mast.csv")
    ref = io.load_csv(root / "data" / "sample_reference.csv")
    pc = pcm.load_curve(root / "data" / "power_curves" / "Generic_3.3MW_D140.csv", rotor_diameter=140)
    r = pipeline.run(raw, pipeline.AssessmentConfig(curve=pc, gap_fill=True), ref)
    assert r["summary"]["gap_filled_records"] > 0
    assert r["v_hub"].notna().mean() > 0.999
