import numpy as np
import pandas as pd
import pytest
from scipy.stats import weibull_min
from windpowerlib import power_output, WindTurbine, ModelChain
from windscope import powercurve as pcm, aep, weibull

TURBINE = "E-141/4200"


@pytest.fixture(scope="module")
def curve():
    return pcm.from_windpowerlib(TURBINE)


@pytest.fixture(scope="module")
def speeds():
    return pd.Series(weibull_min.rvs(2.0, scale=8.0, size=20_000, random_state=3))


def test_power_matches_windpowerlib(curve, speeds):
    ref = power_output.power_curve(speeds, curve.ws, curve.power_kw * 1e3) / 1e3
    np.testing.assert_allclose(curve.power(speeds), ref, rtol=1e-12)


def test_windpro_density_correction_matches_windpowerlib(curve, speeds):
    rho = pd.Series(np.random.default_rng(0).uniform(1.08, 1.25, len(speeds)))
    ours = pcm.windpro_density_power(speeds.values, curve, rho.values)
    ref = power_output.power_curve_density_correction(speeds, curve.ws, curve.power_kw * 1e3, rho) / 1e3
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-9)


def test_iec_density_correction_lowers_output(curve, speeds):
    p_ref = curve.power(speeds).mean()
    p_low = pcm.density_corrected_power(speeds, curve, 1.12, "iec").mean()
    assert p_low < p_ref


def test_modelchain_end_to_end(curve):
    """Full windpowerlib ModelChain (hellman shear, no density correction) vs our pipeline."""
    idx = pd.date_range("2025-01-01", periods=500, freq="h")
    v10 = pd.Series(weibull_min.rvs(2.0, scale=6.0, size=500, random_state=5), index=idx)
    weather = pd.DataFrame({("wind_speed", 10): v10, ("temperature", 2): 288.15,
                            ("pressure", 0): 101325.0, ("roughness_length", 0): 0.15}, index=idx)
    t = WindTurbine(hub_height=135, turbine_type=TURBINE)
    mc = ModelChain(t, wind_speed_model="hellman", hellman_exp=0.2,
                    density_model="ideal_gas", power_output_model="power_curve").run_model(weather)
    from windscope import shear
    ours = curve.power(shear.power_law(v10, 10, 135, 0.2)) * 1e3
    np.testing.assert_allclose(ours, mc.power_output.values, rtol=1e-9)


def test_weibull_and_timeseries_aep_agree(curve):
    v = pd.Series(weibull_min.rvs(2.0, scale=8.0, size=300_000, random_state=7))
    ts = aep.gross_aep_timeseries(v, curve)["aep_mwh"]
    wb = aep.gross_aep_weibull(2.0, 8.0, curve)["aep_mwh"]
    assert ts == pytest.approx(wb, rel=0.005)


def test_rated_wind_gives_full_capacity_factor(curve):
    v = pd.Series(np.full(100, 15.0))
    assert aep.gross_aep_timeseries(v, curve)["capacity_factor"] == pytest.approx(1.0, rel=1e-6)


def test_losses_compound():
    l = aep.Losses(wake=0.1, availability=0.1, electrical=0, turbine_performance=0, environmental=0)
    r = aep.net_aep(1000, l)
    assert r["net_mwh"] == pytest.approx(810.0)
    assert sum(x for _, x in r["waterfall"][1:-1]) == pytest.approx(-190.0)


def test_p90_below_p50():
    p = aep.p_values(1000, aep.Uncertainty(), years=1)
    assert p["P90"] < p["P75"] < p["P50"] == pytest.approx(1000)
    assert p["P90"] == pytest.approx(1000 * (1 - 1.2816 * p["sigma_%"] / 100), rel=1e-4)
