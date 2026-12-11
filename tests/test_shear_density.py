import numpy as np
import pandas as pd
import pytest
from windpowerlib import wind_speed as wpl_ws, density as wpl_rho
from windscope import shear, density

V = pd.Series([3.0, 6.5, 9.0, 14.2])


def test_power_law_matches_windpowerlib():
    ours = shear.power_law(V, 80, 140, 0.2)
    ref = wpl_ws.hellman(V, 80, 140, hellman_exponent=0.2)
    np.testing.assert_allclose(ours, ref, rtol=1e-12)


def test_log_law_matches_windpowerlib():
    ours = shear.log_law(V, 80, 140, z0=0.15, obstacle_height=10)
    ref = wpl_ws.logarithmic_profile(V, 80, 140, roughness_length=0.15, obstacle_height=10)
    np.testing.assert_allclose(ours, ref, rtol=1e-12)


def test_fit_alpha_recovers_exponent():
    heights = [60, 80, 100, 120]
    means = {h: 7.0 * (h / 100) ** 0.23 for h in heights}
    assert shear.fit_alpha(means) == pytest.approx(0.23, abs=1e-12)


def test_fit_z0_recovers_roughness():
    z0 = 0.05
    means = {h: 0.5 * np.log(h / z0) for h in [40, 80, 120]}
    assert shear.fit_z0(means) == pytest.approx(z0, rel=1e-9)


def test_ideal_gas_matches_windpowerlib():
    p = pd.Series([95500.0, 101325.0])
    t = pd.Series([300.15, 288.15])
    np.testing.assert_allclose(density.ideal_gas(p, t), wpl_rho.ideal_gas(p, 0, 0, t), rtol=1e-3)


def test_isa_sea_level():
    assert density.ideal_gas(101325.0, 288.15) == pytest.approx(1.225, abs=1e-3)
    assert density.standard_pressure_at_elevation(0) == pytest.approx(101325.0)
