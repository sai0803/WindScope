import numpy as np
import pytest
from scipy.stats import weibull_min
from windscope import weibull


@pytest.fixture(scope="module")
def sample():
    return weibull_min.rvs(2.1, scale=8.0, size=200_000, random_state=1)


@pytest.mark.parametrize("method", ["mle", "moments", "wasp"])
def test_recovers_known_parameters(sample, method):
    k, A = weibull.fit(sample, method)
    assert k == pytest.approx(2.1, rel=0.02)
    assert A == pytest.approx(8.0, rel=0.01)


def test_mle_matches_scipy(sample):
    k, A = weibull.fit_mle(sample)
    k_s, _, A_s = weibull_min.fit(sample, floc=0)
    assert k == pytest.approx(k_s, rel=1e-4)
    assert A == pytest.approx(A_s, rel=1e-4)


def test_wasp_preserves_energy(sample):
    k, A = weibull.fit_wasp(sample)
    assert weibull.power_density(k, A) == pytest.approx(0.5 * 1.225 * np.mean(sample ** 3), rel=1e-9)


def test_pdf_integrates_to_one():
    v = np.linspace(0, 60, 60001)
    assert np.trapezoid(weibull.pdf(v, 2.0, 7.0), v) == pytest.approx(1.0, abs=1e-4)


def test_mean_speed_identity():
    assert weibull.mean_speed(2.0, 1.0) == pytest.approx(np.sqrt(np.pi) / 2)
