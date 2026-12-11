"""Weibull distribution fitting for wind speed.

f(v) = (k/A) (v/A)^(k-1) exp(-(v/A)^k)
Mean speed = A * Gamma(1 + 1/k). Mean cube = A^3 * Gamma(1 + 3/k).

Three fitting methods, because they answer different questions:
- mle: maximum likelihood, statistically best fit to the whole histogram.
- moments: Justus empirical k from mean and sd, quick and robust.
- wasp: WAsP method, matches the mean power density (cube) exactly and the
  fraction of time above the mean speed. Energy is what matters for AEP,
  which is why WAsP prefers this over a likelihood fit.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma


def _clean(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return v[v > 0]  # Weibull is undefined at 0; calms are handled separately


def fit_mle(v) -> tuple[float, float]:
    """Solve the MLE score equation for k, then A in closed form.

    d/dk logL = 0  ->  sum(v^k ln v)/sum(v^k) - 1/k - mean(ln v) = 0
    A = (mean(v^k))^(1/k)
    """
    v = _clean(v)
    lnv = np.log(v)
    mean_ln = lnv.mean()
    vs = v / v.max()                      # scale for numerical stability; k is scale-invariant
    lnvs = np.log(vs)

    def score(k):
        w = vs ** k
        return (w * lnvs).sum() / w.sum() - 1.0 / k - (mean_ln - np.log(v.max()))

    k = brentq(score, 0.1, 20.0)
    A = np.mean(v ** k) ** (1.0 / k)
    return float(k), float(A)


def fit_moments(v) -> tuple[float, float]:
    """Justus (1978): k = (sd/mean)^-1.086, A = mean / Gamma(1 + 1/k)."""
    v = _clean(v)
    k = (v.std(ddof=1) / v.mean()) ** -1.086
    A = v.mean() / gamma(1 + 1 / k)
    return float(k), float(A)


def fit_wasp(v) -> tuple[float, float]:
    """WAsP: match mean of v^3 and the observed exceedance of the mean speed.

    For a given k, A follows from the cube: A = (mean(v^3) / Gamma(1+3/k))^(1/3).
    Then k is chosen so that P(V > mean) = exp(-(mean/A)^k) equals the observed fraction.
    """
    v = _clean(v)
    m3 = np.mean(v ** 3)
    vbar = v.mean()
    p_obs = np.mean(v > vbar)

    def A_of(k):
        return (m3 / gamma(1 + 3 / k)) ** (1 / 3)

    def resid(k):
        return np.exp(-(vbar / A_of(k)) ** k) - p_obs

    k = brentq(resid, 0.5, 10.0)
    return float(k), float(A_of(k))


def fit(v, method: str = "mle") -> tuple[float, float]:
    return {"mle": fit_mle, "moments": fit_moments, "wasp": fit_wasp}[method](v)


def pdf(v, k: float, A: float):
    v = np.asarray(v, dtype=float)
    return (k / A) * (v / A) ** (k - 1) * np.exp(-(v / A) ** k)


def cdf(v, k: float, A: float):
    return 1.0 - np.exp(-(np.asarray(v, dtype=float) / A) ** k)


def mean_speed(k: float, A: float) -> float:
    return float(A * gamma(1 + 1 / k))


def power_density(k: float, A: float, rho: float = 1.225) -> float:
    return float(0.5 * rho * A ** 3 * gamma(1 + 3 / k))


def bin_probabilities(k: float, A: float, edges) -> np.ndarray:
    """Probability of each speed bin, from CDF differences (exact, no midpoint error)."""
    c = cdf(edges, k, A)
    return np.diff(c)


def scale_to_mean(k: float, target_mean: float) -> float:
    """A that gives a target mean speed for fixed k (used when shifting to hub height)."""
    return float(target_mean / gamma(1 + 1 / k))
