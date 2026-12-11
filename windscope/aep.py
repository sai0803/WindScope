"""Energy yield: gross AEP, losses, net AEP, capacity factor, P-values.

Two independent routes to gross AEP, which should agree to within a few %:
1. Time series: run every hub-height record through the power curve and
   annualise. Keeps the real joint behaviour of speed, density, diurnal cycle.
2. Weibull: integrate P(v) f(v) dv * 8760. What WAsP-style flow models do
   per sector, and what you use when you only have a distribution.
If the two disagree a lot, the Weibull fit is poor (often bimodal monsoon data).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import norm

from .powercurve import PowerCurve, density_corrected_power
from . import weibull

HOURS_PER_YEAR = 8766.0  # average year incl. leap years, IEC/industry convention


def gross_aep_timeseries(v_hub: pd.Series, pc: PowerCurve, rho=None, density_method: str = "iec",
                         n_turbines: int = 1) -> dict:
    """Mean power over valid records x hours per year. Gaps are not counted as zero."""
    v = v_hub.dropna()
    if rho is None:
        p = pc.power(v.values)
    else:
        r = rho.reindex(v.index).fillna(rho.mean()).values if isinstance(rho, pd.Series) else rho
        p = density_corrected_power(v.values, pc, r, density_method)
    mean_kw = float(np.mean(p))
    aep_mwh = mean_kw * HOURS_PER_YEAR / 1e3 * n_turbines
    return {"aep_mwh": aep_mwh, "mean_power_kw": mean_kw * n_turbines,
            "capacity_factor": mean_kw / pc.rated_kw, "n_records": len(v)}


def gross_aep_weibull(k: float, A: float, pc: PowerCurve, n_turbines: int = 1,
                      v_max: float = 40.0, dv: float = 0.05) -> dict:
    """Bin integration with exact bin probabilities from the CDF."""
    edges = np.arange(0, v_max + dv, dv)
    mids = (edges[:-1] + edges[1:]) / 2
    prob = weibull.bin_probabilities(k, A, edges)
    mean_kw = float(np.sum(pc.power(mids) * prob))
    return {"aep_mwh": mean_kw * HOURS_PER_YEAR / 1e3 * n_turbines,
            "mean_power_kw": mean_kw * n_turbines, "capacity_factor": mean_kw / pc.rated_kw}


def monthly_energy(v_hub: pd.Series, pc: PowerCurve) -> pd.Series:
    """MWh per calendar month (mean power x hours in month), for the seasonal chart."""
    p = pd.Series(pc.power(v_hub.values), index=v_hub.index).dropna()
    g = p.groupby(p.index.month).mean()
    hours = pd.Series([744, 678, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744], index=range(1, 13))
    return (g * hours.reindex(g.index) / 1e3).rename("MWh")


@dataclass
class Losses:
    """Loss categories as fractions, following the common EYA breakdown (IEC 61400-15 style)."""
    wake: float = 0.06
    availability: float = 0.03
    electrical: float = 0.02
    turbine_performance: float = 0.02
    environmental: float = 0.01
    curtailment: float = 0.00
    other: float = 0.00

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def total_efficiency(self) -> float:
        """Losses compound multiplicatively: each acts on what is left after the previous."""
        return float(np.prod([1 - x for x in self.as_dict().values()]))


def net_aep(gross_mwh: float, losses: Losses) -> dict:
    eff = losses.total_efficiency()
    waterfall, e = [("Gross", gross_mwh)], gross_mwh
    for name, frac in losses.as_dict().items():
        if frac:
            e_new = e * (1 - frac)
            waterfall.append((name, e_new - e))
            e = e_new
    waterfall.append(("Net", e))
    return {"net_mwh": gross_mwh * eff, "total_loss_%": (1 - eff) * 100, "waterfall": waterfall}


@dataclass
class Uncertainty:
    """Standard uncertainties, in % of energy, assumed independent."""
    measurement: float = 2.5       # anemometry, calibration, mounting
    long_term: float = 3.0         # MCP / reference correlation, climate variability of period
    vertical_extrapolation: float = 2.0
    horizontal_extrapolation: float = 2.5   # flow model, if mast is not at the turbine
    power_curve: float = 3.0
    losses: float = 2.0
    interannual_variability: float = 6.0     # wind speed IAV converted to energy, 1-year view
    extra: dict = field(default_factory=dict)

    def total(self, years: int = 1) -> float:
        """Root-sum-square; IAV shrinks with sqrt(years) for multi-year P-values."""
        d = {k: v for k, v in self.__dict__.items() if k not in ("extra", "interannual_variability")}
        d.update(self.extra)
        iav = self.interannual_variability / np.sqrt(years)
        return float(np.sqrt(sum(x ** 2 for x in d.values()) + iav ** 2))


def p_values(p50_mwh: float, unc: Uncertainty, years: int = 1, levels=(50, 75, 90, 99)) -> dict:
    """P_x = P50 * (1 - z_x * sigma), normal assumption on total uncertainty."""
    sigma = unc.total(years) / 100
    return {f"P{x}": p50_mwh * (1 - norm.ppf(x / 100) * sigma) for x in levels} | {"sigma_%": sigma * 100}


def wind_speed_to_energy_sensitivity(v_hub: pd.Series, pc: PowerCurve, delta: float = 0.01) -> float:
    """% change in energy per 1% change in wind speed. Typically 1.5-2.5 for modern turbines.

    Used to convert wind-speed uncertainties (e.g. 2% anemometry) into energy uncertainties.
    """
    v = v_hub.dropna().values
    e0 = pc.power(v).mean()
    e1 = pc.power(v * (1 + delta)).mean()
    return float((e1 / e0 - 1) / delta)


def gross_aep_calendar_weighted(v_hub: pd.Series, pc: PowerCurve, rho=None, density_method: str = "iec",
                                n_turbines: int = 1) -> dict:
    """AEP that weights each calendar month by its hours, not by how many records it has.

    A 15-month campaign has three monsoon-free months counted twice; a plain mean
    would bias the AEP. Same idea as MoMM for wind speed.
    """
    v = v_hub.dropna()
    if rho is None:
        p = pc.power(v.values)
    else:
        r = rho.reindex(v.index).fillna(rho.mean()).values if isinstance(rho, pd.Series) else rho
        p = density_corrected_power(v.values, pc, r, density_method)
    p = pd.Series(p, index=v.index)
    by_month = p.groupby(p.index.month).mean()
    if len(by_month) < 12:
        raise ValueError("Need all 12 calendar months for a calendar-weighted AEP")
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mean_kw = float(np.average(by_month.sort_index().values, weights=days))
    return {"aep_mwh": mean_kw * HOURS_PER_YEAR / 1e3 * n_turbines, "mean_power_kw": mean_kw * n_turbines,
            "capacity_factor": mean_kw / pc.rated_kw, "n_records": len(v)}
