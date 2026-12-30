"""Loss and uncertainty cascade from per-WTG gross and wake to P50/P75/P90.

Mirrors the usual EYA appendix:
    array loss = 1 - (1 - wake) * prod(1 - other losses)
    net        = gross * (1 - array loss)
    PLF        = net / (capacity * 8766 h)
    P_x        = P50 * (1 - z_x * sigma)       (Excel: NORM.INV(1-x, P50, sigma*P50))
sigma is either one total uncertainty or the root-sum-square of components.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

HOURS = 8766.0

DEFAULT_LOSSES = {"availability": 4.0, "electrical": 3.0, "turbine_performance": 3.0, "environmental": 2.0,
                  "curtailment": 0.0, "other": 0.0}


@dataclass
class EYAInputs:
    site_name: str = "Site"
    turbine: str = "Turbine"
    rated_mw: float = 5.3                 # capacity basis for PLF
    hub_height: float = 140.0
    air_density: float | None = None
    losses_pct: dict = field(default_factory=lambda: dict(DEFAULT_LOSSES))
    uncertainty_pct: float | None = 10.0  # single total, as in most appendices
    uncertainty_components_pct: dict | None = None   # if set, RSS of these replaces the total
    exceedance: tuple = (50, 75, 90)

    def sigma(self) -> float:
        if self.uncertainty_components_pct:
            return float(np.sqrt(sum(v ** 2 for v in self.uncertainty_components_pct.values() if pd.notna(v)))) / 100
        return (self.uncertainty_pct or 0) / 100

    def other_efficiency(self) -> float:
        return float(np.prod([1 - v / 100 for v in self.losses_pct.values()]))


def per_wtg(wtg: pd.DataFrame, inp: EYAInputs) -> pd.DataFrame:
    d = wtg.copy()
    eff = inp.other_efficiency()
    d["array_loss_pct"] = 100 - (1 - d["wake_pct"] / 100) * eff * 100
    d["net_mwh"] = d["gross_mwh"] * (1 - d["array_loss_pct"] / 100)
    d["plf_pct"] = d["net_mwh"] * 100 / (inp.rated_mw * HOURS)
    s = inp.sigma()
    for x in inp.exceedance:
        z = norm.ppf(x / 100)
        d[f"p{x}_gwh"] = d["net_mwh"] / 1e3 * (1 - z * s)
        d[f"p{x}_plf_pct"] = d[f"p{x}_gwh"] * 1e5 / (inp.rated_mw * HOURS)
    return d


def summary(d: pd.DataFrame, inp: EYAInputs) -> dict:
    n = len(d)
    gross, net = d["gross_mwh"].sum(), d["net_mwh"].sum()
    out = {"site_name": inp.site_name, "turbine": inp.turbine, "hub_height_m": inp.hub_height, "n_wtg": n,
           "capacity_mw": n * inp.rated_mw, "air_density": inp.air_density,
           "mean_free_ws": d["free_ws"].mean() if "free_ws" in d else None,
           "mean_wake_pct": d["wake_pct"].mean(), "total_loss_pct": (1 - net / gross) * 100,
           "other_losses_combined_pct": (1 - inp.other_efficiency()) * 100,
           "gross_gwh": gross / 1e3, "net_gwh": net / 1e3, "plf_pct": d["plf_pct"].mean(),
           "uncertainty_pct": inp.sigma() * 100}
    for x in inp.exceedance:
        out[f"p{x}_gwh"] = d[f"p{x}_gwh"].sum()
        out[f"p{x}_plf_pct"] = d[f"p{x}_plf_pct"].mean()
    for k, v in inp.losses_pct.items():
        out[f"loss_{k}_pct"] = v
    return out


def by_phase(d: pd.DataFrame, inp: EYAInputs) -> dict[str, dict]:
    res = {"All": summary(d, inp)}
    if "phase" in d and d["phase"].nunique() > 1:
        for ph, g in d.groupby("phase"):
            res[ph] = summary(g, inp)
    return res
