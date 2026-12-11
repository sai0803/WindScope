"""Scenario runner: the same site under different turbines, hub heights, fleet sizes, losses.

Each scenario goes through the full pipeline (shear by hour, density, long-term
correction, losses), so scenario numbers are directly comparable with the
headline result rather than a simplified side calculation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import pandas as pd

from . import aep, pipeline
from .powercurve import PowerCurve


@dataclass
class Scenario:
    name: str
    curve: PowerCurve
    hub_height: float
    n_turbines: int | None = None
    losses: aep.Losses | None = None


def run(raw: pd.DataFrame, base: pipeline.AssessmentConfig, scenarios: list[Scenario],
        ref: pd.DataFrame | None = None, prepared: dict | None = None) -> pd.DataFrame:
    prepared = prepared or pipeline.prepare(raw, base.qc)
    rows = []
    for s in scenarios:
        cfg = replace(base, curve=s.curve, hub_height=s.hub_height,
                      n_turbines=s.n_turbines or base.n_turbines, losses=s.losses or base.losses)
        S = pipeline.run(raw, cfg, ref, prepared=prepared)["summary"]
        rows.append({
            "scenario": s.name, "turbine": s.curve.name, "hub_height_m": s.hub_height,
            "n_turbines": cfg.n_turbines, "capacity_mw": S["capacity_mw"],
            "mean_ws_hub": S["mean_ws_hub_longterm"] or S["mean_ws_hub_measured"],
            "gross_mwh": S["gross_aep_mwh"], "net_mwh": S["net_aep_mwh"], "p90_1y_mwh": S["p90_1y_mwh"],
            "net_cf_%": S["net_cf_%"], "net_full_load_hours": S["net_aep_mwh"] / S["capacity_mw"],
        })
    return pd.DataFrame(rows).set_index("scenario")
