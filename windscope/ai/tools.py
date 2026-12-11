"""Tools the assistant may call. Each one wraps tested package functions.

The tool functions return small JSON-able dicts with numbers already rounded
and with every unit the model might want to quote (MWh and GWh), so the
model never has to convert or calculate.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import pandas as pd

from .. import aep, pipeline, qc, resource, scenarios, powercurve as pcm

ROOT = Path(__file__).resolve().parents[2]
CURVES = ROOT / "data" / "power_curves"
METHODOLOGY = ROOT / "docs" / "METHODOLOGY.md"


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def present_summary(S: dict) -> dict:
    """Summary in display form, with both MWh and GWh so no conversion is ever needed."""
    out = {}
    for k, v in S.items():
        if isinstance(v, float):
            out[k] = _r(v, 3 if abs(v) < 100 else 1)
            if k.endswith("_mwh"):
                out[k.replace("_mwh", "_gwh")] = _r(v / 1e3, 2)
        else:
            out[k] = v
    return out


class ToolContext:
    """Holds the current session state the tools act on."""

    def __init__(self, raw: pd.DataFrame, cfg: pipeline.AssessmentConfig, ref: pd.DataFrame | None,
                 prepared: dict, result: dict):
        self.raw, self.cfg, self.ref, self.prepared, self.result = raw, cfg, ref, prepared, result

    # ---------- curves ----------
    def _curve(self, name: str) -> pcm.PowerCurve:
        local = {p.stem: p for p in CURVES.glob("*.csv")}
        if name in local:
            d = re.search(r"_D(\d+)", name)
            return pcm.load_curve(local[name], rotor_diameter=float(d.group(1)) if d else None)
        return pcm.from_windpowerlib(name)

    # ---------- tools ----------
    def get_assessment_summary(self) -> dict:
        return present_summary(self.result["summary"])

    def list_turbines(self, query: str = "") -> dict:
        names = sorted(p.stem for p in CURVES.glob("*.csv"))
        try:
            from windpowerlib import get_turbine_types
            names += sorted(get_turbine_types(print_out=False, filter_=True)["turbine_type"].unique())
        except Exception:
            pass
        q = query.lower()
        hits = [n for n in names if q in n.lower()]
        return {"turbines": hits[:40], "total_matches": len(hits)}

    def run_scenario(self, turbine: str, hub_height_m: float, n_turbines: int | None = None,
                     wake_loss_pct: float | None = None, availability_loss_pct: float | None = None) -> dict:
        losses = self.cfg.losses
        if wake_loss_pct is not None:
            losses = replace(losses, wake=wake_loss_pct / 100)
        if availability_loss_pct is not None:
            losses = replace(losses, availability=availability_loss_pct / 100)
        cfg = replace(self.cfg, curve=self._curve(turbine), hub_height=hub_height_m,
                      n_turbines=n_turbines or self.cfg.n_turbines, losses=losses)
        S = pipeline.run(self.raw, cfg, self.ref, prepared=self.prepared)["summary"]
        keep = ["turbine", "n_turbines", "capacity_mw", "hub_height_m", "mean_ws_hub_longterm", "mean_ws_hub_measured",
                "gross_aep_mwh", "total_loss_%", "net_aep_mwh", "net_cf_%", "p90_1y_mwh",
                f"p90_{cfg.lifetime_years}y_mwh", "uncertainty_1y_%"]
        out = present_summary({k: S[k] for k in keep if k in S})
        out["losses_used_%"] = {k: _r(v * 100, 2) for k, v in losses.as_dict().items()}
        return out

    def compare_scenarios(self, turbines: list[str], hub_heights_m: list[float]) -> dict:
        scs = [scenarios.Scenario(f"{t} @ {h:g} m", self._curve(t), h) for t in turbines for h in hub_heights_m]
        if len(scs) > 12:
            return {"error": "At most 12 combinations per call"}
        tab = scenarios.run(self.raw, self.cfg, scs, self.ref, prepared=self.prepared)
        tab["net_gwh"] = tab["net_mwh"] / 1e3
        tab["p90_1y_gwh"] = tab["p90_1y_mwh"] / 1e3
        return {"rows": tab.drop(columns=["gross_mwh"]).round(2).reset_index().to_dict(orient="records")}

    def get_qc_report(self) -> dict:
        rec = qc.recovery(self.prepared["raw"], self.prepared["clean"])
        flags = qc.flag_summary(self.prepared["flags"])
        return {"recovery_%": rec.round(2).to_dict(orient="index"),
                "flagged_records_by_check": flags.to_dict(orient="index"),
                "record_interval_minutes": 10}

    def get_monthly_stats(self) -> dict:
        top = self.prepared["clean"][self.result["ws_channels"][self.result["h_top"]]]
        mm = top.groupby(top.index.month).mean().round(2)
        energy = (self.result["monthly_energy"] * self.cfg.n_turbines).round(0)
        return {"height_m": self.result["h_top"], "mean_ws_by_month": mm.to_dict(),
                "gross_energy_mwh_by_month_measured_period": energy.to_dict()}

    def get_sector_stats(self) -> dict:
        r = self.result
        if r["wd"] is None:
            return {"error": "No direction channel"}
        top = self.prepared["clean"][r["ws_channels"][r["h_top"]]]
        return {"sectors_deg": resource.sector_stats(top, r["wd"]).round(2).to_dict(orient="index")}

    def explain_method(self, topic: str) -> dict:
        """Keyword retrieval over the methodology document (small corpus, no embeddings needed)."""
        text = METHODOLOGY.read_text()
        sections = re.split(r"\n## ", text)[1:]
        words = set(re.findall(r"\w+", topic.lower()))
        scored = sorted(sections, key=lambda s: -len(words & set(re.findall(r"\w+", s.lower()))))
        return {"sections": ["## " + s.strip() for s in scored[:2]]}


TOOL_SPECS = [
    {"name": "get_assessment_summary",
     "description": "Headline results of the current assessment: wind speeds, shear, Weibull, density, gross and net AEP, "
                    "losses, capacity factor, uncertainty and P-values. Values are already in display units.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "list_turbines",
     "description": "Search the available turbine power curves by name (local generic curves and the windpowerlib library).",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "Part of a turbine name, e.g. 'E-141' or '5.0MW'"}},
                      "required": ["query"], "additionalProperties": False}},
    {"name": "run_scenario",
     "description": "Run the full assessment chain for one turbine and hub height on the current site, optionally overriding "
                    "fleet size, wake loss and availability loss. Use the exact turbine name from list_turbines.",
     "input_schema": {"type": "object", "properties": {
         "turbine": {"type": "string"}, "hub_height_m": {"type": "number"},
         "n_turbines": {"type": ["integer", "null"]}, "wake_loss_pct": {"type": ["number", "null"]},
         "availability_loss_pct": {"type": ["number", "null"]}},
         "required": ["turbine", "hub_height_m", "n_turbines", "wake_loss_pct", "availability_loss_pct"],
         "additionalProperties": False}},
    {"name": "compare_scenarios",
     "description": "Compare up to 12 turbine x hub height combinations side by side with the current loss settings.",
     "input_schema": {"type": "object", "properties": {
         "turbines": {"type": "array", "items": {"type": "string"}},
         "hub_heights_m": {"type": "array", "items": {"type": "number"}}},
         "required": ["turbines", "hub_heights_m"], "additionalProperties": False}},
    {"name": "get_qc_report",
     "description": "Data recovery per channel and number of records flagged by each QC check.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "get_monthly_stats",
     "description": "Monthly mean wind speed at the top anemometer and monthly gross energy for the measured period.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "get_sector_stats",
     "description": "Frequency and mean wind speed per 30-degree direction sector.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "explain_method",
     "description": "Return the methodology text for a topic (QC, Weibull, shear, density, MCP, losses, uncertainty, "
                    "anomaly detection, gap filling, guardrail). Use it before explaining how something is calculated.",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}},
                      "required": ["topic"], "additionalProperties": False}},
]
for _t in TOOL_SPECS:
    _t["strict"] = True
