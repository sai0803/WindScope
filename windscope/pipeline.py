"""One function that runs the full WRA + EYA chain.

The dashboard and the AI assistant both call this, so there is a single
tested path from raw data to P90. Everything returned in `summary` is a
plain float/str, which is what the report narrative is checked against.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from . import io, qc, resource, weibull, shear, density, aep, longterm
from .powercurve import PowerCurve


@dataclass
class AssessmentConfig:
    curve: PowerCurve
    hub_height: float = 120.0
    n_turbines: int = 1
    losses: aep.Losses = field(default_factory=aep.Losses)
    uncertainty: aep.Uncertainty = field(default_factory=aep.Uncertainty)
    density_method: str = "iec"          # "iec", "windpro" or "none"
    qc: qc.QCConfig = field(default_factory=qc.QCConfig)
    use_longterm: bool = True
    ref_ws: str = "WS_100"
    ref_wd: str = "WD_100"
    weibull_method: str = "wasp"
    lifetime_years: int = 10             # horizon for multi-year P-values
    site_elevation: float = 0.0
    gap_fill: bool = False               # ML gap filling of the top anemometer before analysis


def _momm(ws: pd.Series) -> float | None:
    try:
        return float(resource.long_term_mean_of_monthly_means(ws))
    except ValueError:                    # fewer than 12 calendar months with enough data
        return None


def prepare(raw: pd.DataFrame, cfg_qc: qc.QCConfig | None = None) -> dict:
    """QC stage, cached separately in the app because it does not depend on the turbine."""
    raw = io.regularise(raw)
    flags = qc.run_qc(raw, cfg_qc)
    clean = qc.apply_flags(raw, flags)
    return {"raw": raw, "flags": flags, "clean": clean}


def mast_frame(export, cfg_qc: qc.QCConfig | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One column per height from any mast file. Two booms at a height are quality checked first, then combined."""
    from .ingest import merge
    raw, notes = io.regularise(export.data), []
    if any(c.startswith("WS_") and not io.STD_PATTERN.match(c) for c in raw):
        sensors = export.sensor_table()
        clean = qc.apply_flags(raw, qc.run_qc(raw, cfg_qc, sensors=sensors))
        merged, rep = merge.merge_redundant(clean, sensors)
        new = [c for c in merged if c not in raw]
        raw = raw.join(merged[new])
        notes.append("Two anemometers at one height were quality checked and combined: " + ", ".join(rep) + ".")
    return raw[[c for c in raw if io.STD_PATTERN.match(c)]], notes


def run(raw: pd.DataFrame, cfg: AssessmentConfig, ref: pd.DataFrame | None = None, prepared: dict | None = None) -> dict:
    p = prepared or prepare(raw, cfg.qc)
    clean = p["clean"]
    ws = io.channels(clean, "WS")
    filled_mask = None
    if cfg.gap_fill:
        from .ai import gapfill
        clean = clean.copy()
        clean[ws[max(ws)]], filled_mask = gapfill.fill(clean, ws[max(ws)], ref, cfg.ref_ws if ref is not None else None)
    wd = io.channels(clean, "WD")
    h_top = max(ws)
    top = clean[ws[h_top]]
    wd_col = clean[wd[max(wd)]] if wd else None

    # shear from concurrent records only, so every height sees the same periods
    conc = clean[list(ws.values())].dropna()
    means = {h: float(conc[c].mean()) for h, c in ws.items()}
    alpha = shear.fit_alpha(means) if len(ws) > 1 else 1 / 7
    h_low = min(ws)
    a_ts = shear.alpha_timeseries(clean, ws[h_low], ws[h_top], h_low, h_top) if len(ws) > 1 else None
    a_hour = shear.alpha_by_hour(a_ts) if a_ts is not None else pd.Series(alpha, index=range(24))

    v_hub = top if cfg.hub_height == h_top else shear.extrapolate_hourly_alpha(top, h_top, cfg.hub_height, a_hour)

    rho = None
    # a sensor that QC removed almost completely (dead from day one) must not decide the density
    t = {h: c for h, c in io.channels(clean, "T").items() if clean[c].notna().mean() > 0.05}
    pr = {h: c for h, c in io.channels(clean, "P").items() if clean[c].notna().mean() > 0.05}
    if t:
        ht = max(t)
        rho = density.hub_density(clean[t[ht]], ht, cfg.hub_height,
                                  clean[pr[max(pr)]] if pr else None, max(pr) if pr else None,
                                  site_elevation=cfg.site_elevation)
    rho_mean = float(rho.mean()) if rho is not None else 1.225
    dm = None if cfg.density_method == "none" else cfg.density_method
    rho_use = rho if dm else None

    k, A = weibull.fit(v_hub, cfg.weibull_method)
    months = int(v_hub.dropna().index.month.nunique())
    if months == 12:
        g_meas = aep.gross_aep_calendar_weighted(v_hub, cfg.curve, rho_use, dm or "iec", cfg.n_turbines)
    else:
        g_meas = aep.gross_aep_timeseries(v_hub, cfg.curve, rho_use, dm or "iec", cfg.n_turbines)
    g_wb = aep.gross_aep_weibull(k, A, cfg.curve, cfg.n_turbines)

    out = {**p, "clean": clean, "filled_mask": filled_mask, "ws_channels": ws, "h_top": h_top, "means": means, "alpha": alpha, "alpha_hour": a_hour,
           "alpha_ts": a_ts, "v_hub": v_hub, "rho": rho, "weibull": (k, A), "gross_measured": g_meas,
           "gross_weibull": g_wb, "wd": wd_col}

    gross = g_meas
    lt_info = None
    if cfg.use_longterm and ref is not None:
        c = longterm.concurrent(top, ref, cfg.ref_ws, cfg.ref_wd)
        if len(c) < 24 * 30:
            raise ValueError(f"the reference overlaps the mast record for only {len(c) / 24:.0f} days; at least 30 are needed. "
                             f"Mast {top.index[0].date()} to {top.index[-1].date()}, "
                             f"reference {ref.index[0].date()} to {ref.index[-1].date()}")
        fits = longterm.fit(c)
        lt_top = longterm.predict(ref, cfg.ref_ws, cfg.ref_wd, fits)
        lt_hub = shear.extrapolate_hourly_alpha(lt_top, h_top, cfg.hub_height, a_hour)
        lt_rho = None
        if rho_use is not None:
            clim = rho.groupby([rho.index.month, rho.index.hour]).mean()
            key = pd.MultiIndex.from_arrays([lt_hub.index.month, lt_hub.index.hour])
            lt_rho = pd.Series(clim.reindex(key).values, index=lt_hub.index)
        gross = aep.gross_aep_timeseries(lt_hub, cfg.curve, lt_rho, dm or "iec", cfg.n_turbines)
        lt_info = longterm.lt_summary(c, lt_top)
        out.update(lt_hub=lt_hub, lt_fits=fits, lt_concurrent=c)
    out["gross"] = gross
    out["lt_info"] = lt_info

    net = aep.net_aep(gross["aep_mwh"], cfg.losses)
    sens = aep.wind_speed_to_energy_sensitivity(v_hub, cfg.curve)
    p1 = aep.p_values(net["net_mwh"], cfg.uncertainty, years=1)
    pn = aep.p_values(net["net_mwh"], cfg.uncertainty, years=cfg.lifetime_years)
    cap_mw = cfg.curve.rated_kw * cfg.n_turbines / 1e3
    out.update(net=net, p_1y=p1, p_ny=pn, sensitivity=sens, monthly_energy=aep.monthly_energy(v_hub, cfg.curve))

    rec = qc.recovery(p["raw"], p["clean"])   # recovery before any gap filling
    out["summary"] = {
        "period_start": str(clean.index[0].date()), "period_end": str(clean.index[-1].date()),
        "top_height_m": h_top, "hub_height_m": cfg.hub_height,
        "recovery_top_%": float(rec.loc[ws[h_top], "clean_valid_%"]),
        "gap_filled_records": int(filled_mask.sum()) if filled_mask is not None else 0,
        "mean_ws_top_measured": float(top.mean()),
        "mean_ws_top_momm": _momm(top),
        "mean_ws_hub_measured": float(v_hub.mean()),
        "mean_ws_hub_longterm": float(out["lt_hub"].mean()) if lt_info else None,
        "lt_factor": lt_info["lt_factor"] if lt_info else None,
        "lt_r2": lt_info["r2_all"] if lt_info else None,
        "shear_alpha": alpha, "weibull_k": k, "weibull_A": A,
        "air_density": rho_mean, "turbine": cfg.curve.name, "n_turbines": cfg.n_turbines,
        "capacity_mw": cap_mw,
        "gross_aep_mwh": gross["aep_mwh"], "gross_cf_%": gross["capacity_factor"] * 100,
        "total_loss_%": net["total_loss_%"], "net_aep_mwh": net["net_mwh"],
        "net_cf_%": net["net_mwh"] / (cap_mw * aep.HOURS_PER_YEAR) * 100,
        "uncertainty_1y_%": p1["sigma_%"], f"uncertainty_{cfg.lifetime_years}y_%": pn["sigma_%"],
        "p50_mwh": p1["P50"], "p75_1y_mwh": p1["P75"], "p90_1y_mwh": p1["P90"],
        f"p90_{cfg.lifetime_years}y_mwh": pn["P90"], "energy_sensitivity": sens,
    }
    if months < 12:
        out["summary"]["season_note"] = (f"The record covers {months} of 12 calendar months, so "
            + ("the seasons rest on the long-term reference." if lt_info else
               "the annual energy is seasonally biased. Load a long-term reference before using it."))
    return out
