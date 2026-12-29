"""Classical long-term correction (MCP) with the variance ratio method.

Measure: the site mast, typically 1-2 years.
Correlate: against a long reference (ERA5 / MERRA-2 node) over the concurrent period.
Predict: rebuild a long site series from the full reference record.

Variance ratio: v_site = mu_s + (sd_s / sd_r) (v_ref - mu_r)
Unlike ordinary least squares, it keeps the variance of the site series,
so the predicted distribution (and therefore energy) is not squashed.
Fitted per direction sector because terrain speed-up differs by sector.

The ML version of this lives in a separate project; this is the baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .resource import sector_of


@dataclass
class SectorFit:
    mu_s: float
    sd_s: float
    mu_r: float
    sd_r: float
    n: int
    r2: float

    def predict(self, v):
        return self.mu_s + self.sd_s / self.sd_r * (v - self.mu_r)


def concurrent(site: pd.Series, ref: pd.DataFrame, ref_ws: str, ref_wd: str, freq: str = "1h",
               min_coverage: float = 0.8) -> pd.DataFrame:
    """Average the site series to the reference timestep and align."""
    step = site.index.to_series().diff().mode().iloc[0]
    per = max(1, int(pd.Timedelta(freq) / step))
    # a UTC reference moved to Indian time sits on the half hour, so average the mast over the same hours
    g = site.resample(freq, offset=ref.index[0] - ref.index[0].floor("1h"))
    s = g.mean().where(g.count() >= min_coverage * per)
    d = pd.DataFrame({"site": s, "ref": ref[ref_ws], "ref_wd": ref[ref_wd]}).dropna()
    return d


def fit(conc: pd.DataFrame, n_sectors: int = 12, min_n: int = 100) -> dict:
    """Variance-ratio fit per sector, with an all-data fallback for thin sectors."""
    fits = {"all": _fit_one(conc)}
    sec = sector_of(conc["ref_wd"], n_sectors)
    for s in range(n_sectors):
        d = conc[sec == s]
        if len(d) >= min_n:
            fits[s] = _fit_one(d)
    return fits


def _fit_one(d: pd.DataFrame) -> SectorFit:
    r = np.corrcoef(d["site"], d["ref"])[0, 1]
    return SectorFit(d["site"].mean(), d["site"].std(), d["ref"].mean(), d["ref"].std(), len(d), r ** 2)


def predict(ref: pd.DataFrame, ref_ws: str, ref_wd: str, fits: dict, n_sectors: int = 12) -> pd.Series:
    sec = sector_of(ref[ref_wd], n_sectors)
    out = pd.Series(np.nan, index=ref.index)
    for s in range(n_sectors):
        f = fits.get(s, fits["all"])
        m = (sec == s).fillna(False).values
        out[m] = f.predict(ref.loc[m, ref_ws])
    return out.clip(lower=0).rename("site_lt")


def lt_summary(conc: pd.DataFrame, lt: pd.Series) -> dict:
    """Ratio of long-term to measured-period mean: how windy the campaign was."""
    return {"measured_mean": float(conc["site"].mean()), "long_term_mean": float(lt.mean()),
            "lt_factor": float(lt.mean() / conc["site"].mean()), "r2_all": float(np.corrcoef(conc["site"], conc["ref"])[0, 1] ** 2),
            "concurrent_hours": len(conc), "lt_years": (lt.index[-1] - lt.index[0]).days / 365.25}
