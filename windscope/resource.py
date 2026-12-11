"""Descriptive wind resource statistics: means, profiles, rose, turbulence."""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_means(ws: pd.Series, min_coverage: float = 0.8) -> pd.DataFrame:
    """Mean per calendar month of each year, with coverage.

    Months below min_coverage are reported but marked, because a month with
    a large gap biases the annual mean if it is used blindly.
    """
    step = ws.index.to_series().diff().mode().iloc[0]
    g = ws.groupby([ws.index.year, ws.index.month])
    out = pd.DataFrame({"mean": g.mean(), "n_valid": g.count()})
    out.index.names = ["year", "month"]
    days = [pd.Period(f"{y}-{m:02d}").days_in_month for y, m in out.index]
    out["coverage"] = out["n_valid"] / (np.array(days) * pd.Timedelta("1D") / step)
    out["valid"] = out["coverage"] >= min_coverage
    return out


def long_term_mean_of_monthly_means(ws: pd.Series, min_coverage: float = 0.8) -> float:
    """Annual mean that weights each calendar month equally (removes seasonal bias from gaps).

    Average all valid instances of each calendar month, then average the 12
    values weighted by days in month. This is the standard way to report an
    annual mean from an incomplete record.
    """
    mm = monthly_means(ws, min_coverage)
    mm = mm[mm["valid"]]
    by_month = mm.groupby(level="month")["mean"].mean()
    if len(by_month) < 12:
        raise ValueError(f"Only {len(by_month)} calendar months have valid data")
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    return float(np.average(by_month.sort_index().values, weights=days))


def diurnal_profile(ws: pd.Series) -> pd.Series:
    return ws.groupby(ws.index.hour).mean().rename("mean_ws")


def month_hour_matrix(ws: pd.Series) -> pd.DataFrame:
    """12 x 24 table of mean speed, used for the heatmap on the dashboard."""
    return ws.groupby([ws.index.month, ws.index.hour]).mean().unstack()


def sector_of(wd: pd.Series, n_sectors: int = 12) -> pd.Series:
    """Sector index 0..n-1, sector 0 centred on north (345-15 deg for 12 sectors)."""
    width = 360.0 / n_sectors
    return (((wd + width / 2) % 360) // width).astype("Int64")


def wind_rose(ws: pd.Series, wd: pd.Series, n_sectors: int = 12,
              speed_bins=(0, 3, 5, 7, 9, 11, 13, np.inf)) -> pd.DataFrame:
    """Frequency (%) by direction sector and speed bin, on concurrent valid data."""
    d = pd.DataFrame({"ws": ws, "wd": wd}).dropna()
    d["sector"] = sector_of(d["wd"], n_sectors)
    d["bin"] = pd.cut(d["ws"], speed_bins, right=False)
    tab = pd.crosstab(d["sector"], d["bin"], normalize=True) * 100
    tab = tab.reindex(range(n_sectors), fill_value=0)
    tab.index = [f"{i * 360 / n_sectors:.0f}" for i in range(n_sectors)]
    return tab


def sector_stats(ws: pd.Series, wd: pd.Series, n_sectors: int = 12) -> pd.DataFrame:
    d = pd.DataFrame({"ws": ws, "wd": wd}).dropna()
    d["sector"] = sector_of(d["wd"], n_sectors)
    g = d.groupby("sector")["ws"]
    out = pd.DataFrame({"freq_%": g.size() / len(d) * 100, "mean_ws": g.mean()})
    out = out.reindex(range(n_sectors)).fillna(0)
    out.index = [f"{i * 360 / n_sectors:.0f}" for i in range(n_sectors)]
    return out


def turbulence_intensity(ws: pd.Series, ws_sd: pd.Series, min_ws: float = 4.0) -> pd.Series:
    """TI = sigma / mean, only above min_ws because TI blows up at low speed."""
    ti = ws_sd / ws
    return ti.where(ws >= min_ws)


def ti_by_bin(ws: pd.Series, ws_sd: pd.Series, bin_width: float = 1.0) -> pd.DataFrame:
    """Mean and representative TI (mean + 1.28 sd, IEC 61400-1 ed.3) per 1 m/s bin."""
    d = pd.DataFrame({"ws": ws, "ti": turbulence_intensity(ws, ws_sd)}).dropna()
    d["bin"] = (d["ws"] / bin_width).round() * bin_width
    g = d.groupby("bin")["ti"]
    out = pd.DataFrame({"n": g.size(), "mean_ti": g.mean(), "sd_ti": g.std()})
    out["rep_ti"] = out["mean_ti"] + 1.28 * out["sd_ti"]
    return out[out["n"] >= 10]


def power_density(ws: pd.Series, rho: float | pd.Series = 1.225) -> float:
    """Mean wind power density 0.5 * rho * mean(v^3), W/m2."""
    return float(np.nanmean(0.5 * rho * ws ** 3))
