"""Vertical extrapolation of wind speed (shear).

Power law:  v2 = v1 * (h2/h1)^alpha
Log law:    v2 = v1 * ln((h2 - d)/z0) / ln((h1 - d)/z0),  d = 0.7 * obstacle height

alpha is fitted from measured heights; z0 is fitted the same way. In
practice alpha varies with time of day and direction (stable nights give
high shear), so we also provide alpha per hour and per sector, and a
time-series extrapolation that uses the alpha measured in each record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def alpha_pair(v_low, v_high, h_low: float, h_high: float):
    """Shear exponent between two heights (works on scalars or Series)."""
    return np.log(np.asarray(v_high) / np.asarray(v_low)) / np.log(h_high / h_low)


def fit_alpha(mean_speeds: dict[float, float]) -> float:
    """Least-squares fit of ln v = alpha ln h + c over all measured heights."""
    h = np.log(np.array(list(mean_speeds.keys()), dtype=float))
    v = np.log(np.array(list(mean_speeds.values()), dtype=float))
    alpha, _ = np.polyfit(h, v, 1)
    return float(alpha)


def fit_z0(mean_speeds: dict[float, float], obstacle_height: float = 0.0) -> float:
    """Fit roughness length: v is linear in ln(h - d), intercept gives z0."""
    d = 0.7 * obstacle_height
    x = np.log(np.array(list(mean_speeds.keys()), dtype=float) - d)
    v = np.array(list(mean_speeds.values()), dtype=float)
    slope, intercept = np.polyfit(x, v, 1)
    return float(np.exp(-intercept / slope))  # v = 0 at ln(z0)


def power_law(v, h_from: float, h_to: float, alpha: float = 1 / 7):
    return np.asarray(v) * (h_to / h_from) ** alpha if not isinstance(v, pd.Series) \
        else v * (h_to / h_from) ** alpha


def log_law(v, h_from: float, h_to: float, z0: float, obstacle_height: float = 0.0):
    d = 0.7 * obstacle_height
    factor = np.log((h_to - d) / z0) / np.log((h_from - d) / z0)
    return v * factor


def alpha_timeseries(df: pd.DataFrame, col_low: str, col_high: str, h_low: float, h_high: float,
                     min_ws: float = 3.0) -> pd.Series:
    """Record-by-record alpha, filtered to speeds where it is meaningful."""
    lo, hi = df[col_low], df[col_high]
    ok = (lo >= min_ws) & (hi >= min_ws)
    return pd.Series(alpha_pair(lo.where(ok), hi.where(ok), h_low, h_high), index=df.index)


def alpha_by_hour(alpha_ts: pd.Series) -> pd.Series:
    return alpha_ts.groupby(alpha_ts.index.hour).median()


def alpha_by_sector(alpha_ts: pd.Series, wd: pd.Series, n_sectors: int = 12) -> pd.Series:
    from .resource import sector_of
    d = pd.DataFrame({"a": alpha_ts, "s": sector_of(wd, n_sectors)}).dropna()
    return d.groupby("s")["a"].median()


def extrapolate_hourly_alpha(v: pd.Series, h_from: float, h_to: float, alpha_hour: pd.Series) -> pd.Series:
    """Extrapolate with the diurnal alpha profile (captures day/night stability)."""
    a = pd.Series(alpha_hour.reindex(v.index.hour).values, index=v.index)
    return v * (h_to / h_from) ** a
