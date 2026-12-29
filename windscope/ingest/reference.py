"""Long-term reference data: fetch ERA5 nodes and screen them against the mast.

Fetching uses the Open-Meteo historical API (ERA5 hourly, 100 m wind, no key).
Its free tier is for non-commercial use; for company work use its paid tier or
load ERA5 / MERRA-2 files you already have through load_csv. Screening works the
same for any source.

Screening answers the questions you otherwise answer by eye in WindPRO's MCP
module: which node correlates best, at which averaging period, is the timestamp
convention aligned (the lag check catches local-time vs UTC mistakes), and how
long is the concurrent period.
"""
from __future__ import annotations

import json
import urllib.parse

import numpy as np
import pandas as pd

from ..net import urlopen

API = "https://archive-api.open-meteo.com/v1/archive"


def era5_grid_nodes(lat: float, lon: float, n: int = 4, step: float = 0.25) -> list[tuple[float, float]]:
    """The n ERA5 grid nodes (0.25 deg) nearest to the mast."""
    la0, lo0 = np.floor(lat / step) * step, np.floor(lon / step) * step
    cands = [(round(la0 + i * step, 4), round(lo0 + j * step, 4)) for i in (-1, 0, 1, 2) for j in (-1, 0, 1, 2)]
    cands.sort(key=lambda p: (p[0] - lat) ** 2 + ((p[1] - lon) * np.cos(np.radians(lat))) ** 2)
    return cands[:n]


def fetch_open_meteo(lat: float, lon: float, start: str, end: str, opener=urlopen) -> pd.DataFrame:
    """Hourly ERA5 at one point, UTC. Columns WS_100, WD_100, T_2."""
    q = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "models": "era5",
         "hourly": "wind_speed_100m,wind_direction_100m,temperature_2m", "wind_speed_unit": "ms", "timezone": "GMT"}
    with opener(API + "?" + urllib.parse.urlencode(q), timeout=120) as r:
        js = json.loads(r.read())
    h = js["hourly"]
    df = pd.DataFrame({"WS_100": h["wind_speed_100m"], "WD_100": h["wind_direction_100m"], "T_2": h["temperature_2m"]},
                      index=pd.to_datetime(h["time"]))
    df.index.name = "timestamp"
    return df.astype(float)


def to_utc(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """'UTC+5:30' style offset from the logger header to a naive UTC index."""
    from .mast_file import tz_text
    tz = tz_text(tz)
    if not tz:
        return index
    sign = -1 if tz.startswith("UTC-") else 1
    hh, _, mm = tz[4:].partition(":")
    return index - sign * pd.Timedelta(hours=int(hh), minutes=int(mm))


def screen(site_ws: pd.Series, refs: dict[str, pd.DataFrame], ref_ws: str = "WS_100",
           max_lag_h: int = 6, min_coverage: float = 0.8) -> pd.DataFrame:
    """Correlate a UTC site series with each reference. One row per reference."""
    step = site_ws.index.to_series().diff().mode().iloc[0]
    per_h = max(1, int(pd.Timedelta("1h") / step))
    g = site_ws.resample("1h")
    hourly = g.mean().where(g.count() >= min_coverage * per_h)
    rows = {}
    for name, ref in refs.items():
        r = ref[ref_ws]
        d = pd.DataFrame({"s": hourly, "r": r}).dropna()
        if len(d) < 24 * 30:
            rows[name] = {"concurrent_days": len(d) / 24}
            continue
        lags = {lag: d["s"].corr(r.shift(lag).reindex(d.index)) for lag in range(-max_lag_h, max_lag_h + 1)}
        best_lag = max(lags, key=lambda k: -np.inf if np.isnan(lags[k]) else lags[k])
        daily = d.resample("1D").mean().dropna()
        monthly = d.resample("MS").mean().dropna()
        rows[name] = {
            "concurrent_days": round(len(d) / 24, 1),
            "r2_hourly": d["s"].corr(d["r"]) ** 2,
            "r2_daily": daily["s"].corr(daily["r"]) ** 2,
            "r2_monthly": monthly["s"].corr(monthly["r"]) ** 2 if len(monthly) > 3 else np.nan,
            "best_lag_h": best_lag,
            "site_over_ref": d["s"].mean() / d["r"].mean(),
            "ref_years": round((r.dropna().index[-1] - r.dropna().index[0]).days / 365.25, 1),
        }
    out = pd.DataFrame(rows).T
    out = out.reindex(columns=["concurrent_days", "r2_hourly", "r2_daily", "r2_monthly", "best_lag_h", "site_over_ref", "ref_years"])
    return out.sort_values("r2_daily", ascending=False)


def lag_warning(table: pd.DataFrame) -> list[str]:
    msgs = []
    for name, row in table.iterrows():
        lag = row.get("best_lag_h")
        if pd.notna(lag) and lag != 0:
            msgs.append(f"{name}: correlation peaks at a {int(lag)} h shift; check the time zone of the mast or the reference.")
    return msgs
