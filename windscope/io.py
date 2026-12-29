"""Loading met mast time series into a standard frame.

Standard column naming used everywhere else in the package:
    WS_<h>     mean wind speed at height h (m/s)
    WS_<h>_SD  standard deviation of wind speed at height h (m/s)
    WD_<h>     mean wind direction at height h (deg)
    T_<h>      air temperature (deg C)
    P_<h>      barometric pressure (hPa)
    RH_<h>     relative humidity (%)
The index is a DatetimeIndex (timestamp = start of the averaging interval).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

STD_PATTERN = re.compile(r"^(WS|WD|T|P|RH)_(\d+(?:\.\d+)?)(_SD)?$")


def load_csv(path, timestamp_col: str | None = None, column_map: dict | None = None,
             dayfirst: bool = False) -> pd.DataFrame:
    """Read a logger CSV, rename columns to the standard scheme, index by time.

    column_map maps raw logger names (e.g. 'Ch1_Anem_120.00m_SW_Avg_m/s')
    to standard names (e.g. 'WS_120'). Columns not in the map and not already
    standard are dropped, so the rest of the pipeline never sees surprises.
    """
    df = pd.read_csv(path)
    ts = timestamp_col or _guess_timestamp_col(df)
    df[ts] = pd.to_datetime(df[ts], dayfirst=dayfirst)
    df = df.set_index(ts).sort_index()
    df.index.name = "timestamp"
    if column_map:
        df = df.rename(columns=column_map)
    keep = [c for c in df.columns if STD_PATTERN.match(c)]
    if not keep:
        raise ValueError("No standard columns found. Pass column_map to rename logger channels.")
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    return df


def _guess_timestamp_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower() in ("timestamp", "time", "datetime", "date/time", "date_time"):
            return c
    return df.columns[0]


def channels(df: pd.DataFrame, kind: str) -> dict[float, str]:
    """Return {height: column} for a measurement kind ('WS', 'WD', 'T', 'P', 'RH')."""
    out = {}
    for c in df.columns:
        m = STD_PATTERN.match(c)
        if m and m.group(1) == kind and not m.group(3):
            out[float(m.group(2))] = c
    return dict(sorted(out.items()))


def infer_interval(df: pd.DataFrame) -> pd.Timedelta:
    """Most common timestep, robust to gaps."""
    return df.index.to_series().diff().mode().iloc[0]


def regularise(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex to a continuous time axis so missing records show up as NaN rows."""
    step = infer_interval(df)
    n = (df.index - df.index[0]) / step
    k = np.rint(n)
    if not np.allclose(n, k, atol=1e-6):
        # the logger clock was adjusted by a minute or two mid-campaign: move records to the nearest slot, or every
        # record after the adjustment would miss the axis and be lost
        df = df.set_axis(df.index[0] + k * step, axis=0)
        df = df[~df.index.duplicated()]
    full = pd.date_range(df.index[0], df.index[-1], freq=step)
    return df.reindex(full).rename_axis("timestamp")
