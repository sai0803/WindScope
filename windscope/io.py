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
