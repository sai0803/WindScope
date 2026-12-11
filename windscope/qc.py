"""Rule-based quality control of met mast data.

Each check returns a boolean Series (True = bad). Flags are kept separate
from the data so the engineer can see why a record was removed, and the
cleaned frame is built from them in one place (apply_flags). This mirrors
how WindPRO / Windographer keep raw data untouched and filter on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .io import channels


@dataclass
class QCConfig:
    ws_range: tuple = (0.0, 40.0)        # m/s, plausible 10-min mean
    wd_range: tuple = (0.0, 360.0)
    t_range: tuple = (-10.0, 50.0)       # deg C, Indian sites
    p_range: tuple = (850.0, 1050.0)     # hPa
    flatline_n: int = 6                  # consecutive identical records (1 h at 10 min)
    flatline_ws_min: float = 0.5         # ignore true calms
    spike_sigma: float = 6.0             # robust z-score on first difference
    max_shear_jump: float = 5.0          # m/s, |WS_top - WS_lower| (vertical consistency)
    offset_others_min: float = 2.0       # m/s on another anemometer for an offset reading to count as a dead sensor
    disabled: dict = field(default_factory=dict)  # {column: [(start, end), ...]} manual exclusions


def flag_range(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return (s < lo) | (s > hi)


def flag_flatline(s: pd.Series, n: int, min_value: float = -np.inf) -> pd.Series:
    """Stuck sensor: the same value repeated n or more times (above a floor)."""
    v = s.dropna()                      # a missing record should not break a stuck run
    same = v.diff().eq(0)
    run_id = (~same).cumsum()           # a new id starts each time the value changes
    run_len = v.groupby(run_id).transform("size")
    stuck = (run_len >= n) & (v > min_value)
    return stuck.reindex(s.index, fill_value=False)


def flag_spike(s: pd.Series, sigma: float) -> pd.Series:
    """Isolated spike: a jump away from both neighbours, in the same direction.

    Scale is the robust spread (MAD) of first differences, so the threshold
    adapts to how gusty the site is. A real ramp only jumps once, a spike
    jumps out and back, which is what we test for.
    """
    d_prev = s - s.shift(1)
    d_next = s - s.shift(-1)
    mad = (d_prev - d_prev.median()).abs().median() * 1.4826
    if not mad or np.isnan(mad):
        return pd.Series(False, index=s.index)
    lim = sigma * mad
    return (d_prev.abs() > lim) & (d_next.abs() > lim) & (np.sign(d_prev) == np.sign(d_next))


def flag_offset(s: pd.Series, offset: float, tol: float = 1e-3, sd: pd.Series | None = None) -> pd.Series:
    """Sensor with no signal: the logger writes slope*0 + offset, so the value equals the calibration offset.

    For an anemometer that means zero pulses in the interval; for an analog sensor
    (temperature, pressure) a dead or disconnected sensor. Common at the end of a
    campaign or after lightning, and easy to miss because the value looks plausible.
    """
    hit = (s - offset).abs() <= tol
    if sd is not None:
        hit &= sd.fillna(0) <= tol
    return hit


def flag_vertical(lower: pd.Series, upper: pd.Series, max_jump: float) -> pd.Series:
    """Two anemometers on one mast should not disagree by more than max_jump."""
    return (upper - lower).abs() > max_jump


def run_qc(df: pd.DataFrame, cfg: QCConfig | None = None, sensors: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a frame of boolean flags with columns '<channel>|<check>'.

    sensors: optional sensor table (column, offset) from the logger header, enables the
    'reads calibration offset' check.
    """
    cfg = cfg or QCConfig()
    flags = {}
    if sensors is not None and "offset" in sensors:
        ws_cols = [c for c in sensors.dropna(subset=["column"])["column"] if str(c).startswith("WS_") and c in df]
        for _, row in sensors.dropna(subset=["column", "offset"]).iterrows():
            col = row["column"]
            if col not in df:
                continue
            if str(col).startswith("WS_"):
                hit = flag_offset(df[col], float(row["offset"]), sd=df.get(col + "_SD"))
                # a real calm reads the offset on every anemometer; a dead one reads it while the others turn
                others = df[[c for c in ws_cols if c != col]].max(axis=1)
                flags[f"{col}|offset"] = hit & (others > cfg.offset_others_min)
            elif str(col).startswith(("T_", "P_", "RH_")):
                flags[f"{col}|offset"] = flag_offset(df[col], float(row["offset"]))
    for col in df.columns:
        s = df[col]
        flags[f"{col}|missing"] = s.isna()
        if col.startswith("WS_") and not col.endswith("_SD"):
            flags[f"{col}|range"] = flag_range(s, *cfg.ws_range)
            flags[f"{col}|flatline"] = flag_flatline(s, cfg.flatline_n, cfg.flatline_ws_min)
            spike = flag_spike(s, cfg.spike_sigma)
            others = [c for c in df.columns if c.startswith("WS_") and not c.endswith("_SD") and c != col]
            if others:
                # a gust shows on every anemometer; keep the spike only if this sensor disagrees with the mast
                ref = df[others].median(axis=1)
                spike &= ((s - ref).abs() > np.maximum(2.0, 0.25 * ref)) | ref.isna()
            flags[f"{col}|spike"] = spike
        elif col.startswith("WD_"):
            flags[f"{col}|range"] = flag_range(s, *cfg.wd_range)
            flags[f"{col}|flatline"] = flag_flatline(s, cfg.flatline_n * 3)
        elif col.startswith("T_"):
            flags[f"{col}|range"] = flag_range(s, *cfg.t_range)
        elif col.startswith("P_"):
            flags[f"{col}|range"] = flag_range(s, *cfg.p_range)
    ws = channels(df, "WS")
    hs = list(ws)
    def own_bad(col):
        return pd.concat([flags[f] for f in flags if f.split("|")[0] == col], axis=1).any(axis=1)

    for lo, hi in zip(hs[:-1], hs[1:]):
        # only compare records where both sensors passed their own checks, so a
        # stuck sensor does not get its healthy neighbour flagged as well
        both_ok = ~own_bad(ws[lo]) & ~own_bad(ws[hi])
        bad = flag_vertical(df[ws[lo]], df[ws[hi]], cfg.max_shear_jump) & both_ok
        flags[f"{ws[lo]}|vertical"] = bad
        flags[f"{ws[hi]}|vertical"] = bad
    for col, periods in cfg.disabled.items():
        m = pd.Series(False, index=df.index)
        for a, b in periods:
            m |= (df.index >= pd.Timestamp(a)) & (df.index <= pd.Timestamp(b))
        flags[f"{col}|manual"] = m
    return pd.DataFrame(flags, index=df.index).fillna(False).astype(bool)


def apply_flags(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Set flagged values to NaN, channel by channel."""
    clean = df.copy()
    for col in df.columns:
        cols = [f for f in flags.columns if f.split("|")[0] == col]
        if cols:
            clean.loc[flags[cols].any(axis=1), col] = np.nan
    return clean


def recovery(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> pd.DataFrame:
    """Data recovery rate per channel: valid records / expected records."""
    expected = len(df_raw)
    out = pd.DataFrame({
        "raw_valid_%": df_raw.notna().sum() / expected * 100,
        "clean_valid_%": df_clean.notna().sum() / expected * 100,
    })
    return out.round(2)


def flag_summary(flags: pd.DataFrame) -> pd.DataFrame:
    """Count of flagged records per channel and check."""
    s = flags.sum()
    idx = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in s.index], names=["channel", "check"])
    return pd.Series(s.values, index=idx).unstack(fill_value=0)


def flag_log(flags: pd.DataFrame, min_records: int = 1) -> pd.DataFrame:
    """Contiguous flagged periods per channel and check: the QC log that goes in the report annex."""
    rows = []
    step = flags.index.to_series().diff().mode().iloc[0]
    for col in flags.columns:
        if col.endswith("|missing"):
            continue
        f = flags[col]
        if not f.any():
            continue
        run = (f != f.shift()).cumsum()
        for _, g in f[f].groupby(run[f]):
            if len(g) >= min_records:
                ch, check = col.split("|")
                rows.append({"channel": ch, "check": check, "start": g.index[0], "end": g.index[-1] + step,
                             "records": len(g), "hours": len(g) * step / pd.Timedelta("1h")})
    out = pd.DataFrame(rows, columns=["channel", "check", "start", "end", "records", "hours"])
    return out.sort_values(["start", "channel"]).reset_index(drop=True)
