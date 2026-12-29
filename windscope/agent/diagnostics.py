"""Evidence for the agent: compact measurements, never conclusions.

Each function measures something an engineer would look at (long faults, how two anemometers compare, where the
mast shadow falls, whether the clock is right). Deciding what the numbers mean is left to the agent and the engineer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ingest import merge, reference
from ..qc import flag_log

MIN_WS = 4.0          # ratios of light winds are mostly noise
MIN_STEP = 1.5        # %, smaller steps between two anemometers are within normal scatter
SHEAR_SWING = 0.10    # seasonal change in shear exponent that is still weather, not a fault


def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _join(periods: list[dict], max_gap: pd.Timedelta) -> list[dict]:
    out = []
    for p in periods:
        if out and p["start"] - out[-1]["end"] <= max_gap:
            out[-1]["end"] = max(out[-1]["end"], p["end"])
            out[-1]["hours"] += p["hours"]
        else:
            out.append(dict(p))
    return out


def fault_periods(flags: pd.DataFrame, min_hours: float = 6.0) -> list[dict]:
    """Long no-signal (offset) and stuck (flatline) periods.

    A failing sensor often drops in and out for weeks. Pieces within a day are one fault; faults that are each at least
    min_hours long and within two weeks of each other are reported as one failing period, so the engineer gets one
    question instead of ten. 'hours' counts faulty time only, 'span_hours' the whole period from start to end.
    """
    log = flag_log(flags)
    log = log[log["check"].isin(["offset", "flatline"])]
    out = []
    for (ch, check), g in log.sort_values("start").groupby(["channel", "check"]):
        pieces = [{"channel": ch, "check": check, "start": r.start, "end": r.end, "hours": r.hours} for r in g.itertuples()]
        faults = [p for p in _join(pieces, pd.Timedelta("1D")) if p["hours"] >= min_hours]
        out += _join(faults, pd.Timedelta("14D"))
    # a dead sensor also reads one constant value, so drop a flatline that an offset period already explains
    dead = [p for p in out if p["check"] == "offset"]
    out = [p for p in out if p["check"] == "offset" or not any(
        d["channel"] == p["channel"] and d["start"] < p["end"] and p["start"] < d["end"] for d in dead)]
    return [{**p, "start": str(p["start"]), "end": str(p["end"]), "hours": _r(p["hours"], 1),
             "span_hours": _r((p["end"] - p["start"]) / pd.Timedelta("1h"), 1)} for p in sorted(out, key=lambda p: p["start"])]


def logger_gaps(raw: pd.DataFrame, min_hours: float = 6.0) -> list[dict]:
    """Periods where every channel is missing: the logger itself recorded nothing."""
    empty = raw.isna().all(axis=1)
    if not empty.any():
        return []
    step = raw.index[1] - raw.index[0]
    run = (empty != empty.shift()).cumsum()
    out = []
    for _, g in empty[empty].groupby(run[empty]):
        hours = len(g) * step / pd.Timedelta("1h")
        if hours >= min_hours:
            out.append({"start": str(g.index[0]), "end": str(g.index[-1] + step), "hours": _r(hours, 1)})
    return out


def largest_step(ratio: pd.Series, min_days: int = 10) -> dict:
    """The single date that best splits a daily ratio series into two levels (least squares), and its size.

    There is always a best split, so a small change_pct means nothing happened.
    """
    d = ratio.resample("1D").median().dropna()
    n = len(d)
    if n < 2 * min_days:
        return {"date": None, "change_pct": None}
    v = d.to_numpy()
    k = np.arange(min_days, n - min_days + 1)
    cs = np.cumsum(v)
    left, right = cs[k - 1] / k, (cs[-1] - cs[k - 1]) / (n - k)
    gain = k * (n - k) / n * (left - right) ** 2
    b = k[int(np.argmax(gain))]
    before, after = np.median(v[:b]), np.median(v[b:])
    return {"date": str(d.index[b].date()), "before": _r(before), "after": _r(after),
            "change_pct": _r((after / before - 1) * 100, 1)}


def _direction(clean: pd.DataFrame, sensors: pd.DataFrame) -> pd.Series | None:
    cols = [c for c in sensors.loc[sensors["kind"] == "WD", "column"].dropna() if c in clean]
    if not cols:
        return None
    wd = clean[cols[0]].copy()
    for c in cols[1:]:
        wd = wd.fillna(clean[c])
    return wd


def compare_sensors(clean: pd.DataFrame, sensors: pd.DataFrame) -> dict:
    """Speed ratios between anemometers, the shear exponent they imply, and the largest step in each ratio."""
    ws = sensors[(sensors["kind"] == "WS") & sensors["column"].notna()].sort_values("height_m", ascending=False)
    wd = _direction(clean, sensors)
    clear = pd.Series(True, index=clean.index)
    if wd is not None:
        for b in ws["bearing_deg"].dropna().unique():
            clear &= ~merge.shadowed(wd, b)
    rows = ws[["column", "height_m"]].to_records(index=False).tolist()
    pairs = []
    for i, (a, ha) in enumerate(rows):
        lower = [h for _, h in rows if h < ha]
        for b, hb in rows[i + 1:]:
            if hb == ha or (lower and hb == max(lower)):          # same height, or the next level down
                ok = clear & (clean[a] > MIN_WS) & (clean[b] > MIN_WS)
                q = (clean[a] / clean[b])[ok]
                if len(q) < 500:
                    continue
                ratio = q.median()
                alpha = np.log(clean[a][ok].mean() / clean[b][ok].mean()) / np.log(ha / hb) if ha != hb else None
                pairs.append({"upper": a, "lower": b, "same_height": ha == hb, "ratio": _r(ratio),
                              "shear_exponent": _r(alpha), "largest_step": largest_step(q),
                              "normal_step_pct": _r(max(MIN_STEP, ((ha / hb) ** SHEAR_SWING - 1) * 100), 1)})
    return {"pairs": pairs, "note": "ratio = upper / lower, winds above 4 m/s, mast-shadow directions left out. "
            "normal_step_pct = largest step that seasonal shear can explain"}


def vane_offset(clean: pd.DataFrame, sensors: pd.DataFrame, step: int = 5) -> dict | None:
    """Where the mast shadow really falls, compared with where the boom bearings say it should.

    Two opposite booms at one height each go slow when the wind comes from behind the mast. Rotate the vane reading
    until that pattern lines up with the boom bearings; the rotation needed is the vane offset.
    """
    ws = sensors[(sensors["kind"] == "WS") & sensors["column"].notna()]
    wd = _direction(clean, sensors)
    for _, g in ws.groupby("height_m"):
        if len(g) < 2 or wd is None:
            continue
        (ca, ba), (cb, bb) = g[["column", "bearing_deg"]].iloc[:2].itertuples(index=False)
        ok = (clean[ca] > MIN_WS) & (clean[cb] > MIN_WS) & wd.notna()
        if ok.sum() < 500 or pd.isna(ba) or pd.isna(bb):
            return {"booms": [ca, cb], "correction_deg": None, "note": "needs boom bearings and enough valid records"}
        q = np.log(clean[cb][ok] / clean[ca][ok])
        # take out bias and drift (the level over a month), so only the dependence on direction is left
        q = q - q.rolling("30D", center=True).median()
        w = wd[ok]
        by_deg = q.groupby((w // step * step) % 360).agg(["median", "count"]).reindex(range(0, 360, step))
        level = by_deg["median"].fillna(0).to_numpy()
        weight = np.sqrt(by_deg["count"].fillna(0).to_numpy())        # common directions count more, but not all
        deg = by_deg.index.to_numpy() + step / 2

        def dip(bearing, off):                                         # shadow shape: deepest straight behind the mast
            d = merge.angular_diff(deg + off, (bearing + 180) % 360)
            return np.where(d < 30, np.cos(np.radians(d * 3)), 0.0)

        best, best_err, best_amp = 0, np.inf, 0.0
        for off in sorted(range(-180, 180, step), key=abs):
            t = dip(ba, off) - dip(bb, off)                            # a in shadow: ratio high, b in shadow: low
            tt = (weight * t * t).sum()
            amp = (weight * t * level).sum() / tt if tt > 0 else 0.0
            err = (weight * (level - max(amp, 0) * t) ** 2).sum()
            if err < best_err * (1 - 1e-6):
                best, best_err, best_amp = off, err, amp
        fit = 1 - best_err / (weight * (level - np.average(level, weights=weight)) ** 2).sum()
        if best_amp < 0.03 or fit < 0.5:                               # no clear shadow, so nothing to line up
            return {"booms": [ca, cb], "correction_deg": None, "note": "mast shadow too weak to test the vane"}
        return {"booms": [ca, cb], "correction_deg": int(best), "resolution_deg": step,
                "shadow_depth_pct": _r(best_amp * 100, 1), "fit_r2": _r(fit, 2)}
    return None


def _offset_hours(tz: str) -> float:
    t = pd.Timestamp("2025-01-01")
    return (t - reference.to_utc(pd.DatetimeIndex([t]), tz)[0]) / pd.Timedelta("1h")


def tz_label(hours: float) -> str:
    sign, m = ("-" if hours < 0 else "+"), int(round(abs(hours) * 60))
    return f"UTC{sign}{m // 60}:{m % 60:02d}"


def clock_check(site: pd.Series, ref_ws: pd.Series, header_tz: str, max_lag_h: float = 12.0) -> dict:
    """Shift the mast against the reference in half-hour steps and see where the correlation peaks."""
    s = site.copy()
    s.index = reference.to_utc(s.index, header_tz)
    s = s.resample("30min").mean()
    r = ref_ws.loc[s.index[0] - pd.Timedelta("1D"):s.index[-1] + pd.Timedelta("1D")].resample("30min").interpolate()
    n = int(max_lag_h * 2)
    c = {k / 2: s.corr(r.shift(k).reindex(s.index)) for k in range(-n, n + 1)}
    c = {k: v for k, v in c.items() if np.isfinite(v)}
    if not c:
        return {"error": "the reference does not overlap the mast period"}
    lag = max(c, key=lambda k: (round(c[k], 6), -abs(k)))
    return {"header_time_zone": tz_label(_offset_hours(header_tz)), "best_shift_h": lag,
            "r2_as_labelled": _r(c[0.0] ** 2), "r2_at_best_shift": _r(c[lag] ** 2),
            "time_zone_that_fits": tz_label(_offset_hours(header_tz) + lag)}
