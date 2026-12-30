"""Made-up masts with planted faults: the training material that every copy of WindScope starts with.

Each mast has its own heights, booms, shear, turbulence and climate, so the model cannot memorise one site. The faults are
the ones engineers meet: a dead cup, a cup that comes and goes, a bearing that slows down, a step in calibration, a stuck
or loose vane. Because we plant them, we know the right answer for every reading. Nothing here comes from a real site.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

STEP = pd.Timedelta("10min")
DAY = 144                                 # records


def _ar1(n, phi, rng):
    return lfilter([np.sqrt(1 - phi ** 2)], [1, -phi], rng.standard_normal(n + 500))[500:]


def _shadow(wd, bearing, depth):
    d = np.abs((wd - bearing) % 360 - 180)
    return np.where(d < 30, 1 - depth * np.cos(np.radians(d * 3)), 1.0)


def healthy(rng, days: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(data, sensor table) of a mast with nothing wrong."""
    days = days or int(rng.integers(90, 240))
    n = days * DAY
    idx = pd.date_range(pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(rng.integers(0, 365))), periods=n, freq=STEP)
    hour, doy = (idx.hour + idx.minute / 60).to_numpy(), idx.day_of_year.to_numpy()
    top = float(rng.choice([80, 100, 120, 140, 150]))
    levels = [top] + sorted((round(top * f) for f in rng.choice([0.9, 0.8, 0.7, 0.6, 0.45], rng.integers(1, 4), replace=False)), reverse=True)

    season = 1 + rng.uniform(0.1, 0.35) * np.cos(2 * np.pi * (doy - rng.integers(0, 365)) / 365)
    z = 0.85 * _ar1(n, 0.997, rng) + 0.45 * _ar1(n, 0.96, rng) + 0.2 * _ar1(n, 0.6, rng)
    u = rng.uniform(5.5, 8.0) * season * np.clip(1 + rng.uniform(0.35, 0.5) * z, 0.02, None)
    for i in rng.integers(0, n - 12, days // 12):                  # thunderstorm outflows: real, and seen by every sensor
        u[i:i + 6] += rng.uniform(5, 14) * np.array([0.6, 1, 0.8, 0.5, 0.3, 0.1])
    base = np.where(np.cos(2 * np.pi * (doy - rng.integers(0, 365)) / 365) > 0, rng.uniform(0, 360), rng.uniform(0, 360))
    wd = (base + rng.uniform(20, 60) * _ar1(n, 0.995, rng) + rng.normal(0, 5, n)) % 360

    night = (np.cos(2 * np.pi * (hour - 2) / 24) + 1) / 2
    alpha = (rng.uniform(0.05, 0.15) + rng.uniform(0.05, 0.3) * night + rng.uniform(0, 0.06) * np.cos(2 * np.pi * doy / 365)
             + rng.uniform(0.03, 0.08) * _ar1(n, 0.95, rng) + rng.uniform(0, 0.05) * np.cos(np.radians(wd - rng.uniform(0, 360))))
    # calm, clear nights: the air near the ground stops while it still blows higher up. Real, and easy to mistake for a slow cup
    calm = np.clip(_ar1(n, 0.985, rng) - rng.uniform(0, 1.2), 0, 1.5) * night * np.clip(1.6 - u / 10, 0, 1)
    ti = rng.uniform(0.05, 0.09) + 0.6 / (u + 2) + 0.05 * (1 - night) + 0.01 * _ar1(n, 0.8, rng)

    bearing = float(rng.integers(0, 360))
    depth = rng.uniform(0.05, 0.3)
    offset = round(float(rng.uniform(0.2, 0.45)), 3)
    booms = [(top, bearing), (top, (bearing + 180) % 360)] if rng.random() < 0.7 else [(top, bearing)]
    booms += [(h, bearing if rng.random() < 0.5 else (bearing + 180) % 360) for h in levels[1:]]
    data, rows, has_sd = {}, [], rng.random() < 0.85
    for k, (h, b) in enumerate(booms):
        v = u * (h / top) ** alpha * _shadow(wd, b, depth) * rng.normal(1, 0.012) * (1 + rng.uniform(0.004, 0.012) * rng.standard_normal(n))
        low = 1 - h / top                                          # 0 at the top of the mast
        v *= np.exp(-low * (rng.uniform(0.5, 1.3) * calm + rng.uniform(0.02, 0.1) * _ar1(n, 0.7, rng)))
        v += 0.05 * rng.standard_normal(n)
        v = np.where(v < offset + 0.1, offset, v)
        name = f"WS_{h:g}_{'AB'[k]}" if len(booms) > 1 and booms[0][0] == booms[1][0] == h else f"WS_{h:g}"
        data[name] = v
        if has_sd:
            data[name + "_SD"] = np.where(v <= offset, 0, v * ti * (top / h) ** 0.2 * rng.normal(1, 0.05, n))
        rows.append({"kind": "WS", "column": name, "height_m": h, "bearing_deg": b, "offset": offset})
    for h in (top - 2, top * 0.6)[:rng.integers(1, 3)]:
        name = f"WD_{h:g}"
        veer = rng.uniform(-15, 15) * night * (top - h) / top
        veer = veer + 60 * rng.uniform(-0.3, 1) * calm * (top - h) / top + rng.uniform(1, 4) * _ar1(n, 0.99, rng)
        data[name] = (wd + rng.normal(0, 6) + veer + np.clip(12 / (u + 0.5), 1, 25) * 0.4 * rng.standard_normal(n)) % 360
        rows.append({"kind": "WD", "column": name, "height_m": h, "bearing_deg": b, "offset": 0.0})
    df = pd.DataFrame(data, index=idx).round(3)
    if rng.random() < 0.5:                                         # a logger outage
        i = rng.integers(0, n - 5 * DAY)
        df.iloc[i:i + rng.integers(20, 4 * DAY)] = np.nan
    return df, pd.DataFrame(rows)


# ---------------------------------------------------------------- faults
# each returns (new values, truth) for the slice it is given; truth is 1 faulty, 0 fine, -1 too close to call

def _factor(v, f, offset):
    """The cup turns too slowly by factor f. Under 3 % nobody could tell, so those readings are not used as examples."""
    truth = np.where(f < 0.94, 1, np.where(f < 0.985, -1, 0))
    return np.where(v * f < offset + 0.1, offset, v * f), np.where(v < 1.5, np.where(truth == 1, -1, truth), truth)


def dead(v, offset, rng):
    return np.full(len(v), offset), np.ones(len(v))


def stuck(v, offset, rng):
    return np.full(len(v), v[0]), np.ones(len(v))


def intermittent(v, offset, rng):
    """A bad cable or worn cup: spells of no signal, spells reading low, and good spells in between."""
    level = _ar1(len(v), rng.uniform(0.95, 0.995), rng) + np.linspace(rng.uniform(-1.5, 0), rng.uniform(0, 1.5), len(v))
    f = np.where(level > 0.6, 0.0, np.clip(1 - rng.uniform(0.6, 1.4) * np.clip(level + 0.3, 0, None), 0, 1))
    return _factor(v, f, offset)


def slowing(v, offset, rng):
    return _factor(v, np.linspace(1, rng.uniform(0.6, 0.92), len(v)), offset)


def step(v, offset, rng):
    f = rng.choice([rng.uniform(0.5, 0.93), rng.uniform(1.07, 1.3)])
    out, truth = _factor(v, np.full(len(v), min(f, 1.0)), offset)
    return (out, truth) if f < 1 else (v * f, np.where(v < 1.5, -1, 1))


def erratic(v, offset, rng):
    hit = rng.random(len(v)) < rng.uniform(0.2, 0.7)
    out = np.where(hit, v * rng.uniform(0, 2.2, len(v)), v)
    far = np.abs(out - v) > np.maximum(1.0, 0.2 * v)
    return out, np.where(far, 1, np.where(hit, -1, 0))


def spikes(v, offset, rng):
    hit = rng.random(len(v)) < 0.01
    return np.where(hit, v + rng.uniform(6, 25, len(v)), v), hit.astype(float)


def vane_turned(v, offset, rng):
    return (v + rng.choice([-1, 1]) * rng.uniform(20, 180)) % 360, np.ones(len(v))


def vane_erratic(v, offset, rng):
    hit = rng.random(len(v)) < rng.uniform(0.3, 0.9)
    out = np.where(hit, rng.uniform(0, 360, len(v)), v)
    far = np.abs((out - v + 180) % 360 - 180) > 30
    return out, np.where(far, 1, np.where(hit, -1, 0))


WS_FAULTS = {dead: (0.3, 25), stuck: (0.2, 8), intermittent: (5, 60), slowing: (20, 70), step: (3, 50), erratic: (0.5, 15), spikes: (3, 30)}
WD_FAULTS = {stuck: (0.3, 15), vane_turned: (2, 50), vane_erratic: (0.3, 15)}       # days, shortest and longest


def plant(df: pd.DataFrame, sensors: pd.DataFrame, rng, skip: tuple = ()) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """(data with faults, truth per reading, list of planted faults). About one sensor in three is left healthy.

    df can be a made-up mast or a healthy stretch of a real one. skip: names of faults to leave out.
    """
    df, sensors = df.copy(), sensors[sensors["kind"].isin(["WS", "WD"]) & sensors["column"].isin(df.columns)]
    truth = pd.DataFrame(0, index=df.index, columns=list(sensors["column"]), dtype=int)
    planted = []
    for r in sensors.itertuples():
        faults = {k: v for k, v in (WS_FAULTS if r.kind == "WS" else WD_FAULTS).items() if k.__name__ not in skip}
        offset = getattr(r, "offset", np.nan)
        offset = float(offset) if pd.notna(offset) else float(min(df[r.column].min(), 0.4))
        for _ in range(rng.integers(0, 3)):
            kind = list(faults)[rng.integers(len(faults))]
            lo, hi = faults[kind]
            m = min(int(np.exp(rng.uniform(np.log(lo), np.log(hi))) * DAY), len(df) // 2)
            i = int(rng.integers(0, len(df) - m))
            if (truth[r.column].iloc[i:i + m] != 0).any():         # one fault at a time per sensor
                continue
            v = df[r.column].to_numpy(copy=True)
            new, t = kind(np.nan_to_num(v[i:i + m], nan=1.0), offset, rng)
            ratio = new / np.maximum(v[i:i + m], 0.3)
            df.iloc[i:i + m, df.columns.get_loc(r.column)] = np.where(np.isnan(v[i:i + m]), np.nan, np.round(new, 3))
            truth.iloc[i:i + m, truth.columns.get_loc(r.column)] = t.astype(int)
            sd = r.column + "_SD"
            if sd in df:
                s = df[sd].to_numpy(copy=True)
                s[i:i + m] = 0 if kind is stuck else np.where(new <= offset, 0, s[i:i + m] * np.clip(ratio, 0, 2))
                df[sd] = s
            planted.append({"column": r.column, "fault": kind.__name__, "start": df.index[i], "end": df.index[i + m - 1]})
    return df, truth.where(df[truth.columns].notna(), -1), planted


def mast(seed: int, skip: tuple = ()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    """(data, sensors, truth per reading, list of planted faults) of one made-up mast."""
    rng = np.random.default_rng(seed)
    df, sensors = healthy(rng)
    df, truth, planted = plant(df, sensors, rng, skip)
    return df, sensors, truth, planted
