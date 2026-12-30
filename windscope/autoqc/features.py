"""What the model looks at for each reading.

The main idea: predict what a sensor should read from the other sensors on the same mast, then measure how far off it is.
Every number is relative (a fraction of the expected speed, a share of the last day), so a model trained on one mast can
be used on another with different heights and winds.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..ingest.merge import shadowed

HOUR, DAY, FORTNIGHT = pd.Timedelta("1h"), pd.Timedelta("1D"), pd.Timedelta("14D")
WS_FEATURES = ["error_ms", "error_rel", "error_rel_3h", "error_rel_1d", "error_rel_14d", "scatter_1d", "more_wrong_than_others",
               "neighbours_disagree", "neighbours", "no_signal", "no_signal_3h", "no_signal_1d", "no_signal_14d", "same_value_run", "turbulence_ratio", "jump",
               "expected_ms", "in_mast_shadow", "height_gap", "night"]
WD_FEATURES = ["error_deg", "error_deg_3h", "error_deg_1d", "error_deg_14d", "more_wrong_than_others", "scatter_1d", "neighbours", "same_value_run", "jump", "expected_ms"]


def turn(a, b):
    """Signed angle from b to a, -180 to 180."""
    return (a - b + 180) % 360 - 180


def _steps(index, span) -> int:
    return max(int(span / index.to_series().diff().mode().iloc[0]), 1)


def _roll(s: pd.Series, span, how="median") -> pd.Series:
    """Centred rolling statistic. Two-week windows use hourly values, which is much faster and as good."""
    if span >= FORTNIGHT:
        h = getattr(s.resample("1h").mean().rolling(int(span / HOUR), center=True, min_periods=24), how)()
        return h.reindex(s.index, method="ffill")
    return getattr(s.rolling(_steps(s.index, span) + 1, center=True, min_periods=1), how)()


def usual_turn(d: pd.Series, span, min_periods: int = 1) -> pd.Series:
    """Centred rolling median of an angle. A plain median fails near 180, where +179 and -179 are almost the same angle."""
    if span >= FORTNIGHT:
        a, n, back = _hourly_angle(d), int(span / HOUR), d.index
        return _angle_median(a, n, 24).reindex(back, method="ffill")
    return _angle_median(d, _steps(d.index, span) + 1, min_periods)


def _hourly_angle(d):
    a = np.radians(d)
    return np.degrees(np.arctan2(np.sin(a).resample("1h").mean(), np.cos(a).resample("1h").mean()))


def _angle_median(d, n, min_periods):
    a = np.radians(d)
    mean = [f(a).rolling(n, center=True, min_periods=min_periods).mean() for f in (np.sin, np.cos)]
    mean = np.degrees(np.arctan2(*mean))
    return turn(mean + turn(d, mean).rolling(n, center=True, min_periods=min_periods).median(), 0)


def run_length(s: pd.Series) -> pd.Series:
    """How many records in a row have exactly this value."""
    v = s.dropna()
    return v.groupby(v.diff().ne(0).cumsum()).transform("size").reindex(s.index).astype(float)


def _median(frames: list[pd.Series], index) -> pd.Series:
    if not frames:
        return pd.Series(np.nan, index=index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # records where every sensor is missing
        return pd.Series(np.nanmedian(np.column_stack(frames), axis=1), index=index)


class Mast:
    """Shared preparation, then features(column) for each sensor.

    trusted: the data with readings already known to be bad removed. Neighbours are taken from it, so that one failing
    sensor does not make a healthy one look wrong.
    """

    def __init__(self, data: pd.DataFrame, sensors: pd.DataFrame, trusted: pd.DataFrame | None = None):
        s = sensors.dropna(subset=["column"]).drop_duplicates("column").set_index("column")
        self.sensors = s[s.index.isin(data.columns)]
        self.data = data
        self.ws = [c for c in self.sensors.index if self.sensors["kind"][c] == "WS"]
        self.wd = [c for c in self.sensors.index if self.sensors["kind"][c] == "WD"]
        self.trusted = (data if trusted is None else trusted).copy()
        self.silent = {c: self._no_signal(c) for c in self.ws}
        for c in self.ws:                                           # zero signal, or one value repeated, is never a good neighbour
            stuck = (run_length(data[c]) >= 6) & (data[c] > 0.5)
            self.trusted.loc[self.silent[c] | stuck, c] = np.nan
        for c in self.wd:
            self.trusted.loc[run_length(data[c]) >= 18, c] = np.nan
        self.direction = self._direction()
        hour = data.index.hour
        self.night = pd.Series(np.where((hour >= 7) & (hour < 18), 0, 1), index=data.index)
        self._expected = {c: self._expect_ws(c) for c in self.ws}
        self.site_ws = _median([self.trusted[c] for c in self.ws], data.index)
        self._expected |= {c: self._expect_wd(c) for c in self.wd}
        self._day_error = {c: (usual_turn if c in self.wd else _roll)(self._error(c), DAY).abs() for c in self.ws + self.wd}

    def _error(self, c) -> pd.Series:
        """How far off the sensor is in useful winds: a fraction for speed, degrees for direction."""
        exp = self._expected[c][0]
        if c in self.wd:
            return turn(self.data[c], exp).where(self.site_ws > 2.5)
        return ((self.data[c] - exp) / exp.clip(lower=3)).where(exp > 2.5)

    def _blame(self, c) -> pd.Series:
        """A faulty sensor also shifts what we expect from its neighbours, but less than it is off itself. Above 0: this one
        is the most wrong of its kind over the day."""
        others = [self._day_error[o].where(self.trusted[o].notna()) for o in (self.ws if c in self.ws else self.wd) if o != c]
        return self._day_error[c] - pd.concat(others, axis=1).max(axis=1) if others else pd.Series(np.nan, index=self.data.index)

    def _no_signal(self, c) -> pd.Series:
        v = self.data[c]
        off = pd.to_numeric(self.sensors.get("offset", pd.Series(dtype=float)).get(c), errors="coerce")
        off = v.min() if pd.isna(off) else off                      # without a header, the lowest value is the no-signal value
        return (v - off).abs() <= 0.002 if pd.notna(off) and off < 1 else pd.Series(False, index=v.index)

    def _direction(self) -> pd.Series:
        """Average of the vanes after lining them up with the first one."""
        if not self.wd:
            return pd.Series(np.nan, index=self.data.index)
        first = self.trusted[self.wd[0]]
        parts = [first]
        for c in self.wd[1:]:
            lag = turn(self.trusted[c], first).median()
            parts.append((self.trusted[c] - (0 if pd.isna(lag) else lag)) % 360)
        a = np.radians(np.column_stack(parts))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.degrees(np.arctan2(np.nanmean(np.sin(a), axis=1), np.nanmean(np.cos(a), axis=1))) % 360
        return pd.Series(out, index=self.data.index)

    def _expect_ws(self, c) -> tuple[pd.Series, pd.Series, pd.Series]:
        """(expected speed, how much the neighbours disagree, how many neighbours).

        For each neighbour: learn the usual ratio between the two sensors for 12 wind directions, day and night, and apply it.
        The expected speed is the median over the neighbours.
        """
        h, own = self.sensors["height_m"][c], self.trusted[c]
        group = [self.direction.floordiv(30).fillna(-1), self.night]
        est = []
        for o in self.ws:
            if o == c:
                continue
            other = self.trusted[o]
            q = np.log(own.where(own > 0.6) / other).where(other > 3)
            shear = np.log(h / self.sensors["height_m"][o])
            limits = sorted((-0.1 * shear, 0.6 * shear))            # what wind shear can explain; stops a long fault becoming 'usual'
            usual = np.clip(q.median() if q.notna().sum() > 200 else 0.2 * shear, limits[0] - 0.06, limits[1] + 0.06)
            g = q.groupby(group)
            by_dir = g.transform("median").where(g.transform("count") > 60).fillna(usual).clip(usual - 0.35, usual + 0.2)
            est.append(other * np.exp(by_dir))
        exp = _median(est, own.index)
        spread = _median([(e - exp).abs() / exp.clip(lower=3) for e in est], own.index) if est else exp
        n = pd.concat(est, axis=1).notna().sum(axis=1).astype(float) if est else pd.Series(0.0, index=own.index)
        return exp, spread, n

    def expected(self, c) -> pd.Series:
        return self._expected[c][0]

    def _expect_wd(self, c):
        others = [o for o in self.wd if o != c]
        est = []
        for o in others:
            d = turn(self.trusted[c], self.trusted[o])
            a = np.radians(d.where(self.site_ws > 3).dropna())
            centre = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) if len(a) > 200 else 0.0
            lag = centre + turn(d.where(self.site_ws > 3), centre).median() if len(a) > 200 else 0.0
            est.append((self.trusted[o] + lag) % 360)
        if not est:
            return pd.Series(np.nan, index=self.data.index), 0
        err = _median([turn(self.data[c], e) for e in est], self.data.index)
        return (self.data[c] - err) % 360, len(est)

    def features(self, c) -> pd.DataFrame:
        return self._ws_features(c) if c in self.ws else self._wd_features(c)

    def _ws_features(self, c) -> pd.DataFrame:
        v = self.data[c]
        exp, spread, n = self._expected[c]
        err = v - exp
        rel = err / exp.clip(lower=3)
        windy = rel.where(exp > 2.5)
        silent = (self.silent[c] & ~(exp < 2)).astype(float).where(v.notna())     # reading zero in a calm is fine
        f = {"error_ms": err, "error_rel": rel, "error_rel_3h": _roll(windy, 3 * HOUR), "error_rel_1d": _roll(windy, DAY),
             "error_rel_14d": _roll(windy, FORTNIGHT)}
        f["scatter_1d"] = _roll((windy - f["error_rel_1d"]).abs(), DAY, "mean")
        f["more_wrong_than_others"] = self._blame(c)
        f["neighbours_disagree"], f["neighbours"] = spread, n
        f["no_signal"] = silent
        for k, span in (("3h", 3 * HOUR), ("1d", DAY), ("14d", FORTNIGHT)):
            f[f"no_signal_{k}"] = _roll(silent, span, "mean")
        f["same_value_run"] = np.log1p(run_length(v).where(~self.silent[c], 0)).clip(upper=5)
        f["turbulence_ratio"] = self._turbulence(c)
        near = _roll(v, 2 * HOUR)
        f["jump"] = ((v - near) - (exp - _roll(exp, 2 * HOUR))) / exp.clip(lower=3)
        f["expected_ms"] = exp
        bearing = self.sensors["bearing_deg"].get(c) if "bearing_deg" in self.sensors else None
        f["in_mast_shadow"] = (shadowed(self.direction, bearing).astype(float).where(self.direction.notna())
                               if pd.notna(bearing) else np.nan)
        gaps = [abs(np.log(self.sensors["height_m"][c] / self.sensors["height_m"][o])) for o in self.ws if o != c]
        f["height_gap"] = min(gaps) if gaps else np.nan            # far from the next sensor, larger differences are normal
        f["night"] = self.night
        return pd.DataFrame(f, index=v.index)[WS_FEATURES].astype("float32")

    def _turbulence(self, c):
        """Turbulence intensity compared with the other sensors."""
        ti = {o: self.data[o + "_SD"] / self.data[o].clip(lower=1) for o in self.ws if o + "_SD" in self.data}
        if c not in ti or len(ti) < 2:
            return np.nan
        others = _median([t.where(self.trusted[o].notna()) for o, t in ti.items() if o != c], self.data.index)
        return (ti[c] / others.clip(lower=0.02)).clip(upper=10)

    def _wd_features(self, c) -> pd.DataFrame:
        v = self.data[c]
        exp, n = self._expected[c]
        err = turn(v, exp)
        windy = err.where(self.site_ws > 2.5)
        f = {"error_deg": err.abs(), "error_deg_3h": usual_turn(windy, 3 * HOUR).abs(), "error_deg_1d": usual_turn(windy, DAY).abs(),
             "error_deg_14d": usual_turn(windy, FORTNIGHT).abs(), "neighbours": float(n)}
        f["more_wrong_than_others"] = self._blame(c)
        f["scatter_1d"] = _roll(windy.abs(), DAY, "mean")
        f["same_value_run"] = np.log1p(run_length(v)).clip(upper=6)
        f["jump"] = (turn(v, v.shift(1)).abs() + turn(v, v.shift(-1)).abs()) / 2
        f["expected_ms"] = self.site_ws
        return pd.DataFrame(f, index=v.index)[WD_FEATURES].astype("float32")
