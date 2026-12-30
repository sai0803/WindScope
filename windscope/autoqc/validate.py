"""Automatic validation: raw mast in, validated mast out, with a reason for everything that was removed.

    result = validate(raw, sensors)
    result.clean          # validated data
    result.log()          # what was removed, when and why
    result.doubtful       # the few long periods that are not clear; each already has a suggested answer

Three layers decide, simplest first:
1. Rules (qc.py) catch what is certainly wrong: no signal, stuck, impossible values, spikes.
2. The model (model.py) catches what rules miss, such as a cup that still turns but reads low.
3. Long periods where the model is not sure become 'doubtful'. The AI (review.py) or the engineer settles them. Until then
   the suggestion is used, so the files are always complete.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import qc
from .features import turn, usual_turn
from .model import predict

SURE, LIKELY, POSSIBLE = 0.90, 0.50, 0.35       # probability of a fault; how they were chosen is in docs/AUTO_VALIDATION.md
VANE_SURE = 0.95                                # two vanes rarely show which of them is wrong, so be stricter
DOUBT_HOURS = 24.0                              # shorter doubts are settled by the model alone
VANES_APART = 15.0                              # degrees between two vanes, on top of their usual difference
SHADOW_CLEAR = 1.3                              # one vane must fit the anemometers this much worse to be called the wrong one
DAY = pd.Timedelta("1D")
CAUSES = {"no_signal": "no signal", "comes_and_goes": "signal comes and goes", "stuck": "stuck on one value",
          "impossible": "impossible values", "spikes": "short spikes", "low": "reads too low", "high": "reads too high", "erratic": "erratic",
          "direction": "direction does not match the other vane", "rest": "good-looking readings from a failing sensor"}


@dataclass
class Period:
    id: int
    channel: str
    start: pd.Timestamp
    end: pd.Timestamp                 # time of the first record after the period
    hours: float                      # hours of readings affected, which can be less than end - start
    cause: str
    reason: str
    evidence: dict
    doubtful: bool = False
    remove: bool = True               # for a doubtful period: the suggestion, then the decision
    decided_by: str = "rules"         # rules, model, suggestion, AI or you
    note: str = ""
    mask: pd.Series | None = field(default=None, repr=False)


def _runs(mask: pd.Series, max_gap=pd.Timedelta(0)) -> list[pd.DatetimeIndex]:
    """Records where mask is True, split into groups that lie more than max_gap apart."""
    t = mask.index[mask.to_numpy()]
    if not len(t):
        return []
    step = mask.index[1] - mask.index[0]
    cut = np.flatnonzero(np.diff(t) > max(step, max_gap + step)) + 1
    return [t[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)])]


def _grow(sure: pd.Series, likely: pd.Series) -> pd.Series:
    """Start at the sure readings and take the likely ones that touch them."""
    likely = likely | sure
    run = (likely != likely.shift()).cumsum()
    return likely & sure.groupby(run).transform("any")


def _fill(mask: pd.Series, records: int) -> pd.Series:
    """Also remove good-looking stretches of at most this many records that lie between two removed ones."""
    run = (mask != mask.shift()).cumsum()
    size = mask.groupby(run).transform("size")
    inside = (run > run.iloc[0]) & (run < run.iloc[-1])
    return mask | (~mask & (size <= records) & inside)


def _num(x, d=1):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


class Validation:
    def __init__(self, raw, sensors, models=None, config: qc.QCConfig | None = None):
        self.raw, self.sensors = raw, sensors
        self.step_h = (raw.index[1] - raw.index[0]) / pd.Timedelta("1h")
        self.periods: list[Period] = []
        rules = qc.run_qc(raw, config, sensors=sensors)
        # the old height check blames both sensors when only one is wrong; the model works out which one
        self.rules = rules[[c for c in rules if not c.endswith("|vertical")]]
        self.probability, self.mast = predict(raw, sensors, models)
        self._maybe: dict[str, pd.Series] = {}
        self._removed: dict[str, pd.Series] = {}
        for c in raw.columns:
            if not c.endswith("_SD"):
                self._removed[c] = self._judge(c)
        self._shadow_says: dict[str, pd.Index] = {}                 # periods where the anemometers show which vane is wrong
        self._vanes()
        for c in self._removed:
            self._describe(c)
        self.periods.sort(key=lambda p: (not p.doubtful, p.start))
        for i, p in enumerate(self.periods, 1):
            p.id = i

    # ---------------------------------------------------------------- deciding
    def _rule(self, c, *checks) -> pd.Series:
        cols = [f"{c}|{k}" for k in checks or ("range", "offset", "flatline", "spike", "manual") if f"{c}|{k}" in self.rules]
        return self.rules[cols].any(axis=1)

    def _judge(self, c) -> pd.Series:
        bad = self._rule(c)
        if c not in self.probability:                              # temperature, pressure, humidity: rules only
            return bad
        p = self.probability[c].fillna(0)
        if c.startswith("WD_") and len(self.mast.wd) == 2:
            p = p.where(~self._turned(c), 0)                       # left for _vanes(): the pair cannot show which one turned
        removed = _grow(bad | (p >= (VANE_SURE if c.startswith("WD_") else SURE)), p >= LIKELY)
        removed = _fill(removed, round(1 / self.step_h)) & self.raw[c].notna()
        maybe = (p >= POSSIBLE) & ~removed
        off = turn(self.raw[c], self.mast.expected(c)).abs() if c.startswith("WD_") else None
        for run in _runs(maybe, DAY):
            if off is not None and off.loc[run].median() < VANES_APART:            # a few degrees is normal turning with height
                maybe.loc[run] = False
            elif len(run) * self.step_h < DOUBT_HOURS:               # too short to bother anyone: go with the model
                removed.loc[run] |= p.loc[run] >= LIKELY
                maybe.loc[run] = False
        self._maybe[c] = maybe
        return removed

    def _turned(self, c) -> pd.Series:
        """The vane follows the wind smoothly but points somewhere else, unlike a stuck or jumping vane."""
        n = round(24 / self.step_h)
        d = turn(self.raw[c], self.mast.expected(c)).where(self.mast.site_ws > 2.5)
        level = usual_turn(d, DAY, 12)
        return (level.abs() > VANES_APART) & (turn(d, level).abs().rolling(n, center=True, min_periods=12).mean() < VANES_APART) & ~self._rule(c)

    def _vanes(self):
        """Two vanes that disagree for a day or more: one is wrong, but the pair alone cannot say which. The
        anemometers often can (_misfit); if not, ask about the likelier."""
        wd = self.mast.wd
        for i, a in enumerate(wd):
            for b in wd[i + 1:]:
                d = turn(self.raw[a], self.raw[b]).where(~self._removed[a] & ~self._removed[b] & (self.mast.site_ws > 2.5))
                usual = d.median()
                if pd.isna(usual):
                    continue
                apart = usual_turn(turn(d, usual), DAY, 12).abs() > VANES_APART
                apart &= ~self._removed[a] & ~self._removed[b]
                for run in _runs(apart, 3 * DAY):
                    if len(run) * self.step_h < DOUBT_HOURS:
                        continue
                    pa, pb = self.probability[a].loc[run].mean(), self.probability[b].loc[run].mean()
                    ea, eb = self._misfit(a, run), self._misfit(b, run)
                    seen = ea is not None and eb is not None and max(ea, eb) > SHADOW_CLEAR * min(ea, eb)
                    worse, other = (a, b) if (ea > eb if seen else pa >= pb) else (b, a)
                    self._maybe[worse].loc[run] = not seen
                    self._maybe[other].loc[run] = False
                    if seen:                                       # no question needed
                        self._removed[worse].loc[run] = True
                        self._shadow_says[worse] = self._shadow_says.get(worse, pd.DatetimeIndex([])).union(run)

    def _misfit(self, vane, run) -> float | None:
        """Does this vane still fit the anemometers? The mast shades each boom from one direction, so the ratio of two booms
        depends on the direction. Learn that from the rest of the record; a vane that turned no longer predicts the ratio."""
        m, errors = self.mast, []
        sector = (self.raw[vane] // 10).where(m.site_ws > 4)
        usual = pd.Series(True, index=sector.index)
        usual.loc[run] = False
        usual &= ~self._removed[vane]
        for i, a in enumerate(m.ws):
            for b in m.ws[i + 1:]:
                q = np.log(m.trusted[a].where(~self._removed[a]) / m.trusted[b].where(~self._removed[b])).where(m.site_ws > 4)
                g = q[usual].groupby(sector[usual])
                curve = g.median()[g.count() > 30]
                e = (q.loc[run] - sector.loc[run].map(curve)).abs()
                if e.notna().sum() > 60 and curve.std() > 0.01:
                    errors.append(e.median())
        return float(np.mean(errors)) if errors else None

    # ---------------------------------------------------------------- explaining
    def _describe(self, c):
        removed, maybe = self._removed[c], self._maybe.get(c)
        failing = []
        if c in self.probability:
            for run in _runs(removed, 3 * DAY):                    # a sensor that fails again and again for a week or more
                a, b = run[0], run[-1]
                share = len(run) / max(self.raw[c].loc[a:b].notna().sum(), 1)
                if b - a >= 7 * DAY and 0.3 <= share < 0.97:
                    failing.append((a, b, share))
        for a, b, share in failing:
            rest = ~removed & self.raw[c].notna() & (removed.index >= a) & (removed.index <= b)
            maybe &= ~rest
            self._add(c, rest, "rest", doubtful=True, remove=share >= 0.5, share=share)
        for run in _runs(removed, DAY):
            m = pd.Series(False, index=removed.index)
            m.loc[run] = True
            self._add(c, m, self._cause(c, m))
        if maybe is not None:
            for run in _runs(maybe, 3 * DAY):
                m = pd.Series(False, index=removed.index)
                m.loc[run] = True
                p = self.probability[c].loc[run].mean()
                cause = "direction" if c.startswith("WD_") else self._cause(c, m)
                self._add(c, m, cause, doubtful=True, remove=bool(p >= LIKELY))

    def _cause(self, c, m) -> str:
        n = m.sum()
        share = {k: (self._rule(c, k) & m).sum() / n for k in ("offset", "flatline", "range", "spike")}
        if share["offset"] > 0.8:
            return "no_signal"
        if share["flatline"] > 0.5:
            return "stuck"
        if share["offset"] > 0.1:
            return "comes_and_goes"
        if share["range"] > 0.3:
            return "impossible"
        if share["spike"] > 0.3 or (n <= 3 and not c.startswith("WD_")):
            return "spikes"
        if c.startswith("WD_"):
            return "direction"
        e = self._error(c)[m]
        if e.abs().median() > 0.04 and (np.sign(e) == np.sign(e.median())).mean() > 0.8:
            return "low" if e.median() < 0 else "high"
        return "erratic"

    def _error(self, c) -> pd.Series:
        exp = self.mast.expected(c)
        return ((self.raw[c] - exp) / exp).where(exp > 2.5)

    def _evidence(self, c, m) -> dict:
        n, t = m.sum(), m.index[m.to_numpy()]
        out = {"hours": _num(n * self.step_h), "days_from_start_to_end": _num((t[-1] - t[0]) / DAY),
               "month": t[0].strftime("%B")}
        if c not in self.probability:
            return out
        out["fault_probability_pct"] = _num(self.probability[c][m].mean() * 100, 0)
        others = [o for o in (self.mast.ws if c in self.mast.ws else self.mast.wd) if o != c]
        out["other_sensors_compared"] = len(others)
        around = lambda x, a, b: _num(x.loc[a:b].median() * (100 if c in self.mast.ws else 1))
        if c in self.mast.ws:
            out["no_signal_pct_of_readings"] = _num(self._rule(c, "offset")[m].mean() * 100, 0)
            if others:
                e = self._error(c)
                out["error_vs_other_sensors_pct"] = _num(e[m].median() * 100)
                out["error_in_the_30_days_before_pct"] = around(e, t[0] - 30 * DAY, t[0] - DAY)
                out["error_in_the_30_days_after_pct"] = around(e, t[-1] + DAY, t[-1] + 30 * DAY)
                out["other_sensors_disagree_by_pct"] = _num(self.mast._expected[c][1][m].median() * 100)
                out["expected_wind_speed_ms"] = _num(self.mast.expected(c)[m].mean())
        elif others:
            e = turn(self.raw[c], self.mast.expected(c)).where(self.mast.site_ws > 2.5)
            out["error_vs_other_vanes_deg"] = _num(e[m].median(), 0)
            out["error_in_the_30_days_before_deg"] = around(e, t[0] - 30 * DAY, t[0] - DAY)
            out["error_in_the_30_days_after_deg"] = around(e, t[-1] + DAY, t[-1] + 30 * DAY)
        return out

    def _add(self, c, m, cause, doubtful=False, remove=True, share=None):
        if not m.any():
            return
        t = m.index[m.to_numpy()]
        ev = self._evidence(c, m)
        if share is not None:
            ev["pct_of_readings_already_removed_in_this_span"] = _num(share * 100, 0)
        reason = _reason(cause, ev)
        if cause == "direction" and len(t.intersection(self._shadow_says.get(c, pd.DatetimeIndex([])))) > len(t) / 2:
            reason += " The anemometers, which the mast shades from known directions, agree with the other vane."
        by_rule = (self._rule(c) & m).sum() / m.sum() >= 0.5
        self.periods.append(Period(0, c, t[0], t[-1] + (m.index[1] - m.index[0]), float(m.sum() * self.step_h), cause, reason, ev,
                                   doubtful, remove, "suggestion" if doubtful else "rules" if by_rule else "model", mask=m))

    # ---------------------------------------------------------------- results
    @property
    def doubtful(self) -> list[Period]:
        return [p for p in self.periods if p.doubtful]

    def decide(self, period_id: int, remove: bool, by: str = "you", note: str = ""):
        p = next(p for p in self.doubtful if p.id == period_id)
        p.remove, p.decided_by, p.note = bool(remove), by, note

    @property
    def flags(self) -> pd.DataFrame:
        """In the form of qc.run_qc, so the QC log, the report and the exports work as before."""
        out = {k: self.rules[k] & (self._removed[k.split("|")[0]] | k.endswith("|missing"))
               for k in self.rules if k.split("|")[0] in self._removed}
        for c, removed in self._removed.items():
            extra = removed & ~self._rule(c)
            if c in self.probability:
                out[f"{c}|model"] = extra
                review = pd.Series(False, index=removed.index)
                for p in self.doubtful:
                    if p.channel == c and p.remove:
                        review |= p.mask
                out[f"{c}|doubtful"] = review
            if c + "_SD" in self.raw:                              # the deviation of a removed reading means nothing
                gone = removed | out.get(f"{c}|doubtful", False)
                out[f"{c}_SD|with mean"] = gone
        return pd.DataFrame(out, index=self.raw.index)

    @property
    def clean(self) -> pd.DataFrame:
        return qc.apply_flags(self.raw, self.flags)

    def recovery(self) -> pd.DataFrame:
        r = qc.recovery(self.raw, self.clean)
        return r[[not c.endswith("_SD") for c in r.index]]

    def log(self) -> pd.DataFrame:
        return pd.DataFrame([{"channel": p.channel, "start": p.start, "end": p.end, "hours": round(p.hours, 1), "problem": CAUSES[p.cause],
                              "result": "removed" if p.remove else "kept", "decided_by": p.decided_by, "reason": p.note or p.reason}
                             for p in sorted(self.periods, key=lambda p: p.start)],
                            columns=["channel", "start", "end", "hours", "problem", "result", "decided_by", "reason"])


def _reason(cause, ev) -> str:
    """The reason in words, from the evidence only."""
    e = ev.get("error_vs_other_sensors_pct")
    side = "" if e is None else f" It reads {abs(e):g} % {'below' if e < 0 else 'above'} what the other anemometers imply."
    if cause == "rest":
        return (f"The sensor failed again and again here: {ev['pct_of_readings_already_removed_in_this_span']:g} % of its readings were "
                f"already removed. These are the readings in between.{side}")
    if cause == "direction":
        d = ev.get("error_vs_other_vanes_deg")
        return "The direction jumps about." if d is None else f"It points {abs(d):g} deg away from its usual difference to the other vane."
    text = {"no_signal": "The logger recorded no signal while the rest of the mast was working.",
            "comes_and_goes": f"No signal in {ev.get('no_signal_pct_of_readings') or 0:g} % of these readings.{side}",
            "stuck": "The same value repeats.", "impossible": "The values are outside what this sensor can measure.",
            "spikes": "Single readings jump away from the rest of the mast.", "low": side.strip(), "high": side.strip(),
            "erratic": "The readings jump about while the other sensors stay steady."}
    return text[cause]


def validate(raw: pd.DataFrame, sensors: pd.DataFrame, models: dict | None = None, config: qc.QCConfig | None = None) -> Validation:
    return Validation(raw, sensors, models, config)
