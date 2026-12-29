"""What the agent works on, the tools it may call, and the approval rules.

The rule that matters: the agent can look at anything and propose anything, but it cannot change data or assumptions.
Only answer(), which the app calls with the engineer's choice, does that. Files cannot be produced until the
questions that need an engineer have an answer. These rules are Python checks, not requests in a prompt, so a
confused model (or an instruction hidden in an input file) cannot get around them.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd

from .. import io as wio, qc
from ..export import windpro
from ..eya import cascade, excel, qa
from ..ingest import merge
from . import diagnostics

ASK_HOURS = 24.0         # shorter faults are removed by QC and logged, without a question


@dataclass
class Decision:
    id: int
    issue: str
    target: str                       # channel, turbine or assumption the question is about
    reason: str
    options: dict                     # key -> what happens if chosen
    recommended: str
    start: str | None = None
    end: str | None = None
    other: str | None = None          # second channel for swapped heights, or the time zone that fits
    values: dict | None = None        # numbers the engineer may edit (losses, uncertainty, vane correction)
    choice: str | None = None
    note: str = ""
    unverified_numbers: list = field(default_factory=list)

    @property
    def open(self) -> bool:
        return self.choice is None


class ToolError(ValueError):
    """A refused or malformed call. The message goes back to the agent so it can correct itself."""


def _spec(name, description, properties=None, required=()):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties or {}, "required": list(required)}}


class Workspace:
    """Shared by both jobs: open questions, produced files, tool dispatch."""

    issues: dict = {}

    def __init__(self):
        self.decisions: list[Decision] = []
        self.files: dict[str, bytes] = {}
        self.refused: list[str] = []            # times the approval rules stopped a tool

    # ---- tools
    def specs(self) -> list[dict]:
        raise NotImplementedError

    def call(self, name: str, args: dict):
        if name not in {t["name"] for t in self.specs()}:
            raise ToolError(f"unknown tool {name}")
        return getattr(self, name)(**args)

    def _refuse(self, why: str):
        self.refused.append(why)
        raise ToolError(why)

    # ---- approvals
    def open_decisions(self) -> list[Decision]:
        return [d for d in self.decisions if d.open]

    def decided(self, issue: str, target: str | None = None) -> Decision | None:
        for d in reversed(self.decisions):
            if d.issue == issue and not d.open and (target is None or target in d.target):
                return d
        return None

    def answer(self, decision_id: int, choice: str, note: str = "", values: dict | None = None) -> dict:
        """Record the engineer's choice and apply it. Called by the app, never by the agent."""
        d = next((x for x in self.decisions if x.id == decision_id), None)
        if d is None or not d.open:
            raise ValueError("no open question with this number")
        if choice not in d.options:
            raise ValueError(f"choose one of {list(d.options)}")
        if values is not None:
            d.values = {k: float(v) for k, v in values.items()}
        d.choice, d.note = choice, note.strip()
        self.files.clear()                       # anything built before this answer is out of date
        self._apply(d)
        out = {"about": d.target, "engineer_chose": choice, "effect": d.options[choice]}
        if d.values:
            out["values"] = d.values
        if d.note:
            out["engineer_note"] = d.note
        return out

    def _apply(self, d: Decision):
        pass

    def _question(self, issue, target, reason, recommend, **kw) -> Decision:
        if issue not in self.issues:
            raise ToolError(f"issue must be one of {list(self.issues)}")
        options = dict(self.issues[issue])
        if recommend not in options:
            raise ToolError(f"for {issue}, recommend must be one of {list(options)}")
        if not str(reason).strip():
            raise ToolError("give the engineer a reason with the evidence")
        for d in self.decisions:
            if d.issue == issue and d.target == target and d.start == kw.get("start"):
                raise ToolError("this question was already asked" + ("" if d.open else f"; the answer was {d.choice}"))
        d = Decision(len(self.decisions) + 1, issue, target, str(reason).strip(), options, recommend, **kw)
        self.decisions.append(d)
        return d


# ------------------------------------------------------------------------------------------------ mast

class MastWorkspace(Workspace):
    """Job 1: raw mast export to WindPRO-ready files."""

    issues = {
        "dead_sensor": {"exclude": "remove this channel for the period", "keep": "keep the readings as recorded"},
        "stuck_sensor": {"exclude": "remove this channel for the period", "keep": "keep the readings as recorded"},
        "sensor_drift": {"exclude": "remove this channel for the period", "keep": "keep the readings as recorded"},
        "calibration_bias": {"exclude": "remove this channel for the whole record", "keep": "keep the channel"},
        "swapped_heights": {"correct": "swap the two channels", "keep": "leave the channels as labelled"},
        "vane_offset": {"correct": "rotate the vane by the measured offset", "keep": "leave directions as recorded"},
        "time_zone": {"correct": "use the time zone that fits the reference", "keep": "trust the time zone in the file"},
        "logger_gap": {"accept": "leave the gap empty and carry on", "stop": "pause until the missing data is found"},
    }

    def __init__(self, export, reference_ws: pd.Series | None = None, config: qc.QCConfig | None = None):
        super().__init__()
        self.export, self.reference_ws = export, reference_ws
        self.sensors = export.sensor_table()
        self.raw = wio.regularise(export.data)
        self.base_config = config or qc.QCConfig()
        self.time_zone = export.site.get("time_zone") or "UTC"
        self.measured: dict = {}                 # results of the checks, used to size a correction
        self._ran_qc = False
        self._rebuild()

    def _rebuild(self):
        """Start again from the untouched raw data and apply every approved decision."""
        raw = self.raw.copy()
        disabled = {k: list(v) for k, v in self.base_config.disabled.items()}
        keep = []
        self.time_zone = self.export.site.get("time_zone") or "UTC"
        for d in self.decisions:
            if d.choice == "exclude":
                disabled.setdefault(d.target, []).append(self._span(d))
            elif d.choice == "keep" and d.issue in ("dead_sensor", "stuck_sensor"):
                keep.append(d)
            elif d.choice == "correct" and d.issue == "swapped_heights":
                for sfx in ("", "_SD"):
                    a, b = d.target + sfx, d.other + sfx
                    if a in raw and b in raw:
                        raw[[a, b]] = raw[[b, a]].to_numpy()
            elif d.choice == "correct" and d.issue == "vane_offset":
                raw[d.target] = (raw[d.target] + d.values["turn_vane_by_deg"]) % 360
            elif d.choice == "correct" and d.issue == "time_zone":
                self.time_zone = d.other
        cfg = qc.QCConfig(**{**self.base_config.__dict__, "disabled": disabled})
        flags = qc.run_qc(raw, cfg, sensors=self.sensors)
        for d in keep:                           # the engineer overrules QC for this period
            cols = [c for c in flags if c.split("|")[0] == d.target and c.split("|")[1] in ("offset", "flatline", "range")]
            a, b = self._span(d)
            flags.loc[a:b, cols] = False
        self.flags, self.clean = flags, qc.apply_flags(raw, flags)
        self.merged, self.merge_report = merge.merge_redundant(self.clean, self.sensors)

    def _span(self, d: Decision):
        """First and last record of a decision's period. An end time is where the fault stopped, so it is not included."""
        first, last = self.raw.index[0], self.raw.index[-1]
        if not d.start:
            return first, last
        end = pd.Timestamp(d.end)
        return pd.Timestamp(d.start), last if end >= last else end - (self.raw.index[1] - first)

    def _apply(self, d):
        self._rebuild()

    def specs(self):
        date = {"type": "string", "description": "as given by the tool result, for a period only"}
        return [
            _spec("inspect_mast", "Site, record period, time zone and sensor list read from the file header. Call first."),
            _spec("run_qc", "Run quality control. Returns data recovery per channel, long no-signal or stuck periods, and logger gaps."),
            _spec("compare_sensors", "Speed ratios and shear between anemometers, the largest step change in each ratio, "
                                     "the vane correction implied by the mast shadow, and the clock check against the reference."),
            _spec("ask_engineer", "Ask the engineer to decide one issue. The only way to change data. Ask one question per issue.",
                  {"issue": {"type": "string", "enum": list(self.issues)},
                   "channel": {"type": "string", "description": "exact channel name, 'logger' for a gap, 'clock' for time zone"},
                   "other_channel": {"type": "string", "description": "swapped_heights only"},
                   "start": date, "end": date,
                   "reason": {"type": "string", "description": "one or two plain sentences with the evidence"},
                   "recommend": {"type": "string", "enum": ["exclude", "correct", "accept", "keep", "stop"]}},
                  ["issue", "channel", "reason", "recommend"]),
            _spec("export_windpro", "Create the WindPRO time series, the WAsP .tab and the QC report. Call last."),
        ]

    # ---- tools
    def inspect_mast(self) -> dict:
        s = self.export.site
        cols = [c for c in ("channel", "column", "height_m", "bearing_deg", "offset") if c in self.sensors]
        rows = self.sensors.dropna(subset=["column"])[cols]
        return {"site_name_in_file": s["name"], "latitude": s["latitude"], "longitude": s["longitude"],
                "time_zone": s["time_zone"], "start": str(self.raw.index[0]), "end": str(self.raw.index[-1]),
                "records": len(self.raw), "reference_loaded": self.reference_ws is not None,
                "sensors": rows.to_dict("records")}

    def run_qc(self) -> dict:
        self._ran_qc = True
        rec = qc.recovery(self.raw, self.clean)["clean_valid_%"]
        self.measured["faults"] = diagnostics.fault_periods(self.flags)
        self.measured["gaps"] = diagnostics.logger_gaps(self.raw)
        return {"recovery_pct": {k: float(v) for k, v in rec.items() if not k.endswith("_SD")},
                "long_faults": self.measured["faults"], "logger_gaps": self.measured["gaps"],
                "note": f"QC already removed these. Ask about periods of {ASK_HOURS:g} h or more; shorter ones are only logged."}

    def compare_sensors(self) -> dict:
        if not self._ran_qc:
            raise ToolError("run_qc first, so faulty records do not distort the comparison")
        out = diagnostics.compare_sensors(self.clean, self.sensors)
        v = diagnostics.vane_offset(self.clean, self.sensors)
        out["vane_check"] = v or "needs two booms at one height"
        if v:
            self.measured["vane_correction_deg"] = v["correction_deg"]
        if self.reference_ws is None:
            out["clock_check"] = "no reference loaded"
        else:
            top = wio.channels(self.merged, "WS")
            c = diagnostics.clock_check(self.merged[top[max(top)]], self.reference_ws, self.time_zone)
            self.measured["time_zone_that_fits"] = c.get("time_zone_that_fits")
            out["clock_check"] = c
        return out

    def _period(self, start, end):
        try:
            a, b = pd.Timestamp(start), pd.Timestamp(end)
        except (ValueError, TypeError):
            raise ToolError("start and end must be dates copied from a tool result")
        if pd.isna(a) or pd.isna(b) or a >= b or b < self.raw.index[0] or a > self.raw.index[-1]:
            raise ToolError("the period must lie inside the record, with start before end")
        return str(max(a, self.raw.index[0])), str(min(b, self.raw.index[-1]))

    def ask_engineer(self, issue, channel, reason, recommend, start=None, end=None, other_channel=None) -> Decision:
        if not self._ran_qc:
            raise ToolError("run_qc before asking")
        kw = {}
        if issue in ("time_zone", "logger_gap"):
            channel = "clock" if issue == "time_zone" else "logger"
        elif channel not in self.raw:
            raise ToolError(f"unknown channel {channel}; use a name from inspect_mast")
        if issue in ("dead_sensor", "stuck_sensor", "sensor_drift", "logger_gap"):
            if issue == "sensor_drift" and start and not end:
                end = str(self.raw.index[-1])
            kw["start"], kw["end"] = self._period(start, end)
        if issue == "swapped_heights":
            if other_channel not in self.raw or other_channel == channel:
                raise ToolError("swapped_heights needs other_channel")
            kw["other"] = other_channel
        if issue == "vane_offset":
            if not channel.startswith("WD_"):
                raise ToolError("vane_offset is about a WD channel")
            if not self.measured.get("vane_correction_deg"):
                raise ToolError("compare_sensors has not measured a vane offset")
            kw["values"] = {"turn_vane_by_deg": float(self.measured["vane_correction_deg"])}
        if issue == "time_zone":
            if not self.measured.get("time_zone_that_fits"):
                raise ToolError("compare_sensors has not measured a time shift")
            kw["other"] = self.measured["time_zone_that_fits"]
        return self._question(issue, channel, reason, recommend, **kw)

    def unreviewed(self) -> list[str]:
        """Long faults and gaps found by QC that the engineer has not decided on."""
        out = []
        for p in self.measured.get("faults", []):
            if p["hours"] >= ASK_HOURS and not self._covered(p, p["channel"]):
                out.append(f"{p['channel']} {p['check']} from {p['start']}")
        for g in self.measured.get("gaps", []):
            if g["hours"] >= ASK_HOURS and not self._covered(g, "logger"):
                out.append(f"logger gap from {g['start']}")
        return out

    def _covered(self, p, target) -> bool:
        a, b = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])
        return any(not d.open and d.target == target and (d.start is None or (pd.Timestamp(d.start) < b and a < pd.Timestamp(d.end)))
                   for d in self.decisions)

    def export_windpro(self) -> dict:
        if not self._ran_qc:
            self._refuse("run_qc before exporting")
        if self.open_decisions():
            self._refuse("the engineer still has open questions")
        stopped = [d for d in self.decisions if d.choice == "stop"]
        if stopped:
            self._refuse("the engineer chose to pause here, so no files are made. Say what is needed and finish.")
        todo = self.unreviewed()
        if todo:
            self._refuse("ask the engineer about these first: " + "; ".join(todo))
        s, name = self.export.site, "mast"
        cols = [c for c in self.merged if wio.STD_PATTERN.match(c)]          # merged heights, not single booms
        self.files[f"{name}_clean_timeseries.txt"] = windpro.timeseries_txt(self.merged, cols).encode()
        ws, wd = wio.channels(self.merged, "WS"), wio.channels(self.merged, "WD")
        h = max(ws)
        if wd:
            vane = wd[min(wd, key=lambda x: abs(x - h))]
            self.files[f"{name}_{h:g}m.tab"] = windpro.wasp_tab(
                self.merged[ws[h]], self.merged[vane], s["latitude"], s["longitude"], h, f"{s['name']} {h:g} m").encode()
        buf = io.BytesIO()
        log = qc.flag_log(self.flags)
        with pd.ExcelWriter(buf) as xw:
            self.decision_log().to_excel(xw, sheet_name="Decisions", index=False)
            log.assign(start=log["start"].astype(str), end=log["end"].astype(str)).to_excel(xw, sheet_name="QC log", index=False)
            qc.recovery(self.raw, self.clean).to_excel(xw, sheet_name="Recovery")
            self.sensors.to_excel(xw, sheet_name="Sensor config", index=False)
        self.files[f"{name}_QC_report.xlsx"] = buf.getvalue()
        return {"files": list(self.files), "top_height_m": h, "mean_wind_speed_ms": round(float(self.merged[ws[h]].mean()), 2),
                "recovery_pct": round(float(self.merged[ws[h]].notna().mean() * 100), 1), "time_zone": self.time_zone,
                "next_step": "the engineer imports the files and runs WindPRO"}

    def decision_log(self) -> pd.DataFrame:
        return decision_table(self.decisions)


def decision_table(decisions) -> pd.DataFrame:
    return pd.DataFrame([{"no": d.id, "issue": d.issue, "about": d.target, "start": d.start, "end": d.end,
                          "agent_reason": d.reason, "agent_recommended": d.recommended, "engineer_chose": d.choice,
                          "values": "" if not d.values else ", ".join(f"{k} {v:g}" for k, v in d.values.items()),
                          "note": d.note} for d in decisions],
                        columns=["no", "issue", "about", "start", "end", "agent_reason", "agent_recommended",
                                 "engineer_chose", "values", "note"])


# ------------------------------------------------------------------------------------------------ EYA

QA_ISSUES = {"duplicate label": "duplicate_label", "missing value": "missing_value", "wake outlier": "wake_outlier",
             "gross vs wind speed": "gross_outlier", "hub height": "hub_height", "gross capacity factor": "capacity_factor",
             "capacity basis": "capacity_basis"}
QA_OPTIONS = {"fix_first": "stop here and correct it in WindPRO", "note": "carry on and state it in the report"}
MUST_REVIEW = {"duplicate_label", "missing_value"}        # errors: the totals are wrong until someone looks


@dataclass
class Project:
    site_name: str = "Demo site"
    turbine: str = "Generic 5.0 MW"
    rated_mw: float = 5.0
    hub_height: float = 140.0
    rotor_d: float = 170.0
    air_density: float | None = 1.14
    wind_axis_deg: float = 255.0
    along_d: float = 7.0
    cross_d: float = 5.0
    power_curve_max_mw: float | None = None


class EYAWorkspace(Workspace):
    """Job 2: WindPRO PARK results to P-values, Excel appendix and draft report."""

    issues = {"confirm_losses": {"confirm": "use these loss values"},
              "confirm_uncertainty": {"confirm": "use this total uncertainty"},
              **{k: QA_OPTIONS for k in ["spacing", *QA_ISSUES.values()]}}

    def __init__(self, wtg: pd.DataFrame, project: Project | None = None, losses: dict | None = None,
                 uncertainty_pct: float = 10.0, writer=None):
        super().__init__()
        self.wtg, self.project = wtg, project or Project()
        self.proposed_losses = dict(losses or cascade.DEFAULT_LOSSES)
        self.proposed_uncertainty = float(uncertainty_pct)
        self.writer = writer                     # facts -> Narrative, set when a model is available
        self.findings = None
        self.result = None

    def specs(self):
        return [
            _spec("inspect_results", "Turbine count, phases, gross energy, wake and the project settings. Call first."),
            _spec("check_results", "Run the QA checks on the per-turbine results: duplicates, missing values, spacing, outliers, hub height, capacity basis."),
            _spec("ask_engineer", "Ask the engineer to decide one issue. Losses and uncertainty always need confirming. One question per issue.",
                  {"issue": {"type": "string", "enum": list(self.issues)},
                   "item": {"type": "string", "description": "turbine label(s) from check_results, or 'losses' / 'uncertainty' / 'all'"},
                   "reason": {"type": "string", "description": "one or two plain sentences with the evidence"},
                   "recommend": {"type": "string", "enum": ["confirm", "fix_first", "note"]}},
                  ["issue", "item", "reason", "recommend"]),
            _spec("calculate_yield", "Net energy, plant load factor and P50/P75/P90 from the confirmed losses and uncertainty."),
            _spec("build_appendix", "Write the Excel appendix with live formulas and the draft report text. Call last."),
        ]

    def inspect_results(self) -> dict:
        d, p = self.wtg, self.project
        return {"turbines": len(d), "phases": d["phase"].value_counts().to_dict(),
                "gross_gwh": round(float(d["gross_mwh"].sum()) / 1e3, 1), "mean_wake_pct": round(float(d["wake_pct"].mean()), 2),
                "project": {k: v for k, v in p.__dict__.items() if v is not None},
                "proposed_losses_pct": self.proposed_losses, "proposed_uncertainty_pct": self.proposed_uncertainty}

    def check_results(self) -> dict:
        p = self.project
        f = qa.check_layout(self.wtg, rotor_d=p.rotor_d, wind_axis_deg=p.wind_axis_deg, along_d=p.along_d, cross_d=p.cross_d,
                            hub_height=p.hub_height, rated_mw=p.rated_mw, power_curve_max_mw=p.power_curve_max_mw)
        f = f[f["severity"] != "info"].copy()
        f["issue"] = [("spacing" if c.startswith("spacing") else QA_ISSUES[c]) for c in f["check"]]
        self.findings = f
        rows = []
        for issue, g in f.groupby("issue", sort=False):
            rows.append({"issue": issue, "severity": g["severity"].iloc[0], "count": len(g),
                         "items": g["item"].astype(str).tolist()[:6], "example": g["detail"].iloc[0]})
        return {"findings": rows, "note": "no findings" if not rows else "ask once per issue"}

    def ask_engineer(self, issue, item, reason, recommend) -> Decision:
        kw = {}
        if issue == "confirm_losses":
            item, kw["values"] = "losses", dict(self.proposed_losses)
        elif issue == "confirm_uncertainty":
            item, kw["values"] = "uncertainty", {"total": self.proposed_uncertainty}
        else:
            if self.findings is None:
                raise ToolError("check_results before asking about a finding")
            if issue in self.issues and issue not in set(self.findings["issue"]):
                raise ToolError(f"check_results did not report {issue}")
        return self._question(issue, item, reason, recommend, **kw)

    def _apply(self, d):
        self.result = None

    def _inputs(self) -> cascade.EYAInputs:
        p = self.project
        return cascade.EYAInputs(site_name=p.site_name, turbine=p.turbine, rated_mw=p.rated_mw, hub_height=p.hub_height,
                                 air_density=p.air_density, losses_pct=dict(self.decided("confirm_losses").values),
                                 uncertainty_pct=self.decided("confirm_uncertainty").values["total"])

    def _ready(self):
        if self.findings is None:
            self._refuse("check_results first")
        if self.open_decisions():
            self._refuse("the engineer still has open questions")
        stopped = [d.issue for d in self.decisions if d.choice == "fix_first"]
        if stopped:
            self._refuse(f"the engineer chose to fix {', '.join(stopped)} in WindPRO first, so nothing is calculated. "
                         "Say what to fix and finish.")
        todo = [i for i in ("confirm_losses", "confirm_uncertainty") if not self.decided(i)]
        todo += [i for i in self.findings["issue"].unique() if i in MUST_REVIEW and not self.decided(i)]
        if todo:
            self._refuse("ask the engineer about these first: " + ", ".join(todo))

    def calculate_yield(self) -> dict:
        self._ready()
        inp = self._inputs()
        d = cascade.per_wtg(self.wtg, inp)
        phases = cascade.by_phase(d, inp)
        self.result = {"inputs": inp, "per_wtg": d, "phases": phases}
        keys = ("n_wtg", "capacity_mw", "gross_gwh", "mean_wake_pct", "total_loss_pct", "net_gwh", "plf_pct",
                "p75_gwh", "p90_gwh", "uncertainty_pct")
        return {k: (v if isinstance(v, int) else round(float(v), 2)) for k, v in phases["All"].items() if k in keys}

    def build_appendix(self) -> dict:
        self._ready()
        if self.result is None:
            self._refuse("calculate_yield first")
        from ..ai import narrative
        noted = [{"issue": d.issue, "item": d.target} for d in self.decisions if d.choice == "note"]
        facts = narrative.round_facts({
            "overall": self.result["phases"]["All"],
            "phases": {k: v for k, v in self.result["phases"].items() if k != "All"},
            "losses_pct": self.result["inputs"].losses_pct, "qa_findings_noted": noted})
        text, status = "", "no model available, so no draft text"
        if self.writer:
            n = self.writer(facts)
            text, status = n.text, ("every number checked" if not n.unverified_numbers
                                    else "numbers to check by hand: " + ", ".join(n.unverified_numbers))
        table = self.findings[["severity", "check", "item", "detail"]]
        if table.empty:
            table = pd.DataFrame([{"severity": "info", "check": "layout", "item": "all", "detail": "No issues found"}])
        self.files["EYA_appendix.xlsx"] = excel.build(self.result["per_wtg"], self.result["inputs"], qa=table, narrative=text)
        self.files["EYA_decisions.csv"] = decision_table(self.decisions).to_csv(index=False).encode()
        if text:
            self.files["EYA_draft_report.md"] = text.encode()
        return {"files": list(self.files), "draft_report": status}
