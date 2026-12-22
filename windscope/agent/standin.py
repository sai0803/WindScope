"""Stand-in for the model: fixed if-then rules, no AI.

It has the same interface as a real client and sees only what a model would see (the messages and tool results), so
the app can be demonstrated without a key and the loop can be tested offline. It is also the baseline in the
scorecard: a model is only worth using if it does at least as well as these rules.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

BIAS = 1.5            # %, constant difference between two booms treated as real
MODEL = "stand-in rules (no AI)"


def _results(messages) -> list[tuple[str, dict]]:
    """(tool name, result) for every finished call, oldest first."""
    names, out = {}, []
    for m in messages:
        if isinstance(m["content"], str):
            continue
        for b in m["content"]:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                out.append((names[b["tool_use_id"]], json.loads(b["content"])))
            elif getattr(b, "type", "") == "tool_use":
                names[b.id] = b.name
    return out


class RulesClient:
    def __init__(self):
        self.beta = NS(messages=NS(create=self._create))
        self.messages = self.beta.messages
        self._n = 0

    def _reply(self, calls=(), text=""):
        content = [NS(type="text", text=text)] if text else []
        for name, args in calls:
            self._n += 1
            content.append(NS(type="tool_use", id=f"r{self._n}", name=name, input=args))
        return NS(stop_reason="tool_use" if calls else "end_turn", content=content)

    def _create(self, *, messages, tools=None, **_):
        done = _results(messages)
        last = {}
        for name, out in done:
            last[name] = out
        names = [t["name"] for t in tools or []]
        return self._mast(done, last) if "inspect_mast" in names else self._eya(done, last)

    def _next(self, done, last, first, questions, final):
        """Shared flow: look, ask, produce, summarise."""
        for name in first:
            if name not in last:
                return self._reply([(name, {})])
        if "ask_engineer" not in last and questions:
            return self._reply([("ask_engineer", q) for q in questions])
        for name in final:
            if name not in last:
                return self._reply([(name, {})])
            if "refused" in last[name]:
                return self._reply(text=f"I stopped before finishing: {last[name]['refused']}")
        answers = [o for n, o in done if n == "ask_engineer" and "effect" in o]
        text = "The checks are finished."
        text += " Decisions: " + "; ".join(f"{o['about']}: {o['effect']}" for o in answers) + "." if answers else " Nothing needed a decision."
        text += " Files ready: " + ", ".join(last[final[-1]]["files"]) + "."
        if "next_step" in last[final[-1]]:
            text += f" Next: {last[final[-1]]['next_step']}."
        return self._reply(text=text)

    def _mast(self, done, last):
        qs = []
        if "run_qc" in last and "compare_sensors" in last:
            qs = mast_questions(last["inspect_mast"], last["run_qc"], last["compare_sensors"])
        return self._next(done, last, ["inspect_mast", "run_qc", "compare_sensors"], qs, ["export_windpro"])

    def _eya(self, done, last):
        qs = eya_questions(last["check_results"]) if "check_results" in last else []
        return self._next(done, last, ["inspect_results", "check_results"], qs, ["calculate_yield", "build_appendix"])


def mast_questions(info, q, cmp) -> list[dict]:
    out = []
    for p in q["long_faults"]:
        if p["hours"] >= 24:
            dead = p["check"] == "offset"
            out.append({"issue": "dead_sensor" if dead else "stuck_sensor", "channel": p["channel"], "start": p["start"],
                        "end": p["end"], "recommend": "exclude",
                        "reason": f"{p['channel']} " + ("reads only its calibration offset" if dead else "repeats one value")
                                  + f" for {p['hours']} h in a period of {p['span_hours']} h from {p['start']}."})
    for g in q["logger_gaps"]:
        if g["hours"] >= 24:
            out.append({"issue": "logger_gap", "channel": "logger", "start": g["start"], "end": g["end"], "recommend": "accept",
                        "reason": f"No channel recorded anything for {g['hours']} h from {g['start']}."})
    pairs = cmp["pairs"]
    shear = [p for p in pairs if p["shear_exponent"] is not None]
    swapped = [p for p in shear if p["shear_exponent"] < -0.02]
    if swapped:
        p = swapped[-1]
        out.append({"issue": "swapped_heights", "channel": p["upper"], "other_channel": p["lower"], "recommend": "correct",
                    "reason": f"{p['upper']} reads lower than {p['lower']}: the shear exponent is {p['shear_exponent']}."})
    stepped = [p for p in pairs if abs(p["largest_step"]["change_pct"] or 0) >= p["normal_step_pct"]]
    if stepped:
        count = {}
        for p in stepped:
            for c in (p["upper"], p["lower"]):
                count[c] = count.get(c, 0) + 1
        ch = max(count, key=count.get)
        p = next(p for p in stepped if ch in (p["upper"], p["lower"]))
        st = p["largest_step"]
        failing = any(o["channel"] == ch and o["start"] <= st["date"] <= o["end"] for o in out if o["issue"] == "dead_sensor")
        if not failing:                       # a dying sensor reads low before it stops; one question covers both
            out.append({"issue": "sensor_drift", "channel": ch, "start": st["date"], "end": info["end"], "recommend": "exclude",
                        "reason": f"The ratio of {p['upper']} to {p['lower']} changes by {st['change_pct']} % on {st['date']}."})
    same = [p for p in pairs if p["same_height"] and abs(p["ratio"] - 1) * 100 >= BIAS and p not in stepped]
    if same and not swapped:
        p = same[0]
        low = shear[-1]["shear_exponent"]
        off = {s["upper"]: abs(s["shear_exponent"] - low) for s in shear if s["upper"] in (p["upper"], p["lower"])}
        ch = max(off, key=off.get) if off else p["upper"]
        out.append({"issue": "calibration_bias", "channel": ch, "recommend": "exclude",
                    "reason": f"{p['upper']} over {p['lower']} is {p['ratio']} for the whole record, and {ch} does not fit the shear below."})
    v = cmp["vane_check"]
    if isinstance(v, dict) and abs(v["correction_deg"] or 0) >= 10:
        vane = next(s["column"] for s in info["sensors"] if s["column"].startswith("WD_"))
        out.append({"issue": "vane_offset", "channel": vane, "recommend": "correct",
                    "reason": f"The mast shadow lines up with the booms only after turning the vane by {v['correction_deg']} deg."})
    c = cmp["clock_check"]
    if isinstance(c, dict) and abs(c.get("best_shift_h", 0)) >= 1:
        out.append({"issue": "time_zone", "channel": "clock", "recommend": "correct",
                    "reason": f"The mast matches the reference best after a shift of {c['best_shift_h']} h; {c['time_zone_that_fits']} fits."})
    return out


def eya_questions(check) -> list[dict]:
    out = []
    for f in check["findings"]:
        fix = f["issue"] in ("duplicate_label", "missing_value", "hub_height")
        out.append({"issue": f["issue"], "item": ", ".join(f["items"]), "reason": f["example"],
                    "recommend": "fix_first" if fix else "note"})
    out.append({"issue": "confirm_losses", "item": "losses", "recommend": "confirm",
                "reason": "These are the proposed losses. Please confirm or edit them."})
    out.append({"issue": "confirm_uncertainty", "item": "uncertainty", "recommend": "confirm",
                "reason": "This is the proposed total uncertainty. Please confirm or edit it."})
    return out
