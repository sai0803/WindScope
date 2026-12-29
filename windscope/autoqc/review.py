"""A language model (Groq by default) settles the doubtful periods.

It sees only the measured evidence for each period: how far the sensor is off, before and after, how many sensors agree. It
never gets the data, the site name, the coordinates or the dates. It may answer remove, keep or unsure. An answer that is
unreadable, or that quotes a number we did not give it, counts as unsure, and the period stays with the engineer.
"""
from __future__ import annotations

import json
import re

from ..ai import guardrail
from .validate import CAUSES, Validation

PROMPT = """You validate wind measurements from a met mast. A statistical model has already removed the clear faults. It was not sure
about the periods below. For each one decide: "remove", "keep" or "unsure".

How to judge:
- The error is the difference from what the other sensors on the mast imply. Within about 3 % for speed, or 10 degrees for
  direction, is normal.
- A fault is an error that is large and constant, or that was not there before and does not go away.
- If the error was the same in the 30 days before and after, it is how this site behaves: keep.
- If the other sensors disagree with each other as much as with this one, the evidence is weak: unsure.
- "good-looking readings from a failing sensor": the sensor has a real fault. Remove if most of its readings in that span were
  already removed. Keep only if few were.
- With only one other sensor to compare with you cannot know which of the two is wrong, unless the evidence shows it: unsure.
- A missing value (null) means it could not be measured.

Answer with JSON only: a list of {"id": number, "decision": "remove" | "keep" | "unsure", "reason": "one plain sentence"}.
Use only numbers from the evidence, copied as they are.

Periods:
"""


def payload(v: Validation) -> list[dict]:
    """Exactly what is sent. Sensors are described by type and height only."""
    height = v.sensors.dropna(subset=["column"]).drop_duplicates("column").set_index("column")["height_m"]
    return [{"id": p.id, "sensor": "wind speed" if p.channel.startswith("WS_") else "wind direction", "height_m": float(height[p.channel]),
             "problem": CAUSES[p.cause], **p.evidence} for p in v.doubtful if p.decided_by == "suggestion"]


def _parse(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    try:
        out = json.loads(m.group()) if m else []
    except json.JSONDecodeError:
        return []
    return [x for x in out if isinstance(x, dict)]


def review(v: Validation, client, model: str) -> dict:
    """Settle what can be settled. Returns how many periods were decided and how many are left."""
    ask = payload(v)
    if not ask:
        return {"decided": 0, "left": 0}
    resp = client.beta.messages.create(model=model, max_tokens=2000,
                                       messages=[{"role": "user", "content": PROMPT + json.dumps(ask, indent=1)}])
    text = "".join(b.text for b in resp.content if b.type == "text")
    by_id, done = {p["id"]: p for p in ask}, set()
    for a in _parse(text):
        pid, reason = a.get("id"), str(a.get("reason", "")).strip()
        if pid not in by_id or pid in done or a.get("decision") not in ("remove", "keep"):
            continue
        if not reason or guardrail.check(reason, guardrail.collect_values(by_id[pid])):
            continue
        v.decide(pid, a["decision"] == "remove", "AI", reason)
        done.add(pid)
    return {"decided": len(done), "left": len(ask) - len(done)}
