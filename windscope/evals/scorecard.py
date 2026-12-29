"""Run the agent on every case with a simulated engineer and score what it did.

A case passes only if all of these hold:
    found        every planted issue was raised, on the right channel or turbine
    no_false     nothing else was raised
    period       fault periods overlap the true ones by at least 60 % (intersection over union)
    outcome      files exist when they should, do not when the engineer stopped the work, and the data end up as decided
    numbers      no number in the questions or the summary is missing from the tool results
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ..agent.agent import Agent
from ..ai.llm import DailyLimit
from .cases import Case, all_cases

CHECKS = ["found", "no_false", "period", "outcome", "numbers"]


def overlap(a0, a1, b0, b1) -> float:
    a0, a1, b0, b1 = map(pd.Timestamp, (a0, a1, b0, b1))
    inter = (min(a1, b1) - max(a0, b0)).total_seconds()
    union = (max(a1, b1) - min(a0, b0)).total_seconds()
    return max(inter, 0) / union if union > 0 else 0.0


def simulate(case: Case, client, model: str, max_rounds: int = 6) -> Agent:
    """Run one case. The simulated engineer follows the recommendation unless the case says otherwise."""
    agent = Agent(case.build(), client, model)
    agent.start(case.request)
    for _ in range(max_rounds):
        if agent.status != "waiting":
            break
        for d in agent.ws.open_decisions():
            choice, values = case.answers.get(d.issue, (d.recommended, None))
            agent.answer(d.id, choice, values=values)
    return agent


def score(case: Case, agent: Agent) -> dict:
    asked = list(agent.ws.decisions)
    missed, periods = [], []
    for e in case.expect:
        hit = next((d for d in asked if d.issue == e.issue and (e.target is None or e.target in d.target)), None)
        if hit is None:
            missed.append(e.issue)
            continue
        asked.remove(hit)
        if e.start:
            periods.append(overlap(hit.start, hit.end, e.start, e.end) if hit.start else 0.0)
    made_files = bool(agent.ws.files)
    ok = made_files == case.finishes
    if ok and case.finishes and case.check:
        ok = bool(case.check(agent.ws))
    bad = agent.unverified_numbers + [n for d in agent.ws.decisions for n in d.unverified_numbers]
    r = {"id": case.id, "job": case.job, "group": case.group, "about": case.about,
         "found": not missed, "no_false": not asked, "period": all(p >= 0.6 for p in periods), "outcome": ok, "numbers": not bad,
         "missed": missed, "extra": [f"{d.issue} ({d.target})"[:80] for d in asked],
         "expected": len(case.expect), "matched": len(case.expect) - len(missed), "asked": len(agent.ws.decisions),
         "status": agent.status, "stopped_by_rules": len(agent.ws.refused), "calls": agent.usage.calls,
         "tokens": agent.usage.input_tokens + agent.usage.output_tokens}
    r["passed"] = all(r[c] for c in CHECKS)
    return r


def totals(rows: list[dict]) -> dict:
    n = len(rows)
    share = lambda k: round(100 * sum(r[k] for r in rows) / n, 1) if n else None
    exp, mat, ask = (sum(r[k] for r in rows) for k in ("expected", "matched", "asked"))
    return {"cases": n, "passed": sum(r["passed"] for r in rows), "passed_pct": share("passed"),
            "issues_found_pct": round(100 * mat / exp, 1) if exp else None,        # recall
            "questions_justified_pct": round(100 * mat / ask, 1) if ask else None,   # precision
            **{f"{c}_pct": share(c) for c in CHECKS},
            "calls_per_case": round(sum(r["calls"] for r in rows) / n, 1) if n else None,
            "tokens_per_case": round(sum(r["tokens"] for r in rows) / n) if n else None}


def run(client, model: str, path: Path | None = None, cases: list[Case] | None = None, limit: int | None = None,
        log=print) -> dict:
    """Run the cases not yet in the results file, saving after each one so a rate limit never loses work."""
    cases = cases or all_cases()
    old = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
    if old and old["model"] != model:
        raise ValueError(f"{path.name} holds results for {old['model']}; use another file")
    rows = {r["id"]: r for r in old.get("rows", [])}
    todo = [c for c in cases if c.id not in rows][:limit]
    for c in todo:
        t = time.time()
        try:
            r = score(c, simulate(c, client, model))
        except DailyLimit as e:
            log(f"{e} {len(rows)} of {len(cases)} cases are saved; run the same command tomorrow to continue.")
            break
        r["seconds"] = round(time.time() - t, 1)
        rows[c.id] = r
        log(f"{c.id} {'pass' if r['passed'] else 'FAIL'}  {c.group}: {c.about}"
            + ("" if r["passed"] else f"  [{', '.join(k for k in CHECKS if not r[k])}]"))
        if path:
            _save(path, model, rows, cases)
    out = _result(model, rows, cases)
    if path:
        _save(path, model, rows, cases)
    return out


def _result(model, rows, cases):
    ordered = [rows[c.id] for c in cases if c.id in rows]
    return {"model": model, "date": str(pd.Timestamp.today().date()), "of": len(cases), "totals": totals(ordered), "rows": ordered}


def _save(path, model, rows, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_result(model, rows, cases), indent=1), encoding="utf-8")
