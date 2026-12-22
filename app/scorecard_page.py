"""Agent scorecard: how often the agent gets known cases right."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from windscope.evals.scorecard import CHECKS

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "scorecard"
MEANING = {"found": "raised every planted issue", "no_false": "raised nothing else", "period": "right fault dates",
           "outcome": "right end result", "numbers": "every number traceable"}


def render():
    st.write("Each case is a synthetic file with a known answer: a planted fault, several, or nothing wrong. A simulated engineer "
             "answers the questions. A case passes only if all five checks pass.")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    if not runs:
        st.info("No results yet. Run: python -m windscope.evals --rules")
        return
    table = []
    for r in runs:
        t = r["totals"]
        table.append({"planner": r["model"], "date": r["date"], "cases run": f"{t['cases']} of {r['of']}", "passed": t["passed"],
                      "issues found %": t["issues_found_pct"], "questions justified %": t["questions_justified_pct"],
                      "calls per case": t["calls_per_case"], "tokens per case": t["tokens_per_case"]})
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
    if all("no AI" in r["model"] for r in runs):
        st.warning("Only the stand-in rules have been scored so far. This is the baseline, not a result for an AI model. "
                   "To score the model, add a key and run: python -m windscope.evals")
    r = runs[0] if len(runs) == 1 else next(x for x in runs if x["model"] == st.selectbox("Details for", [x["model"] for x in runs]))
    d = pd.DataFrame(r["rows"])
    a, b = st.columns(2)
    a.subheader("By fault type")
    a.dataframe(d.groupby("group", sort=False).agg(cases=("id", "size"), passed=("passed", "sum")), width="stretch")
    b.subheader("By check")
    b.dataframe(pd.DataFrame({"meaning": MEANING, "passed %": {c: r["totals"][f"{c}_pct"] for c in CHECKS}}), width="stretch")
    st.subheader("Every case")
    show = d[["id", "group", "about", "passed", *CHECKS]].copy()
    show["missed"], show["raised wrongly"] = d["missed"].map(", ".join), d["extra"].map(", ".join)
    st.dataframe(show, width="stretch", hide_index=True, height=500)
